"""API на синтетиці (CPU, без MIMIC): контракт для FE, коди помилок, правило No Finding, CORS, health."""

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from mediscan.api.app import create_app
from mediscan.api.service import MediScanService, decide
from mediscan.constants import LABEL_TO_INDEX, LABELS
from mediscan.models.classifier import MIMICModel


@pytest.fixture(scope="module")
def client():
    torch.manual_seed(0)
    model = MIMICModel("resnet18", pretrained=False)
    svc = MediScanService(
        model,
        "resnet18",
        {k: 0.5 for k in LABELS},
        torch.device("cpu"),
        info={"run": "run_test", "val_auroc": 0.5},
        nlp=None,
    )
    with TestClient(create_app(service=svc, settings={"max_upload_mb": 1})) as c:
        yield c


@pytest.fixture(scope="module")
def jpeg():
    img = (np.random.default_rng(0).random((300, 260, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_analyze_contract_unchanged(client, jpeg):
    r = client.post("/api/analyze", files={"file": ("x.jpg", jpeg, "image/jpeg")})
    assert r.status_code == 200
    j = r.json()
    # наявні поля FE не змінились; 28.10 ДОДАНО input_warnings / ood_score / unreliable (необов'язкові для FE)
    # 29.10b ДОДАНО removed_sentences
    assert sorted(j) == [
        "global_report",
        "input_warnings",
        "ood_score",
        "predictions",
        "removed_sentences",
        "status",
        "unreliable",
    ]
    assert j["removed_sentences"] == []
    assert j["status"] == "success"
    assert len(j["predictions"]) == 14
    # 29.10 ДОДАНО level (null без наборів f1/spec90, як у цьому сервісі)
    assert all(
        sorted(p) == ["id", "is_detected", "level", "name_en", "name_uk", "probability", "threshold"]
        for p in j["predictions"]
    )
    assert all(p["level"] is None for p in j["predictions"])
    keys = [(p["is_detected"], p["probability"]) for p in j["predictions"]]
    assert keys == sorted(keys, reverse=True)  # виявлені зверху, далі за спаданням ймовірності
    # детермінованість (P1-0): той самий файл -> ті самі числа
    assert client.post("/api/analyze", files={"file": ("x.jpg", jpeg, "image/jpeg")}).json() == j


def test_heatmap_jpeg_and_validation(client, jpeg):
    r = client.post("/api/heatmap", files={"file": ("x.jpg", jpeg, "image/jpeg")}, data={"disease_id": "9"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    for bad in ("14", "-1"):
        r = client.post("/api/heatmap", files={"file": ("x.jpg", jpeg, "image/jpeg")}, data={"disease_id": bad})
        assert r.status_code == 400


def test_bad_inputs_are_400(client):
    r = client.post("/api/analyze", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
    big = b"\xff" * (1024 * 1024 + 1)
    assert client.post("/api/analyze", files={"file": ("x.jpg", big, "image/jpeg")}).status_code == 400


def test_internal_error_is_500(jpeg):
    class Boom(MediScanService):
        def analyze(self, image_bytes):
            raise RuntimeError("model exploded")

    svc = Boom(MIMICModel("resnet18", pretrained=False), "resnet18", {}, torch.device("cpu"))
    with TestClient(create_app(service=svc)) as c:
        r = c.post("/api/analyze", files={"file": ("x.jpg", jpeg, "image/jpeg")})
    assert r.status_code == 500 and "exploded" not in r.text  # деталі не витікають клієнту


def test_health(client):
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["arch"] == "resnet18" and j["nlp_loaded"] is False


def test_cors_only_localhost(client):
    hdr = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    ok = client.options("/api/analyze", headers=hdr)
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-credentials" not in ok.headers
    bad = client.options("/api/analyze", headers={**hdr, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_no_finding_coexists_with_support_devices():
    thr = {k: 0.5 for k in LABELS}
    p = np.full(14, 0.1)
    p[LABEL_TO_INDEX["No Finding"]] = 0.9
    p[LABEL_TO_INDEX["Support Devices"]] = 0.9
    rows = {r["name_en"]: r for r in decide(p, thr)}
    assert rows["No Finding"]["is_detected"] and rows["Support Devices"]["is_detected"]
    p[LABEL_TO_INDEX["Edema"]] = 0.8  # справжня патологія вимикає No Finding
    rows = {r["name_en"]: r for r in decide(p, thr)}
    assert not rows["No Finding"]["is_detected"] and rows["Edema"]["is_detected"]


def test_real_champion_on_cpu(be_root):
    """Інтеграційно зі справжніми вагами (CPU), якщо вони є локально. Звіт детермінований (greedy)."""
    if not (be_root / "models" / "champion.json").exists() or not (be_root / "models" / "nlp" / "vocab.json").exists():
        pytest.skip("немає локальних ваг")
    svc = MediScanService.from_champion(torch.device("cpu"), use_nlp=True)
    img = (np.random.default_rng(1).random((512, 480, 3)) * 255).astype(np.uint8)
    data = cv2.imencode(".jpg", img)[1].tobytes()
    a, b = svc.analyze(data), svc.analyze(data)
    assert a == b and isinstance(a["global_report"], str) and len(a["predictions"]) == 14


def test_service_applies_champion_temperature(jpeg):
    torch.manual_seed(0)
    model = MIMICModel("resnet18", pretrained=False)
    t = np.linspace(0.5, 3.0, 14)
    svc = MediScanService(model, "resnet18", {k: 0.5 for k in LABELS}, torch.device("cpu"), temperature=t)
    x = svc.preprocess(jpeg)
    with torch.no_grad():
        logits = model.eval()(x)[0].numpy()
    assert np.allclose(svc.probabilities(x)[0], 1 / (1 + np.exp(-logits / t)), atol=1e-6)
    assert svc.health()["calibrated"] is True
