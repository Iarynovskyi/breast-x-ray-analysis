"""Різний img_size у членів ансамблю / чемпіона (run_047 — 384 px, решта — 256): кожна модель — свої трансформи."""

import json

import numpy as np
import pytest
import torch

import mediscan.models.registry as reg
from tests.fake_runs import make_run, synthetic_val


def _set_img_size(run_dir, size, arch="resnet18"):
    (run_dir / "config.yaml").write_text(
        f"data:\n  img_size: {size}\n  clahe_clip_eval: 2.0\nmodel:\n  arch: {arch}\n", encoding="utf-8"
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    root, data, models = tmp_path / "runs", tmp_path / "data", tmp_path / "models"
    data.mkdir()
    models.mkdir()
    for name in reg.SPLIT_CSVS:
        (data / name).write_text(f"{name}\n", encoding="utf-8")
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(root))
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(reg, "DATA_DIR", str(data))
    monkeypatch.setattr(reg, "WEIGHTS_DIR", str(models))
    monkeypatch.setattr(reg, "CHAMPION_JSON", str(models / "champion.json"))
    md5 = reg.split_hashes()
    signal, y, df = synthetic_val(n=300)
    rng = np.random.default_rng(3)
    a = make_run(root, "run_401_a256", signal + rng.normal(0, 1, signal.shape), y, df, split_md5=md5)
    b = make_run(root, "run_402_b384", signal + rng.normal(0, 1, signal.shape), y, df, split_md5=md5)
    _set_img_size(a, 256)
    _set_img_size(b, 384)
    return tmp_path, a, b


def _jpeg():
    import cv2

    img = (np.random.default_rng(1).random((500, 420, 3)) * 255).astype(np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _record_inputs(model):
    seen = []
    for i, m in enumerate(model.members):
        m.register_forward_pre_hook(lambda mod, args, i=i: seen.append((i, tuple(args[0].shape[-2:]))))
    return seen


def test_spec_from_run_and_multispec_transform(env):
    from mediscan.data.preprocess import MultiSpecTransform, PreprocSpec, spec_from_run

    _, a, b = env
    assert spec_from_run(a).img_size == 256 and spec_from_run(b).img_size == 384
    rgb = (np.random.default_rng(0).random((500, 420, 3)) * 255).astype(np.uint8)
    out = MultiSpecTransform([PreprocSpec(256), PreprocSpec(384), PreprocSpec(256)])(rgb)
    assert [tuple(t.shape[-2:]) for t in out] == [(256, 256), (384, 384), (256, 256)]
    assert out[0] is out[2]  # одна специфікація — один препроцесинг
    single = MultiSpecTransform([PreprocSpec(256)] * 2)(rgb)
    assert isinstance(single, torch.Tensor) and single.shape[-1] == 256
    # легасі-ран без config.yaml: img_size з metrics.json, XRV -> 256 до CenterCrop
    (a / "config.yaml").unlink()
    assert spec_from_run(a).img_size == 256


def test_ensemble_model_requires_per_member_inputs():
    from mediscan.data.preprocess import PreprocSpec
    from mediscan.models.classifier import MIMICModel
    from mediscan.models.ensemble import EnsembleModel

    torch.manual_seed(0)
    m1, m2 = MIMICModel("resnet18", pretrained=False).eval(), MIMICModel("resnet18", pretrained=False).eval()
    ens = EnsembleModel([m1, m2], specs=[PreprocSpec(256), PreprocSpec(384)]).eval()
    x1, x2 = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 384, 384)
    with torch.no_grad():
        assert torch.allclose(ens([x1, x2]), (m1(x1) + m2(x2)) / 2, atol=1e-6)
        with pytest.raises(ValueError, match="різний препроцесинг"):
            ens(x1)
        same = EnsembleModel([m1, m2], specs=[PreprocSpec(256)] * 2).eval()
        assert torch.allclose(same(x1), (m1(x1) + m2(x1)) / 2, atol=1e-6)


def test_ensemble_promote_and_api_feed_each_member_its_size(env):
    from mediscan.api.service import MediScanService
    from mediscan.evaluation.ensemble import create_ensemble

    _tmp, a, b = env
    ens = create_ensemble([a.name, b.name], tag="mix", n_boot=10)
    members = json.loads((ens / "members.json").read_text(encoding="utf-8"))["members"]
    assert [m["preprocess"]["img_size"] for m in members] == [256, 384]
    info = reg.promote_run(ens.name)
    assert [m["preprocess"]["img_size"] for m in info["members"]] == [256, 384]
    assert [s.img_size for s in reg.champion_specs(info)] == [256, 384]

    svc = MediScanService.from_champion(torch.device("cpu"), use_nlp=False)
    seen = _record_inputs(svc.cv_model)
    data = _jpeg()
    x = svc.preprocess(data)
    assert isinstance(x, list) and [tuple(t.shape[-2:]) for t in x] == [(256, 256), (384, 384)]
    res = svc.analyze(data)
    assert len(res["predictions"]) == 14
    assert sorted(seen) == [(0, (256, 256)), (1, (384, 384))]  # кожен член — свій розмір
    assert svc.health()["img_size"] == [256, 384]
    assert svc.heatmap(data, 2)[:2] == b"\xff\xd8"  # Grad-CAM першого члена на його вході


def test_single_champion_384_uses_its_size(env):
    from mediscan.api.service import MediScanService

    tmp, _a, b = env
    info = reg.promote_run(b.name)
    assert info["img_size"] == 384 and info["preprocess"]["img_size"] == 384
    svc = MediScanService.from_champion(torch.device("cpu"), use_nlp=False)
    x = svc.preprocess(_jpeg())
    assert isinstance(x, torch.Tensor) and tuple(x.shape[-2:]) == (384, 384)
    # старий champion.json без поля preprocess -> береться config.yaml рану
    cj = json.loads((tmp / "models" / "champion.json").read_text(encoding="utf-8"))
    cj.pop("preprocess")
    cj["img_size"] = 256
    (tmp / "models" / "champion.json").write_text(json.dumps(cj), encoding="utf-8")
    assert reg.champion_specs()[0].img_size == 384
