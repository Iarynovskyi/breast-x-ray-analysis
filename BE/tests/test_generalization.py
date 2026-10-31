"""Узагальнення (28.10): фото-спотворення, профіль аугментацій photo, eval-domains, robustness, input guard, колонки.

Усе на синтетиці й CPU: крихітні JPEG у tmp, resnet18 без претрейну.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from mediscan.constants import LABELS
from mediscan.data.photo_aug import DISTORTIONS, ROBUSTNESS_LEVELS, apply_distortion, seeded_rng
from tests.fake_runs import make_run


def _gray(h=240, w=200, seed=0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 3)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
    return np.repeat(g[..., None], 3, axis=2)


# ---------------------------------------------------------------- спотворення і профіль photo
def test_distortions_deterministic_gray_and_all_levels():
    img = _gray()
    assert set(ROBUSTNESS_LEVELS) == set(DISTORTIONS)
    for name, levels in ROBUSTNESS_LEVELS.items():
        assert 2 <= len(levels) <= 3
        for lv in levels:
            a = apply_distortion(img, name, lv, seeded_rng(5, name, lv))
            b = apply_distortion(img, name, lv, seeded_rng(5, name, lv))
            assert a.dtype == np.uint8 and a.ndim == 3 and np.array_equal(a, b), name
            assert np.array_equal(a[..., 0], a[..., 1]) or name == "jpeg", name  # рентген лишається сірим
            if name != "crop":
                assert a.shape == img.shape
    assert apply_distortion(img, "crop", 0.8, seeded_rng(0, "crop", 0.8)).shape[:2] == (192, 160)
    with pytest.raises(ValueError):
        apply_distortion(img, "nope", 1.0, seeded_rng(0, "nope", 1.0))


def test_photo_profile_only_changes_train():
    import albumentations as A

    from mediscan.data.transforms import get_transforms

    default = get_transforms(is_train=True)
    explicit = get_transforms(is_train=True, aug_profile="default")
    assert [type(t).__name__ for t in default.transforms] == [type(t).__name__ for t in explicit.transforms]
    photo = get_transforms(is_train=True, aug_profile="photo")
    assert isinstance(photo.transforms[0], A.Sequential) and len(photo.transforms) == len(default.transforms) + 1
    ev = get_transforms(is_train=False, aug_profile="photo")  # eval не змінюється
    assert [type(t).__name__ for t in ev.transforms] == [
        type(t).__name__ for t in get_transforms(is_train=False).transforms
    ]
    out = photo(image=_gray())["image"]
    assert tuple(out.shape) == (3, 256, 256)
    with pytest.raises(ValueError):
        get_transforms(aug_profile="bogus")


def test_photo_config_matches_run055_recipe():
    from mediscan.config import ConfigError, load_experiment

    cfg = load_experiment("cs_photoaug_ft055", [])
    assert cfg.data.aug_profile == "photo" and cfg.data.sources == ["mimic"] and cfg.data.val_source == "mimic"
    assert cfg.model.init_from == "runs/run_054_convnext_small_chexpert_pre8/best.pth"
    assert cfg.model.backbone_lr_mult == 0.15 and cfg.train.epochs == 6 and cfg.train.warmup_epochs == 1
    assert cfg.model.arch == "convnext_small" and cfg.train.ema and cfg.train.temperature == "platt"
    assert load_experiment("mimic_finetune_from_chexpert", []).data.aug_profile == "default"
    with pytest.raises(ConfigError):
        load_experiment("cs_photoaug_ft055", ["data.aug_profile=bogus"])


# ---------------------------------------------------------------- синтетичне середовище з картинками
def _write_split(path, root, n, prefix, seed, subj_prefix=""):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rel = f"{prefix}/img{i:03d}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / rel), _gray(160 + i % 7, 140, seed=seed * 100 + i))
        lab = (rng.random(len(LABELS)) < 0.5).astype(float)
        rows.append(
            {
                "dicom_id": f"{prefix}_{i}",
                "subject_id": f"{subj_prefix}{i // 2}" if subj_prefix else i // 2,
                "study_id": i,
                "ViewPosition": "AP",
                "jpg_path": rel,
                **dict(zip(LABELS, lab, strict=True)),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


@pytest.fixture
def genv(tmp_path, monkeypatch):
    """runs/ (3 рани + ансамбль), MIMIC val і CheXpert val/radiologist з картинками."""
    import mediscan.models.registry as reg

    splits, chx_splits = tmp_path / "splits", tmp_path / "chx_splits"
    imgs, chx_imgs = tmp_path / "imgs", tmp_path / "chx_imgs"
    for d in (splits, chx_splits, imgs, chx_imgs):
        d.mkdir()
    runs = tmp_path / "runs"
    for k, v in {
        "ROOT": tmp_path,
        "RUNS_ROOT": runs,
        "SPLITS_ROOT": splits,
        "IMAGES_ROOT": imgs,
        "CHEXPERT_SPLITS_ROOT": chx_splits,
        "CHEXPERT_IMAGES_ROOT": chx_imgs,
        "MODELS_ROOT": tmp_path / "models",
    }.items():
        monkeypatch.setenv(f"MEDISCAN_{k}", str(v))
    monkeypatch.setattr(reg, "PROJECT_ROOT", str(tmp_path))
    mv = _write_split(splits / "strict_val.csv", imgs, 24, "m", 1)
    _write_split(chx_splits / "chexpert_val.csv", chx_imgs, 24, "cv", 2, subj_prefix="chx_")
    rad = _write_split(chx_splits / "chexpert_valid_radiologist.csv", chx_imgs, 24, "cr", 3, subj_prefix="chx_r")
    # radiologist: один клас майже без позитивів -> «н/д»
    rad["Fracture"] = 0.0
    rad.loc[0, "Fracture"] = 1.0
    rad.to_csv(chx_splits / "chexpert_valid_radiologist.csv", index=False)

    from mediscan.evaluation.calibration import logits_from_probs

    y = mv[list(LABELS)].to_numpy(np.float32)
    rng = np.random.default_rng(0)
    df = mv[["dicom_id", "subject_id", "study_id", "ViewPosition", "jpg_path"]]
    pre = make_run(runs, "run_501_resnet18_pre", rng.normal(size=y.shape), y, df)
    a = make_run(runs, "run_502_resnet18_a", rng.normal(size=y.shape), y, df)
    b = make_run(runs, "run_503_resnet18_b", rng.normal(size=y.shape), y, df)
    (pre / "config.yaml").write_text(
        "data:\n  sources: [chexpert]\n  val_source: chexpert\nmodel:\n  arch: resnet18\n", encoding="utf-8"
    )
    (a / "config.yaml").write_text(
        "data:\n  sources: [mimic]\nmodel:\n  arch: resnet18\n  init_from: runs/run_501_resnet18_pre/best.pth\n",
        encoding="utf-8",
    )
    (b / "config.yaml").write_text("data:\n  sources: [mimic]\nmodel:\n  arch: resnet18\n", encoding="utf-8")
    # різні ваги у членів
    from mediscan.models.classifier import MIMICModel

    torch.manual_seed(7)
    torch.save(MIMICModel("resnet18", pretrained=False).state_dict(), b / "best.pth")
    ens = runs / "ens_001_ab"
    ens.mkdir()
    (ens / "members.json").write_text(
        json.dumps({"kind": "ensemble", "members": [{"run": a.name}, {"run": b.name}]}), encoding="utf-8"
    )
    _ = logits_from_probs
    return tmp_path, a, b, ens


def test_eval_domains_single_and_ensemble(genv):
    from mediscan.evaluation.domains import compare_domains, eval_domains, format_domains, load_domains

    _tmp, a, b, ens = genv
    dev = torch.device("cpu")
    out, res = eval_domains(a.name, device=dev, n_boot=20, min_count=2, num_workers=0)
    assert out == a / "domains.json" and load_domains(a)["run"] == a.name
    d = res["domains"]
    assert set(d) == {"mimic_val", "chexpert_val", "chexpert_valid_radiologist"}
    # mimic_val узято з predictions_val.npz рану (те саме число, що в metrics)
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc
    from mediscan.evaluation.predict import load_predictions

    pr = load_predictions(a / "predictions_val.npz")
    assert d["mimic_val"]["macro"] == pytest.approx(masked_macro_weighted_auroc(pr["labels"], pr["logits"], LABELS)[0])
    rad = d["chexpert_valid_radiologist"]
    assert "Fracture" not in rad["valid_classes"] and rad["per_class"]["Fracture"]["auroc"] is None
    assert "Fracture" not in res["common_classes"]
    assert rad["macro_ci"][0] <= rad["macro"] <= rad["macro_ci"][1] or rad["macro_ci"][0] is None
    # претрейн на CheXpert успадковується через init_from -> «не повністю зовнішній»
    assert res["chexpert_exposure"] and "не повністю зовнішній" in res["chexpert_note"]
    assert (a / "predictions_chexpert_val.npz").exists()
    assert "н/д" in format_domains(res)

    _, rb = eval_domains(b.name, device=dev, n_boot=0, min_count=2, num_workers=0)
    assert not rb["chexpert_exposure"]
    _, re_ = eval_domains(ens.name, device=dev, n_boot=0, min_count=2, num_workers=0)
    assert re_["kind"] == "ensemble" and re_["chexpert_exposure"]  # член a бачив CheXpert
    # ансамбль = середнє логітів членів (з кешів)
    with np.load(a / "predictions_chexpert_val.npz") as za, np.load(b / "predictions_chexpert_val.npz") as zb:
        mean = (za["logits"] + zb["logits"]) / 2
        yl = za["labels"]
    exp = masked_macro_weighted_auroc(yl, mean, LABELS)[0]
    assert re_["domains"]["chexpert_val"]["macro"] == pytest.approx(exp, abs=1e-6)
    cmp = compare_domains(a.name, b.name, n_boot=20, min_count=2)
    assert cmp["chexpert_val"]["macro"]["delta"] == pytest.approx(
        res["domains"]["chexpert_val"]["macro"] - rb["domains"]["chexpert_val"]["macro"], abs=1e-9
    )


def test_eval_domains_limit_writes_to_smoke(genv):
    from mediscan.evaluation.domains import eval_domains, load_domains

    tmp, a, _b, _ens = genv
    out, res = eval_domains(a.name, device=torch.device("cpu"), n_boot=0, min_count=1, limit=6, num_workers=0)
    assert out.parent == tmp / "runs" / "_smoke" / f"domains_{a.name}" and res["limit"] == 6
    assert not (a / "domains.json").exists() and not (a / "predictions_chexpert_val.npz").exists()
    assert load_domains(out.parent) is None  # smoke не потрапляє в лідерборд


def test_robustness_ensemble_reuses_member_cache(genv):
    from mediscan.evaluation.robustness import format_robustness, run_robustness

    _tmp, a, b, ens = genv
    dev = torch.device("cpu")
    _, ra = run_robustness(a.name, device=dev, n_boot=0, num_workers=0, clahe_n=3)
    n_settings = sum(len(v) for v in ROBUSTNESS_LEVELS.values())
    assert len(ra["settings"]) == n_settings and (a / "robustness_val.npz").exists()
    assert ra["mean_drop"] == pytest.approx(np.mean([r["drop"] for r in ra["settings"].values()]))
    for r in ra["settings"].values():
        assert r["drop"] == pytest.approx(ra["clean_macro"] - r["macro"])
    assert set(ra["clahe_check"]) == set(ra["settings"])
    assert all(v["ratio"] >= 0 for v in ra["clahe_check"].values())
    # ансамбль: член a з кешу (mtime не змінюється), b рахується
    mt = (a / "robustness_val.npz").stat().st_mtime_ns
    _, re_ = run_robustness(ens.name, device=dev, n_boot=0, num_workers=0, clahe_n=0)
    assert (a / "robustness_val.npz").stat().st_mtime_ns == mt and (b / "robustness_val.npz").exists()
    assert re_["kind"] == "ensemble" and "Середнє падіння" in format_robustness(re_)
    # повтор того самого рану — детерміновано
    _, ra2 = run_robustness(a.name, device=dev, n_boot=0, num_workers=0, clahe_n=0)
    assert ra2["mean_drop"] == pytest.approx(ra["mean_drop"])


def test_leaderboard_and_compare_generalization_columns(genv):
    from mediscan.evaluation.compare import compare_runs, format_comparison
    from mediscan.evaluation.domains import eval_domains
    from mediscan.evaluation.robustness import run_robustness
    from mediscan.reporting.leaderboard import FIELDS, collect_runs

    tmp, a, b, _ens = genv
    dev = torch.device("cpu")
    for r in (a, b):
        eval_domains(r.name, device=dev, n_boot=0, min_count=2, num_workers=0)
        run_robustness(r.name, device=dev, n_boot=0, num_workers=0, clahe_n=0)
    for col in ("chexpert_val_macro", "chexpert_rad_macro", "domains_common_mean", "robust_mean_drop"):
        assert col in FIELDS
    rows = {r["run_id"]: r for r in collect_runs(tmp / "runs")}
    assert isinstance(rows[a.name]["robust_mean_drop"], float) and rows[a.name]["chexpert_seen"] is True
    assert rows[b.name]["chexpert_seen"] is False and rows["run_501_resnet18_pre"]["robust_mean_drop"] == ""
    res = compare_runs(a.name, b.name, n_boot=20)
    gen = res["generalization"]
    assert gen["domains"]["chexpert_val"] is not None and gen["robust_mean_drop"]["a"] is not None
    txt = format_comparison(res)
    assert "CheXpert valid (радіологи)" in txt and "Сер. падіння robustness" in txt


# ---------------------------------------------------------------- захист входу API
def test_quality_warnings():
    from mediscan.api.input_guard import quality_warnings

    ok, _ = quality_warnings(_gray(256, 220))
    assert ok == []
    codes = lambda img: {w["code"] for w in quality_warnings(img)[0]}  # noqa: E731
    assert "too_dark" in codes((_gray() * 0.05).astype(np.uint8))
    assert "too_small" in codes(_gray(80, 60))
    assert "blurry" in codes(cv2.GaussianBlur(_gray(), (0, 0), 12))
    col = _gray()
    col[..., 0] = 255 - col[..., 0]
    assert "not_xray_color" in codes(col)
    tint = _gray().astype(np.int16)
    tint[..., 2] += 12
    assert "colored" in codes(np.clip(tint, 0, 255).astype(np.uint8))


def _fake_detector(dim=512, intercept=-4.0):
    from mediscan.api.input_guard import ViewDetector

    comps = np.eye(dim, dtype=np.float32)[:2]
    return ViewDetector(
        np.zeros(dim, np.float32),
        comps,
        np.ones(2, np.float32),
        float(dim),
        np.zeros(dim, np.float32),
        intercept,
        1.0,
        2.0,
        "x",
        {},
    )


def test_view_detector_scores_and_verdict():
    from mediscan.api.input_guard import guard_verdict

    det = _fake_detector(4)
    s = det.scores(np.array([[0, 0, 0, 0], [10, 10, 10, 10]], np.float32))
    assert det.distance(np.zeros((1, 4)))[0] == 0
    assert s["p_not_frontal"][0] < 0.05 and s["feature_score"][0] == 0 and s["feature_score"][1] == 1.0
    w, score, unrel = guard_verdict([], {k: float(v[1]) for k, v in s.items()})
    assert unrel and score == 1.0 and w[0]["code"] == "unusual_image"
    w, score, unrel = guard_verdict([], {k: float(v[0]) for k, v in s.items()})
    assert not unrel and w == []
    lat = _fake_detector(4, intercept=4.0).scores(np.zeros((1, 4), np.float32))
    w, _, unrel = guard_verdict([], {k: float(v[0]) for k, v in lat.items()})
    assert unrel and w[0]["code"] == "not_frontal"


def test_api_returns_guard_fields_and_keeps_contract():
    from fastapi.testclient import TestClient

    from mediscan.api.app import create_app
    from mediscan.api.service import MediScanService
    from mediscan.models.classifier import MIMICModel

    torch.manual_seed(0)
    model = MIMICModel("resnet18", pretrained=False)
    svc = MediScanService(
        model,
        "resnet18",
        dict.fromkeys(LABELS, 0.5),
        torch.device("cpu"),
        info={"run": "t"},
        view_detector=_fake_detector(model.classifier[1].in_features),
    )
    jpg = cv2.imencode(".jpg", _gray(256, 220))[1].tobytes()
    with TestClient(create_app(service=svc, settings={"max_upload_mb": 1})) as c:
        j = c.post("/api/analyze", files={"file": ("x.jpg", jpg, "image/jpeg")}).json()
        assert {"status", "global_report", "predictions"} <= set(j) and len(j["predictions"]) == 14
        assert j["input_warnings"] == [] and 0 <= j["ood_score"] <= 1 and j["unreliable"] is False
        tiny = cv2.imencode(".jpg", _gray(70, 60))[1].tobytes()
        j2 = c.post("/api/analyze", files={"file": ("x.jpg", tiny, "image/jpeg")}).json()
        assert j2["unreliable"] is True and any(w["code"] == "too_small" for w in j2["input_warnings"])
        assert len(j2["predictions"]) == 14  # передбачення не блокуються
        h = c.get("/api/health").json()
        assert h["input_guard"] is True
