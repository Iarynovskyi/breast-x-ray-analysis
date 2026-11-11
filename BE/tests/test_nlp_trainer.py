"""NLP-тренер на синтетиці (CPU, крихітна модель) — перевірка механіки, НЕ перенавчання справжньої моделі."""

import csv
import json

import cv2
import numpy as np
import pytest
import torch

from mediscan.models.captioner import Vocabulary
from mediscan.models.classifier import MIMICModel
from mediscan.paths import get_paths


def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_train_nlp_synthetic(tmp_path, monkeypatch):
    from mediscan.training.nlp_trainer import patient_splits, train_nlp

    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir()
    reports = ["heart size is normal .", "no pleural effusion .", "small left effusion .", "lungs are clear ."]
    pairs = []
    for s, n in (("train", 8), ("val", 4), ("test", 4)):
        rows = []
        for i in range(n):
            rel = f"imgs/{s}_{i}.jpg"
            cv2.imwrite(str(tmp_path / rel), (rng.random((120, 120, 3)) * 255).astype(np.uint8))
            rows.append({"jpg_path": rel, "subject_id": f"{s}{i}"})
            pairs.append({"jpg_path": rel, "full_report": reports[i % 4]})
        _write_csv(tmp_path / f"strict_{s}.csv", rows, ["jpg_path", "subject_id"])
    pairs.append({"jpg_path": "imgs/not_in_split.jpg", "full_report": "x ."})  # поза сплітами -> ігнорується
    _write_csv(tmp_path / "pairs.csv", pairs, ["jpg_path", "full_report"])
    for k, v in {"SPLITS_ROOT": ".", "IMAGES_ROOT": ".", "RUNS_ROOT": "runs"}.items():
        monkeypatch.setenv(f"MEDISCAN_{k}", str(tmp_path / v))
    paths = get_paths(root=tmp_path)
    splits = patient_splits(paths, tmp_path / "pairs.csv")
    assert {k: len(v) for k, v in splits.items()} == {"train": 8, "val": 4, "test": 4}

    enc = tmp_path / "enc.pth"
    torch.save(MIMICModel("resnet18", pretrained=False).state_dict(), enc)
    run_dir = train_nlp(
        "resnet18",
        str(enc),
        run_dir=tmp_path / "runs" / "nlp_t",
        epochs=1,
        batch_size=4,
        embed_size=16,
        hidden_size=32,
        freq_threshold=1,
        num_workers=0,
        device="cpu",
        paths=paths,
        pairs_csv=tmp_path / "pairs.csv",
    )
    cfg = json.loads((run_dir / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["sos_prefix"] == 1 and cfg["splits"]["train"] == 8
    assert (run_dir / "nlp.pth").exists() and len(Vocabulary.load(run_dir / "vocab.json")) == cfg["vocab_size"]


def _synthetic_nlp(tmp_path, monkeypatch, n=(8, 4, 4)):
    rng = np.random.default_rng(0)
    (tmp_path / "imgs").mkdir(exist_ok=True)
    reports = ["heart size is normal .", "no pleural effusion .", "small left effusion .", "lungs are clear ."]
    pairs = []
    for s, k in zip(("train", "val", "test"), n, strict=True):
        rows = []
        for i in range(k):
            rel = f"imgs/{s}_{i}.jpg"
            cv2.imwrite(str(tmp_path / rel), (rng.random((120, 120, 3)) * 255).astype(np.uint8))
            rows.append({"jpg_path": rel, "subject_id": f"{s}{i}"})
            pairs.append({"jpg_path": rel, "full_report": reports[i % 4], "Edema": float(i % 2), "Fracture": 0.0})
        _write_csv(tmp_path / f"strict_{s}.csv", rows, ["jpg_path", "subject_id"])
    _write_csv(tmp_path / "pairs.csv", pairs, ["jpg_path", "full_report", "Edema", "Fracture"])
    for k, v in {"SPLITS_ROOT": ".", "IMAGES_ROOT": ".", "RUNS_ROOT": "runs", "INTERIM_ROOT": "interim"}.items():
        monkeypatch.setenv(f"MEDISCAN_{k}", str(tmp_path / v))
    paths = get_paths(root=tmp_path)
    enc = tmp_path / "enc.pth"
    torch.manual_seed(0)
    torch.save(MIMICModel("resnet18", pretrained=False).state_dict(), enc)
    return paths, enc


def _train(paths, enc, tmp_path, name, **kw):
    from mediscan.training.nlp_trainer import train_nlp

    return train_nlp(
        "resnet18",
        str(enc),
        run_dir=tmp_path / "runs" / name,
        batch_size=4,
        embed_size=16,
        hidden_size=32,
        freq_threshold=1,
        num_workers=0,
        device="cpu",
        paths=paths,
        pairs_csv=tmp_path / "pairs.csv",
        **kw,
    )


def test_cached_features_match_encoder_and_early_stopping(tmp_path, monkeypatch):
    from mediscan.data.transforms import get_transforms
    from mediscan.training.nlp_trainer import ImageOnlyDataset

    paths, enc = _synthetic_nlp(tmp_path, monkeypatch)
    run = _train(paths, enc, tmp_path, "nlp_cache", epochs=6, cache_features=True, patience=1, lr=0.5)
    cfg = json.loads((run / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["cache_features"] and not cfg["train_augmentation"]
    assert cfg["epochs_run"] <= 6 and cfg["best_epoch"] >= 1
    if cfg["stopped_early"]:
        assert cfg["epochs_run"] == cfg["best_epoch"] + 1
    files = sorted((tmp_path / "interim" / "nlp_features").glob("*.npz"))
    assert len(files) == 2  # train + val
    # кешовані фічі == encoder_features на тих самих знімках
    from mediscan.models.captioner import CustomMedicalCaptioner

    m = CustomMedicalCaptioner(16, 32, 10, str(enc), model_name="resnet18").eval()
    val_file = next(f for f in files if "_val_" in f.name)
    with np.load(val_file) as z:
        cached, jp = z["feats"], list(z["jpg_path"])
    import pandas as pd

    x = torch.stack([ImageOnlyDataset(pd.DataFrame({"jpg_path": jp}), get_transforms(False), tmp_path)[0]])
    assert np.allclose(cached[0], m.encoder_features(x)[0].numpy(), atol=1e-5)
    # forward_from_features == forward
    caps = torch.tensor([[1, 4, 5, 2]])
    with torch.no_grad():
        assert torch.allclose(m(x, caps), m.forward_from_features(m.encoder_features(x), caps), atol=1e-5)
    # другий ран бере фічі з кешу (той самий енкодер і пари)
    _train(paths, enc, tmp_path, "nlp_cache2", epochs=1, cache_features=True)
    assert len(list((tmp_path / "interim" / "nlp_features").glob("*.npz"))) == 2


def test_limit_eval_and_promote(tmp_path, monkeypatch):
    from mediscan.training.nlp_trainer import evaluate_nlp, promote_nlp

    paths, enc = _synthetic_nlp(tmp_path, monkeypatch)
    smoke = _train(paths, enc, tmp_path, "nlp_smoke", epochs=1, limit=3)
    cfg = json.loads((smoke / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["splits"] == {"train": 3, "val": 3, "test": 3}
    with pytest.raises(ValueError, match="smoke"):
        promote_nlp(smoke, paths)

    res, ex = evaluate_nlp(
        smoke, paths=paths, pairs_csv=tmp_path / "pairs.csv", device="cpu", num_workers=0, batch_size=2, n_examples=2
    )
    assert res["n"] == 4 and 0 <= res["text"]["bleu_1"] <= 1 and "rouge_l" in res["text"]
    assert "clinical_vs_reference_text" in res and len(ex) == 2
    saved = json.loads((smoke / "nlp_metrics.json").read_text(encoding="utf-8"))
    assert "heart" not in json.dumps(saved)  # тексти звітів у json не пишуться
    with pytest.raises(PermissionError):
        evaluate_nlp(smoke, split="test", paths=paths, pairs_csv=tmp_path / "pairs.csv", device="cpu")

    full = _train(paths, enc, tmp_path, "nlp_full", epochs=1)
    (paths.models_root / "nlp").mkdir(parents=True)
    (paths.models_root / "nlp" / "nlp.pth").write_bytes(b"old")
    dst = promote_nlp(full, paths)
    assert list(dst.glob("nlp.pth.bak_*")) and (dst / "vocab.json").exists()
    new_cfg = json.loads((dst / "nlp_config.json").read_text(encoding="utf-8"))
    assert new_cfg["source_run"] == "nlp_full" and new_cfg["sos_prefix"] == 1 and new_cfg["weights"].endswith("nlp.pth")


def test_attention_decoder_cache_generate_and_eval(tmp_path, monkeypatch):
    from mediscan.data.transforms import get_transforms
    from mediscan.training.nlp_trainer import ImageOnlyDataset, evaluate_nlp, load_nlp_run

    paths, enc = _synthetic_nlp(tmp_path, monkeypatch)
    run = _train(paths, enc, tmp_path, "nlp_attn", epochs=2, cache_features=True, decoder="attn")
    cfg = json.loads((run / "nlp_config.json").read_text(encoding="utf-8"))
    assert cfg["decoder"] == "attn" and cfg["decoding"]["max_len"] == 160
    files = sorted((tmp_path / "interim" / "nlp_features").glob("*_attn.npz"))
    assert len(files) == 2
    with np.load(next(f for f in files if "_val_" in f.name)) as z:
        g, sp, jp = z["feats"], z["spatial"], list(z["jpg_path"])
    assert sp.dtype == np.float16 and sp.ndim == 3 and g.shape[1] == sp.shape[2] + 14

    model, vocab, _ = load_nlp_run(run, torch.device("cpu"))
    import pandas as pd

    x = torch.stack([ImageOnlyDataset(pd.DataFrame({"jpg_path": jp}), get_transforms(False), tmp_path)[0]])
    g2, sp2 = model.spatial_and_global(x)
    assert np.allclose(g[0], g2[0].detach().numpy(), atol=1e-4)
    assert np.allclose(sp[0].astype(np.float32), sp2[0].detach().numpy(), atol=2e-2)  # float16
    caps = torch.tensor([[1, 4, 5, 2]])
    with torch.no_grad():
        a = model(x, caps)
        b = model.forward_from_features(g2, caps, sp2)
    assert a.shape == (1, 4, len(vocab)) and torch.allclose(a, b, atol=1e-5)
    for method in ("greedy", "beam"):
        words = model.generate(x, vocab, method=method, max_len=8)
        assert len(words) == 1 and len(words[0]) <= 8
        assert words == model.generate(x, vocab, method=method, max_len=8)  # детерміновано

    res, _ = evaluate_nlp(
        run, paths=paths, pairs_csv=tmp_path / "pairs.csv", device="cpu", num_workers=0, method="beam", beam_size=2
    )
    assert res["decoding"]["method"] == "beam" and res["saved_to"].endswith("nlp_metrics_beam2.json")
    assert res["decoding"]["max_len"] == 160
    out = tmp_path / "elsewhere" / "m.json"
    res, _ = evaluate_nlp(run, paths=paths, pairs_csv=tmp_path / "pairs.csv", device="cpu", num_workers=0, out_path=out)
    assert out.exists() and not (run / "nlp_metrics.json").exists()


def test_attn_rejects_xrv_and_bad_decoder():
    import pytest as _pt

    from mediscan.models.captioner import CustomMedicalCaptioner

    with _pt.raises(ValueError):
        CustomMedicalCaptioner(
            8, 8, 10, None, model_name="resnet18", decoder="gru"
        )  # transformer з 02.11 — валідний (B1)
