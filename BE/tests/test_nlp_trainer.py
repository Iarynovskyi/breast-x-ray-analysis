"""NLP-тренер на синтетиці (CPU, крихітна модель) — перевірка механіки, НЕ перенавчання справжньої моделі."""

import csv
import json

import cv2
import numpy as np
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
