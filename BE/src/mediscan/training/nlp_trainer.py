"""NLP-тренер (LSTM-декодер звітів) з виправленнями CLAUDE.md, розділ 8. Заміна scripts_training/train_custom_nlp.py.

Виправлено:
- 8.2 спліти по пацієнтах: train/val/test беруться зі strict_{train,val,test} (patient-disjoint), а не random_split;
  пари «знімок-звіт», яких немає в жодному спліті, не використовуються;
- 8.3 один <SOS>: лише Vocabulary.numericalize (nlp_config.sos_prefix = 1);
- 8.4 заморожений енкодер у eval(): drop_path і dropout енкодера вимкнені;
- 8.5 val/test без аугментацій;
- 8.6 vocab.json і nlp_config.json зберігаються поруч з вагами.

УВАГА: перенавчання NLP — лише з дозволу автора. Модуль не запускається автоматично.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from mediscan.data.transforms import get_transforms
from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary
from mediscan.paths import ProjectPaths, get_paths
from mediscan.utils.device import get_device
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


class ReportDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocabulary, transform, images_root: Path):
        self.df = df.reset_index(drop=True)
        self.vocab, self.transform, self.images_root = vocab, transform, Path(images_root)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.cvtColor(cv2.imread(str(self.images_root / row["jpg_path"])), cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        return img, torch.tensor(self.vocab.numericalize(str(row["full_report"])))  # один SOS


class PadCollate:
    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        return imgs, pad_sequence([b[1] for b in batch], batch_first=True, padding_value=self.pad_idx)


def patient_splits(paths: ProjectPaths, pairs_csv: Path | None = None) -> dict[str, pd.DataFrame]:
    """Пари зі звітом, розкладені за strict-сплітами (пацієнти не перетинаються)."""
    pairs = pd.read_csv(pairs_csv or paths.nlp("multimodal_dataset.csv"))
    out = {}
    for s in ("train", "val", "test"):
        ids = set(pd.read_csv(paths.split(f"strict_{s}.csv"), usecols=["jpg_path"])["jpg_path"])
        out[s] = pairs[pairs["jpg_path"].isin(ids)].copy()
    return out


def train_nlp(
    encoder_arch: str,
    encoder_weights: str,
    run_dir: Path | None = None,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    embed_size: int = 256,
    hidden_size: int = 512,
    freq_threshold: int = 3,
    num_workers: int = 2,
    device: str = "auto",
    paths: ProjectPaths | None = None,
    pairs_csv: Path | None = None,
) -> Path:
    paths = paths or get_paths()
    dev = get_device(device)
    run_dir = Path(run_dir or paths.runs_root / f"nlp_{datetime.now():%Y%m%d_%H%M%S}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "nlp.pth").exists():
        raise FileExistsError(run_dir / "nlp.pth")

    splits = patient_splits(paths, pairs_csv)
    vocab = Vocabulary(freq_threshold)
    vocab.build_vocabulary(splits["train"]["full_report"].astype(str).tolist())  # словник лише з train
    vocab.save(run_dir / "vocab.json")
    is_xrv = encoder_arch == "xrv_densenet121"
    pad = vocab.stoi["<PAD>"]

    def loader(df, train):
        ds = ReportDataset(df, vocab, get_transforms(is_train=train, is_xrv=is_xrv), paths.images_root)
        return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, collate_fn=PadCollate(pad))

    train_dl, val_dl = loader(splits["train"], True), loader(splits["val"], False)
    model = CustomMedicalCaptioner(embed_size, hidden_size, len(vocab), encoder_weights, model_name=encoder_arch)
    model.to(dev)
    for p in model.encoder.parameters():
        p.requires_grad = False
    criterion = nn.CrossEntropyLoss(ignore_index=pad)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history = {"train_loss": [], "val_loss": []}
    best = float("inf")

    for epoch in range(epochs):
        model.train()
        model.encoder.eval()  # 8.4: заморожений енкодер без drop_path/dropout
        tot = 0.0
        for imgs, caps in train_dl:
            imgs, caps = imgs.to(dev), caps.to(dev)
            optimizer.zero_grad()
            out = model(imgs, caps)
            loss = criterion(out.reshape(-1, out.shape[2]), caps.reshape(-1))
            loss.backward()
            optimizer.step()
            tot += loss.item()
        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for imgs, caps in val_dl:
                imgs, caps = imgs.to(dev), caps.to(dev)
                out = model(imgs, caps)
                vtot += criterion(out.reshape(-1, out.shape[2]), caps.reshape(-1)).item()
        tl, vl = tot / max(len(train_dl), 1), vtot / max(len(val_dl), 1)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        log.info("NLP епоха %d/%d | train %.4f | val %.4f", epoch + 1, epochs, tl, vl)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), run_dir / "nlp.pth")

    cfg = {
        "weights": (run_dir / "nlp.pth").relative_to(paths.root).as_posix()
        if run_dir.is_relative_to(paths.root)
        else str(run_dir / "nlp.pth"),
        "vocab_file": "vocab.json",
        "encoder_arch": encoder_arch,
        "encoder_weights": str(encoder_weights),
        "embed_size": embed_size,
        "hidden_size": hidden_size,
        "vocab_size": len(vocab),
        "vocab_freq_threshold": freq_threshold,
        "sos_prefix": 1,
        "splits": {k: len(v) for k, v in splits.items()},
        "history": history,
        "best_val_loss": best,
    }
    (run_dir / "nlp_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir
