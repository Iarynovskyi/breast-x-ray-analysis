"""CV-тренер: той самий цикл, що й у scripts_training/train_asl.py, але всі гіперпараметри — з конфігу.

Рецепт (не змінено): ASL з маскою -1; `warmup_epochs` епох linear probing (бекбон заморожений,
LR голови = lr * head_warmup_lr_mult); потім розморожування з дискримінативними LR
(бекбон lr * backbone_lr_mult, wd * backbone_wd_mult), AdamW, CosineAnnealingLR, grad accumulation,
early stop по val macro AUROC. AMP/EMA/нові LR сюди НЕ додано (P1-1, окремий ран).

Нове: history.csv по епохах (LR груп, loss, val macro і 14 класів, час, img/s), лог у logs/train.log,
test лише з final=True (правило 7).
"""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from mediscan.config import Config
from mediscan.constants import LABELS
from mediscan.data.dataset import MIMICDataset
from mediscan.data.labels import load_labels
from mediscan.data.transforms import get_transforms
from mediscan.evaluation.metrics import masked_auroc_per_class
from mediscan.models.classifier import MIMICModel
from mediscan.paths import ProjectPaths
from mediscan.training.losses import build_loss, masked_mean_loss
from mediscan.utils.device import get_device
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


def seed_like_legacy(seed: int, deterministic: bool, cudnn_benchmark: bool) -> None:
    """Як у train_asl: torch/numpy/random; cudnn — з конфігу (дефолт = поведінка PyTorch, як раніше)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark


def build_transforms(cfg: Config, is_train: bool):
    is_xrv = cfg.model.arch == "xrv_densenet121"
    return get_transforms(
        is_train=is_train,
        is_xrv=is_xrv,
        img_size=cfg.data.img_size,
        clahe_clip_train=cfg.data.clahe_clip_train,
        clahe_clip_eval=cfg.data.clahe_clip_eval,
    )


def load_split(cfg: Config, paths: ProjectPaths, split: str):
    name = {"train": cfg.data.train_csv, "val": cfg.data.val_csv, "test": cfg.data.test_csv}[split]
    if cfg.data.uncertain_policy != "ignore":
        raise ValueError(f"data.uncertain_policy={cfg.data.uncertain_policy!r} ще не реалізовано (P1-2)")
    df = load_labels(str(paths.split(name)))
    if cfg.data.limit:
        df = df.head(cfg.data.limit).copy()
    return df


def build_model(cfg: Config, pretrained: bool | None = None) -> MIMICModel:
    return MIMICModel(
        model_name=cfg.model.arch,
        num_classes=len(LABELS),
        pretrained=cfg.model.pretrained if pretrained is None else pretrained,
        dropout=cfg.model.dropout,
        drop_path_rate=cfg.model.drop_path_rate,
    )


def resolved_hparams(cfg: Config) -> dict[str, Any]:
    """Ефективні гіперпараметри (те, що реально піде в оптимізатор). Формат як config у старому metrics.json."""
    t, m = cfg.train, cfg.model
    return {
        "model_name": m.arch,
        "num_epochs": t.epochs,
        "batch_size": t.batch_size,
        "accum_steps": t.accum_steps,
        "effective_batch": t.batch_size * t.accum_steps,
        "lr_head": t.lr,
        "lr_head_warmup": t.lr * t.head_warmup_lr_mult,
        "lr_backbone": t.lr * m.backbone_lr_mult,
        "bb_lr_mult": m.backbone_lr_mult,
        "weight_decay_head": t.weight_decay,
        "weight_decay_backbone": t.weight_decay * m.backbone_wd_mult,
        "scheduler": f"CosineAnnealingLR(T_max={t.epochs - t.warmup_epochs}, eta_min={t.eta_min})",
        "warmup_epochs_linear_probe": t.warmup_epochs,
        "dropout": m.dropout,
        "drop_path_rate": m.drop_path_rate
        if m.drop_path_rate is not None
        else (0.25 if "convnext" in m.arch else None),
        "seed": cfg.runtime.seed,
        "loss": "ASL",
        "asl_params": {"gamma_neg": t.asl_gamma_neg, "gamma_pos": t.asl_gamma_pos, "clip": t.asl_clip},
        "uncertain_labels": "U-Ignore (mask -1)",
        "early_stop_patience": t.patience,
        "img_size": cfg.data.img_size,
        "is_xrv": m.arch == "xrv_densenet121",
        "limit": cfg.data.limit,
    }


def _loader(ds, batch_size, shuffle, num_workers, prefetch):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch if num_workers > 0 else None,
    )


class _HistoryCSV:
    def __init__(self, path: Path):
        self.path = path
        self.fields = [
            "epoch",
            "phase",
            "lr_backbone",
            "lr_head",
            "train_loss",
            "val_loss",
            "val_macro",
            *[f"val_{n}" for n in LABELS],
            "epoch_sec",
            "img_per_sec",
            "is_best",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writeheader()

    def append(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


def train_cv(cfg: Config, paths: ProjectPaths, run_dir: Path, final: bool = False) -> dict[str, Any]:
    t, m = cfg.train, cfg.model
    seed_like_legacy(cfg.runtime.seed, cfg.runtime.deterministic, cfg.runtime.cudnn_benchmark)
    device = get_device(cfg.runtime.device)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pth"
    if best_path.exists():
        raise FileExistsError(f"{best_path} уже існує — новий ран має писати в нову папку")

    train_df, val_df = load_split(cfg, paths, "train"), load_split(cfg, paths, "val")
    train_ds = MIMICDataset(train_df, image_dir=str(paths.images_root), transform=build_transforms(cfg, True))
    val_ds = MIMICDataset(val_df, image_dir=str(paths.images_root), transform=build_transforms(cfg, False))
    nw = cfg.runtime.num_workers
    train_loader = _loader(train_ds, t.batch_size, True, nw, 2)
    val_loader = _loader(val_ds, t.batch_size, False, nw, 4)
    log.info("Дані: train %d, val %d | модель %s | device %s", len(train_ds), len(val_ds), m.arch, device)

    model = build_model(cfg).to(device)
    for p in model.backbone.parameters():
        p.requires_grad = False
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t.lr * t.head_warmup_lr_mult,
        weight_decay=t.weight_decay,
    )
    criterion = build_loss(t)
    scheduler = None
    unfrozen = False
    best_auroc, bad_epochs, best_epoch = 0.0, 0, None
    history: dict[str, Any] = {"train_loss": [], "val_loss": [], "val_auroc": [], "per_class_val_auroc": []}
    hist_csv = _HistoryCSV(run_dir / "history.csv")

    for epoch in range(t.epochs):
        if epoch == t.warmup_epochs and not unfrozen:
            log.info("Розморожуємо бекбон (епоха %d): дискримінативні LR", epoch + 1)
            for p in model.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(
                [
                    {
                        "params": model.backbone.parameters(),
                        "lr": t.lr * m.backbone_lr_mult,
                        "weight_decay": t.weight_decay * m.backbone_wd_mult,
                    },
                    {"params": model.classifier.parameters(), "lr": t.lr, "weight_decay": t.weight_decay},
                ]
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=(t.epochs - t.warmup_epochs), eta_min=t.eta_min
            )
            unfrozen = True
        lr_bb = optimizer.param_groups[0]["lr"] if unfrozen else 0.0
        lr_head = optimizer.param_groups[-1]["lr"]

        t0 = time.time()
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        for batch_idx, (images, labels) in enumerate(
            tqdm(train_loader, leave=False, desc=f"Ep {epoch + 1}/{t.epochs}")
        ):
            images, labels = images.to(device), labels.to(device)
            loss = masked_mean_loss(criterion, model(images), labels) / t.accum_steps
            loss.backward()
            if (batch_idx + 1) % t.accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
            train_loss += loss.item() * t.accum_steps
        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss, ys, ps = 0.0, [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += masked_mean_loss(criterion, outputs, labels).item()
                ys.append(labels.cpu().numpy())
                ps.append(torch.sigmoid(outputs).cpu().numpy())
        avg_val = val_loss / len(val_loader)
        per_class = masked_auroc_per_class(np.vstack(ys), np.vstack(ps), list(LABELS))
        scores = [v for v in per_class.values() if v is not None]
        mean_auroc = float(np.mean(scores)) if scores else 0.0
        dt = time.time() - t0

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_auroc"].append(mean_auroc)
        history["per_class_val_auroc"].append(per_class)

        is_best = mean_auroc > best_auroc
        log.info(
            "Епоха %2d/%d | train %.4f | val %.4f | val macro AUROC %.4f | %.0f c%s",
            epoch + 1,
            t.epochs,
            avg_train,
            avg_val,
            mean_auroc,
            dt,
            " | ⭐ best" if is_best else "",
        )
        hist_csv.append(
            {
                "epoch": epoch + 1,
                "phase": "finetune" if unfrozen else "linear_probe",
                "lr_backbone": lr_bb,
                "lr_head": lr_head,
                "train_loss": round(avg_train, 6),
                "val_loss": round(avg_val, 6),
                "val_macro": round(mean_auroc, 6),
                **{f"val_{k}": (round(v, 6) if v is not None else "") for k, v in per_class.items()},
                "epoch_sec": round(dt, 1),
                "img_per_sec": round((len(train_ds) + len(val_ds)) / max(dt, 1e-9), 1),
                "is_best": int(is_best),
            }
        )

        if is_best:
            best_auroc, best_epoch, bad_epochs = mean_auroc, epoch + 1, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= t.patience:
                log.info("Early stopping: %d епохи без покращення val AUROC", t.patience)
                break
        if unfrozen and scheduler is not None:
            scheduler.step()

    if not best_path.exists():  # усі AUROC = 0 (напр. без позитивів) — зберігаємо останні ваги
        torch.save(model.state_dict(), best_path)
    history.update(
        best_val_auroc=float(best_auroc),
        best_epoch=best_epoch,
        epochs_run=len(history["val_auroc"]),
        best_weights_path=str(best_path),
    )

    if final:
        log.warning("FINAL: оцінка на test (правило 7 — лише для фінального звіту)")
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        test_df = load_split(cfg, paths, "test")
        test_ds = MIMICDataset(test_df, image_dir=str(paths.images_root), transform=build_transforms(cfg, False))
        from mediscan.evaluation.predict import predict_loader

        p, y = predict_loader(model, DataLoader(test_ds, batch_size=t.test_batch_size, shuffle=False), device)
        pc = masked_auroc_per_class(y, p, list(LABELS))
        history["final_test_auroc"] = float(np.mean([v for v in pc.values() if v is not None]))
        history["per_class_test_auroc"] = pc
    return history
