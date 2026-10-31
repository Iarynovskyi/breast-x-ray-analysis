"""Специфікація eval-препроцесингу моделі (PreprocSpec) — щоб КОЖНА модель отримувала свої трансформи.

Рани тренуються з різним `data.img_size` (run_047 — 384 px, решта — 256) і потенційно різним `clahe_clip_eval`.
Ансамбль із такими членами не може подати їм один тензор: кожен член отримує вхід, препроцесований його власною
специфікацією (EnsembleModel.forward приймає список тензорів). Джерело правди:
- для рану — його config.yaml (data.img_size, data.clahe_clip_eval, model.arch);
- для чемпіона / членів ансамблю — поле `preprocess` у champion.json (старі записи: `img_size`, дефолт 256).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_IMG_SIZE = 256
DEFAULT_CLAHE_EVAL = 2.0


@dataclass(frozen=True)
class PreprocSpec:
    img_size: int = DEFAULT_IMG_SIZE
    is_xrv: bool = False
    clahe_clip_eval: float = DEFAULT_CLAHE_EVAL

    def to_dict(self) -> dict:
        return asdict(self)


def spec_from_dict(d: dict | None, arch: str | None = None) -> PreprocSpec:
    """champion.json / members.json: `preprocess` {..} або старе поле `img_size`."""
    d = d or {}
    p = d.get("preprocess") or {}
    return PreprocSpec(
        img_size=int(p.get("img_size", d.get("img_size") or DEFAULT_IMG_SIZE)),
        is_xrv=bool(p.get("is_xrv", (arch or d.get("arch")) == "xrv_densenet121")),
        clahe_clip_eval=float(p.get("clahe_clip_eval", DEFAULT_CLAHE_EVAL)),
    )


def spec_from_run(run_dir: str | Path) -> PreprocSpec:
    """config.yaml рану (нові рани) або metrics.json (старі; img_size з config/parameters, інакше 256)."""
    run_dir = Path(run_dir)
    cfg_file = run_dir / "config.yaml"
    if cfg_file.exists():
        import yaml

        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        data, model = cfg.get("data") or {}, cfg.get("model") or {}
        return PreprocSpec(
            img_size=int(data.get("img_size", DEFAULT_IMG_SIZE)),
            is_xrv=model.get("arch") == "xrv_densenet121",
            clahe_clip_eval=float(data.get("clahe_clip_eval", DEFAULT_CLAHE_EVAL)),
        )
    m = run_dir / "metrics.json"
    metrics = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {}
    arch = metrics.get("model_name")
    size = (metrics.get("config") or {}).get("img_size") or (224 if arch == "xrv_densenet121" else DEFAULT_IMG_SIZE)
    if arch == "xrv_densenet121":  # XRV: img_size у config — розмір після CenterCrop; LongestMaxSize = +32
        size = 256
    return PreprocSpec(img_size=int(size), is_xrv=arch == "xrv_densenet121")


def eval_transform(spec: PreprocSpec):
    from mediscan.data.transforms import get_transforms

    return get_transforms(
        is_train=False, is_xrv=spec.is_xrv, img_size=spec.img_size, clahe_clip_eval=spec.clahe_clip_eval
    )


class MultiSpecTransform:
    """Один RGB-знімок -> тензор (одна специфікація) або список тензорів (по одному на модель-член, у їх порядку).

    Знімок препроцесується один раз на кожну РІЗНУ специфікацію.
    """

    def __init__(self, specs: list[PreprocSpec]):
        self.specs = list(specs)
        self.unique = list(dict.fromkeys(self.specs))
        self.transforms = {s: eval_transform(s) for s in self.unique}

    @property
    def single(self) -> bool:
        return len(self.unique) == 1

    def __call__(self, rgb: np.ndarray):
        done = {s: self.transforms[s](image=rgb)["image"] for s in self.unique}
        return done[self.specs[0]] if self.single else [done[s] for s in self.specs]


def to_device(x, device):
    return [t.to(device) for t in x] if isinstance(x, list | tuple) else x.to(device)


def add_batch_dim(x):
    return [t.unsqueeze(0) for t in x] if isinstance(x, list | tuple) else x.unsqueeze(0)


class MultiSpecDataset(Dataset):
    """Як MIMICDataset (jpg_path + 14 міток), але вхід — через MultiSpecTransform (тензор або список тензорів)."""

    def __init__(self, df, image_dir, specs: list[PreprocSpec]):
        from mediscan.constants import LABELS

        self.df = df.reset_index(drop=True)
        self.image_dir = str(image_dir)
        self.tf = MultiSpecTransform(specs)
        self.labels = self.df[list(LABELS)].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        root = row["_images_root"] if "_images_root" in row.index else self.image_dir
        path = str(Path(root) / row["jpg_path"])
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Не вдалося знайти фото: {path}")
        return self.tf(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), torch.from_numpy(self.labels[idx])


def model_specs(model, info: dict | None = None, run_dir: str | Path | None = None) -> list[PreprocSpec]:
    """Специфікації входу моделі: EnsembleModel — по одній на члена (з model.specs); одиночна — з info / run_dir."""
    specs = getattr(model, "specs", None)
    if specs:
        return list(specs)
    if info is not None:
        return [spec_from_dict(info)]
    if run_dir is not None:
        return [spec_from_run(run_dir)]
    return [PreprocSpec()]
