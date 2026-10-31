"""Що оцінюємо: одиночний ран (run_NNN) або ансамбль (ens_NNN) — як набір членів зі своїми вагами й препроцесингом.

Спільне для `mediscan eval-domains` і `mediscan robustness`:
- resolve_target(run) -> Target (члени, калібрування, чи бачила модель CheXpert);
- member_logits(...) — сирі логіти одного члена на довільному DataFrame (з кешем у теці члена);
- ансамбль = середнє СИРИХ логітів членів (як mediscan ensemble / EnsembleModel), тож логіти кожного члена
  рахуються один раз і перевикористовуються всіма ансамблями, куди член входить.

Кеш (npz у теці рану-члена) валідний, лише якщо збігаються md5 ваг, препроцесинг і md5 вхідного CSV
(+ параметри спотворення для robustness); інакше перераховується. Дані в кешах — похідні MIMIC / CheXpert:
не комітити й не публікувати (DUA, угода Stanford).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from mediscan.constants import LABELS
from mediscan.data.preprocess import PreprocSpec, eval_transform, spec_from_run
from mediscan.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class Member:
    run: str
    run_dir: Path
    arch: str
    weights: Path
    spec: PreprocSpec

    @property
    def weights_md5(self) -> str:
        from mediscan.utils.hashing import file_md5

        return file_md5(self.weights)


@dataclass
class Target:
    name: str
    run_dir: Path
    kind: str  # single | ensemble
    members: list[Member]
    calibration: dict | None = None
    chexpert_exposure: list[str] = field(default_factory=list)

    @property
    def saw_chexpert(self) -> bool:
        return bool(self.chexpert_exposure)


def _run_config(run_dir: Path) -> dict:
    f = Path(run_dir) / "config.yaml"
    if not f.exists():
        return {}
    import yaml

    return yaml.safe_load(f.read_text(encoding="utf-8")) or {}


def chexpert_exposure(run_dir: Path, _depth: int = 0) -> list[str]:
    """Чому модель «бачила» CheXpert: train-джерела рану або (рекурсивно) рану, з якого ініціалізовано ваги."""
    from mediscan.paths import get_paths

    cfg = _run_config(run_dir)
    data, model = cfg.get("data") or {}, cfg.get("model") or {}
    out = []
    if "chexpert" in (data.get("sources") or []):
        out.append(f"{Path(run_dir).name}: train на CheXpert")
    init = model.get("init_from")
    if init and _depth < 5:
        p = Path(init)
        if not p.is_absolute():
            p = get_paths().root / p
        parent = p.parent
        if parent.is_dir():
            sub = chexpert_exposure(parent, _depth + 1)
            if sub:
                out.append(f"{Path(run_dir).name}: ініціалізація з {parent.name}")
                out.extend(sub)
    return out


def _member_from_run_dir(run_dir: Path) -> Member:
    from mediscan.evaluation.predict import run_arch

    w = run_dir / "best.pth"
    if not w.exists():
        raise FileNotFoundError(f"{w} немає")
    return Member(run_dir.name, run_dir, run_arch(run_dir), w, spec_from_run(run_dir))


def resolve_target(run: str) -> Target:
    from mediscan.evaluation.calibration import load_run_calibration
    from mediscan.evaluation.ensemble import is_ensemble_dir, load_members
    from mediscan.models.registry import find_run_dir

    run_dir = Path(find_run_dir(run))
    if is_ensemble_dir(run_dir):
        info = load_members(run_dir)
        members = [_member_from_run_dir(Path(find_run_dir(m["run"]))) for m in info["members"]]
        kind = "ensemble"
    else:
        members = [_member_from_run_dir(run_dir)]
        kind = "single"
    exposure: list[str] = []
    for m in members:
        exposure += [e for e in chexpert_exposure(m.run_dir) if e not in exposure]
    return Target(run_dir.name, run_dir, kind, members, load_run_calibration(run_dir), exposure)


# ---------------------------------------------------------------- інференс
class FrameDataset(Dataset):
    """jpg_path (+ _images_root) -> (тензор за spec, мітки[14]); `pre(rgb, idx)` — спотворення ДО препроцесингу."""

    def __init__(self, df: pd.DataFrame, image_root: str | Path, spec: PreprocSpec, pre: Callable | None = None):
        self.df = df.reset_index(drop=True)
        self.root = str(image_root)
        self.tf = eval_transform(spec)
        self.pre = pre
        self.labels = self.df[list(LABELS)].to_numpy(dtype=np.float32)
        self.roots = self.df["_images_root"].astype(str).tolist() if "_images_root" in self.df else None
        self.paths = self.df["jpg_path"].astype(str).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        root = self.roots[idx] if self.roots else self.root
        path = str(Path(root) / self.paths[idx])
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Не вдалося прочитати {path}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.pre is not None:
            rgb = self.pre(rgb, idx)
        return self.tf(image=rgb)["image"], torch.from_numpy(self.labels[idx])


_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}


def load_member_model(m: Member, device) -> torch.nn.Module:
    from mediscan.models.registry import build_model

    key = (str(m.weights), str(device))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()  # тримаємо в пам'яті одну модель (8 ГБ VRAM)
        _MODEL_CACHE[key] = build_model(m.arch, str(m.weights), device)
    return _MODEL_CACHE[key]


@torch.no_grad()
def infer_logits(model, ds: Dataset, device, batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )
    model.eval()
    out = []
    for x, _ in loader:  # fp32, як predict_run: логіти порівнювані з predictions_val.npz
        out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, len(LABELS)), np.float32)


def cache_valid(path: Path, meta: dict) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            old = json.loads(str(z["meta"]))
    except Exception:
        return False
    return all(old.get(k) == v for k, v in meta.items())


def save_logits(path: Path, logits: np.ndarray, df: pd.DataFrame, meta: dict) -> None:
    ids = {}
    for col in ("dicom_id", "subject_id", "study_id"):
        if col in df.columns:
            ids[col] = np.asarray(df[col].astype(str).tolist(), dtype=np.str_)
    np.savez_compressed(
        path,
        logits=logits.astype(np.float32),
        labels=df[list(LABELS)].to_numpy(dtype=np.float32),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
        **ids,
    )


def load_logits(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return z["logits"].astype(np.float64)


def ensemble_logits(per_member: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(per_member, axis=0), axis=0)
