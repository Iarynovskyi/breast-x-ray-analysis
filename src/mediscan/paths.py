from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from mediscan.config import PathsConfig

_ENV_PREFIX = "MEDISCAN_"


def project_root() -> Path:
    env = os.environ.get(f"{_ENV_PREFIX}ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_root: Path
    images_root: Path
    raw_root: Path
    splits_root: Path
    nlp_root: Path
    interim_root: Path
    runs_root: Path
    models_root: Path
    logs_root: Path
    chexpert_root: Path | None = None
    chexpert_images_root: Path | None = None
    chexpert_splits_root: Path | None = None
    nih_root: Path | None = None
    nih_images_root: Path | None = None
    nih_splits_root: Path | None = None

    def image_path(self, jpg_path: str) -> Path:
        return self.images_root / jpg_path

    def data(self, *parts: str) -> Path:
        return self.data_root.joinpath(*parts)

    def split(self, name: str) -> Path:
        return self.splits_root / name

    def raw(self, name: str) -> Path:
        return self.raw_root / name

    def nlp(self, name: str) -> Path:
        return self.nlp_root / name


def _resolve(root: Path, value: str, env_name: str) -> Path:
    raw = os.environ.get(f"{_ENV_PREFIX}{env_name}", value)
    p = Path(raw).expanduser()
    return (p if p.is_absolute() else root / p).resolve()


def get_paths(cfg: PathsConfig | None = None, root: Path | None = None) -> ProjectPaths:
    cfg = cfg or PathsConfig()
    root = (root or project_root()).resolve()
    return ProjectPaths(
        root=root,
        data_root=_resolve(root, cfg.data_root, "DATA_ROOT"),
        images_root=_resolve(root, cfg.images_root, "IMAGES_ROOT"),
        raw_root=_resolve(root, cfg.raw_root, "RAW_ROOT"),
        splits_root=_resolve(root, cfg.splits_root, "SPLITS_ROOT"),
        nlp_root=_resolve(root, cfg.nlp_root, "NLP_ROOT"),
        interim_root=_resolve(root, cfg.interim_root, "INTERIM_ROOT"),
        runs_root=_resolve(root, cfg.runs_root, "RUNS_ROOT"),
        models_root=_resolve(root, cfg.models_root, "MODELS_ROOT"),
        logs_root=_resolve(root, cfg.logs_root, "LOGS_ROOT"),
        chexpert_root=_resolve(root, cfg.chexpert_root, "CHEXPERT_ROOT"),
        chexpert_images_root=_resolve(root, cfg.chexpert_images_root, "CHEXPERT_IMAGES_ROOT"),
        chexpert_splits_root=_resolve(root, cfg.chexpert_splits_root, "CHEXPERT_SPLITS_ROOT"),
        nih_root=_resolve(root, cfg.nih_root, "NIH_ROOT"),
        nih_images_root=_resolve(root, cfg.nih_images_root, "NIH_IMAGES_ROOT"),
        nih_splits_root=_resolve(root, cfg.nih_splits_root, "NIH_SPLITS_ROOT"),
    )
