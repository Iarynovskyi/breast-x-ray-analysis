"""Конфіги: YAML-файли + злиття + CLI-overrides `key.sub=value` -> типізовані dataclasses.

Приклад:
    cfg = load_config("configs/base.yaml", overrides=["runtime.seed=7", "paths.runs_root=runs"])
    cfg.runtime.seed  # 7

Типізовані секції: paths, runtime, logging, data, model, train, experiment (невідомий ключ = помилка).
Інші верхньорівневі секції зберігаються в `cfg.extra` без перевірки.

Експерименти: `load_experiment("smoke", ["train.epochs=2"])` = base.yaml + configs/experiment/smoke.yaml
(зі своїм списком `defaults: [data/strict_v2, model/..., train/...]`) + overrides.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Невідомий ключ, поганий override або некоректне значення в конфігу."""


UNCERTAIN_POLICIES = ("ignore", "ones", "zeros", "per_class", "soft")
UNCERTAIN_CLASS_RULES = ("ones", "zeros", "ignore", "soft")


class _Loader(yaml.SafeLoader):
    """SafeLoader, що читає `1e-4` як float (PyYAML за YAML 1.1 лишає це рядком)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.VERBOSE,
    ),
    list("-+0123456789."),
)


def _yaml_load(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)


@dataclass
class PathsConfig:
    """Шляхи відносно кореня проєкту (BE/). Дефолти відповідають поточному розміщенню на диску."""

    data_root: str = "data"
    images_root: str = "data/raw/mimic-cxr-jpg/files"  # jpg_path у CSV відносний: p10/p100.../s.../x.jpg
    raw_root: str = "data/raw/mimic-cxr-jpg"  # metadata/chexpert/test-set-labeled
    splits_root: str = "data/processed/splits/strict_v2"  # strict_{train,val,test}.csv + manifest.json
    nlp_root: str = "data/processed/nlp"
    interim_root: str = "data/interim"
    runs_root: str = "runs"
    models_root: str = "models"
    logs_root: str = "logs"
    # CheXpert-v1.0-small: сирі дані (train.csv, valid.csv, train/, valid/ — прямо тут або в CheXpert-v1.0-small/)
    chexpert_root: str = "data/raw/chexpert"
    chexpert_images_root: str = "data/interim/chexpert_256"  # mediscan data prep-chexpert: 256 px, JPEG q95
    chexpert_splits_root: str = "data/processed/splits/chexpert_v1"  # chexpert_{train,val}.csv, ..._radiologist.csv
    # NIH ChestX-ray14 (Kaggle nih-chest-xrays/data): Data_Entry_2017.csv, test_list.txt, images_*/images/
    # — або сам архів .zip
    nih_root: str = "data/raw/nih-cxr14"
    nih_images_root: str = "data/interim/nih_256"  # mediscan data prep-nih: 256 px, JPEG q95
    nih_splits_root: str = "data/processed/splits/nih_cxr14"  # nih_test.csv + manifest.json


@dataclass
class RuntimeConfig:
    seed: int = 42
    device: str = "auto"  # auto | cuda | mps | cpu
    num_workers: int = 2  # Windows: більше вичерпує commit charge
    deterministic: bool = False
    cudnn_benchmark: bool = False  # як у старому train_asl (P1-9: можна вмикати для швидкості)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    console: bool = True


@dataclass
class DataConfig:
    """Спліт і препроцесинг. CSV лежать у paths.data_root."""

    split: str = "strict_v2"
    # Джерела (data/sources.py): train — одне або кілька з mimic | chexpert; val/test — ЗАВЖДИ одне val_source
    # (дефолт mimic, щоб рани були порівнюваними; chexpert — лише для претрейну).
    sources: list = field(default_factory=lambda: ["mimic"])
    val_source: str = "mimic"
    source_weights: dict = field(default_factory=dict)  # {mimic: 0.5, chexpert: 0.5} -> WeightedRandomSampler
    samples_per_epoch: int | None = None  # з source_weights: скільки знімків на епоху (None = розмір train)
    train_csv: str = "strict_train.csv"
    val_csv: str = "strict_val.csv"
    test_csv: str = "strict_test.csv"
    # Невизначені (-1) у TRAIN (P1-2): ignore (маска) | ones | zeros | per_class (uncertain_map) | soft.
    # Оцінка (val/test) — завжди U-Ignore.
    uncertain_policy: str = "ignore"
    # per_class: клас -> ones | zeros | ignore | soft; не вказані — ignore. Дефолт — CheXpert (Irvin et al., 2019)
    uncertain_map: dict = field(
        default_factory=lambda: {
            "Atelectasis": "ones",
            "Edema": "ones",
            "Cardiomegaly": "zeros",
            "Consolidation": "zeros",
            "Pleural Effusion": "zeros",
        }
    )
    uncertain_soft_range: list = field(default_factory=lambda: [0.55, 0.85])  # soft: -1 -> U(a, b) щокроку
    # «Порожній батько при позитивній дитині» (data/hierarchy.py), лише train: zero (як було) | ignore | propagate
    parent_blank_policy: str = "zero"
    img_size: int = 256
    # train: випадковий clip_limit з (1, clahe_clip_train); eval: фіксований (clahe_clip_eval, clahe_clip_eval)
    clahe_clip_train: float = 2.5
    clahe_clip_eval: float = 2.0
    # Train-аугментації (28.10): default — як усі рани до 28.10; photo — + синтетичні фото-артефакти
    # (data/photo_aug.py), блок з імовірністю aug_photo_p. Eval / API не змінюються.
    aug_profile: str = "default"
    aug_photo_p: float = 0.5
    limit: int | None = None  # лише перші N рядків кожного спліту (smoke)


@dataclass
class ModelConfig:
    arch: str = "convnextv2_tiny"
    pretrained: bool = True
    dropout: float = 0.2
    drop_path_rate: float | None = None  # None = як раніше: 0.25 для convnext, без drop path для інших
    backbone_lr_mult: float = 0.35  # LR бекбона = train.lr * mult після розморожування
    backbone_wd_mult: float = 1.0  # weight decay бекбона = train.weight_decay * mult
    # Ініціалізація з претрейн-рану (напр. CheXpert): шлях до best.pth (strict, та сама архітектура й 14 класів)
    init_from: str | None = None


@dataclass
class TrainConfig:
    """Рецепт старого scripts_training/train_asl.py; значення за замовчуванням не змінені."""

    epochs: int = 14
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    accum_steps: int = 4
    warmup_epochs: int = 2  # linear probing: бекбон заморожений
    head_warmup_lr_mult: float = 5.0  # LR голови під час linear probing
    eta_min: float = 1e-5
    patience: int = 4  # early stop по val macro AUROC
    loss: str = "asl"
    asl_gamma_neg: float = 3.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    test_batch_size: int = 16
    # EMA ваг (P1-1): оцінка, вибір best epoch і early stop — по EMA-моделі; best.pth = EMA-ваги
    ema: bool = False
    ema_decay: float = 0.999
    ema_warmup: bool = False  # timm ModelEmaV3 use_warmup: decay наростає на початку
    # Калібрування після тренування (на val): none | global | per_class (temperature) | platt
    temperature: str = "none"


@dataclass
class ExperimentConfig:
    name: str = "default"
    tag: str = ""
    description: str = ""


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        extra = d.pop("extra")
        d.update(copy.deepcopy(extra))
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)


_TYPED_SECTIONS: dict[str, type] = {
    "paths": PathsConfig,
    "runtime": RuntimeConfig,
    "logging": LoggingConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "experiment": ExperimentConfig,
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Рекурсивне злиття: словники зливаються, решта значень перезаписується. Входи не змінює."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_override(item: str) -> tuple[list[str], Any]:
    """`train.lr=1e-4` -> (["train", "lr"], 0.0001). Значення парситься як YAML (числа, bool, списки, null)."""
    if "=" not in item:
        raise ConfigError(f"override має бути у форматі key.sub=value, отримано: {item!r}")
    key, raw = item.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ConfigError(f"порожній ключ в override: {item!r}")
    try:
        value = _yaml_load(raw) if raw.strip() != "" else ""
    except yaml.YAMLError as e:
        raise ConfigError(f"не вдалося розпарсити значення в {item!r}: {e}") from e
    return parts, value


def apply_overrides(data: dict[str, Any], overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for item in overrides:
        parts, value = parse_override(item)
        node = out
        for p in parts[:-1]:
            if not isinstance(node.setdefault(p, {}), dict):
                raise ConfigError(f"{'.'.join(parts)}: {p!r} не є секцією")
            node = node[p]
        node[parts[-1]] = value
    return out


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = _yaml_load(f.read()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: верхній рівень YAML має бути словником")
    return data


def _build_section(cls: type, values: Any, section: str) -> Any:
    if values is None:
        return cls()
    if not isinstance(values, dict):
        raise ConfigError(f"секція {section!r} має бути словником")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ConfigError(f"невідомі ключі в {section!r}: {sorted(unknown)}; дозволені: {sorted(known)}")
    kwargs = {}
    defaults = cls()
    for name, value in values.items():
        expected = type(getattr(defaults, name))
        if expected is bool and not isinstance(value, bool):
            raise ConfigError(f"{section}.{name}: очікується bool, отримано {value!r}")
        if expected is int and (isinstance(value, bool) or not isinstance(value, int)):
            raise ConfigError(f"{section}.{name}: очікується int, отримано {value!r}")
        if expected is float:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ConfigError(f"{section}.{name}: очікується число, отримано {value!r}")
            value = float(value)
        if expected is str and value is not None:
            value = str(value)
        kwargs[name] = value
    return cls(**kwargs)


def _validate(cfg: Config) -> Config:
    from mediscan.constants import LABELS

    d = cfg.data
    if d.uncertain_policy not in UNCERTAIN_POLICIES:
        raise ConfigError(f"data.uncertain_policy: {d.uncertain_policy!r}; дозволено {' | '.join(UNCERTAIN_POLICIES)}")
    bad = {k: v for k, v in (d.uncertain_map or {}).items() if k not in LABELS or v not in UNCERTAIN_CLASS_RULES}
    if bad:
        raise ConfigError(f"data.uncertain_map: невідомі класи або правила {bad}; правила {UNCERTAIN_CLASS_RULES}")
    rng = d.uncertain_soft_range
    if not (isinstance(rng, list | tuple) and len(rng) == 2 and 0.0 <= float(rng[0]) <= float(rng[1]) <= 1.0):
        raise ConfigError(f"data.uncertain_soft_range має бути [a, b], 0 <= a <= b <= 1; отримано {rng!r}")
    known = ("mimic", "chexpert")
    if not d.sources or any(s not in known for s in d.sources) or len(set(d.sources)) != len(d.sources):
        raise ConfigError(f"data.sources: {d.sources!r}; непорожній список без повторів з {known}")
    if d.val_source not in known:
        raise ConfigError(f"data.val_source: {d.val_source!r}; дозволено {known}")
    if d.source_weights and (
        set(d.source_weights) != set(d.sources) or any(float(v) <= 0 for v in d.source_weights.values())
    ):
        raise ConfigError(f"data.source_weights {d.source_weights!r}: додатна вага для кожного з {d.sources}")
    if d.samples_per_epoch is not None and (not isinstance(d.samples_per_epoch, int) or d.samples_per_epoch <= 0):
        raise ConfigError(f"data.samples_per_epoch має бути додатним цілим, отримано {d.samples_per_epoch!r}")
    if d.aug_profile not in ("default", "photo"):
        raise ConfigError(f"data.aug_profile: {d.aug_profile!r}; дозволено default | photo")
    if not 0.0 <= float(d.aug_photo_p) <= 1.0:
        raise ConfigError(f"data.aug_photo_p: {d.aug_photo_p!r}; має бути в [0, 1]")
    if d.parent_blank_policy not in ("zero", "ignore", "propagate"):
        raise ConfigError(f"data.parent_blank_policy: {d.parent_blank_policy!r}; дозволено zero | ignore | propagate")
    if cfg.model.init_from is not None and not str(cfg.model.init_from).strip():
        raise ConfigError("model.init_from: порожній шлях")
    if cfg.train.temperature not in ("none", "global", "per_class", "platt"):
        raise ConfigError(f"train.temperature: {cfg.train.temperature!r}; дозволено none | global | per_class | platt")
    if not 0.0 < cfg.train.ema_decay < 1.0:
        raise ConfigError(f"train.ema_decay має бути в (0, 1), отримано {cfg.train.ema_decay}")
    return cfg


def config_from_dict(data: dict[str, Any]) -> Config:
    typed = {name: _build_section(cls, data.get(name), name) for name, cls in _TYPED_SECTIONS.items()}
    extra = {k: copy.deepcopy(v) for k, v in data.items() if k not in _TYPED_SECTIONS}
    return _validate(Config(**typed, extra=extra))


def load_config(*files: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> Config:
    """Зливає YAML-файли зліва направо, потім застосовує overrides."""
    merged: dict[str, Any] = {}
    for path in files:
        merged = deep_merge(merged, read_yaml(path))
    merged = apply_overrides(merged, overrides)
    return config_from_dict(merged)


def _resolve_defaults(path: Path, configs_dir: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Читає YAML і рекурсивно підставляє `defaults: [group/name, ...]` (шляхи відносно configs/)."""
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"циклічні defaults: {' -> '.join(str(p) for p in (*seen, path))}")
    data = read_yaml(path)
    defaults = data.pop("defaults", []) or []
    if not isinstance(defaults, list):
        raise ConfigError(f"{path}: `defaults` має бути списком")
    merged: dict[str, Any] = {}
    for ref in defaults:
        ref_path = configs_dir / f"{ref}.yaml"
        if not ref_path.exists():
            raise ConfigError(f"{path}: не знайдено defaults-файл {ref_path}")
        merged = deep_merge(merged, _resolve_defaults(ref_path, configs_dir, (*seen, path)))
    return deep_merge(merged, data)


def split_experiment_override(overrides: list[str] | tuple[str, ...]) -> tuple[str | None, list[str]]:
    """Виділяє `experiment=NAME` зі списку CLI-аргументів; решта — звичайні overrides."""
    name, rest = None, []
    for item in overrides:
        if item.startswith("experiment="):
            name = item.split("=", 1)[1].strip()
        else:
            rest.append(item)
    return name, rest


def load_experiment(
    experiment: str | Path | None,
    overrides: list[str] | tuple[str, ...] = (),
    configs_dir: str | Path | None = None,
) -> Config:
    """
    base.yaml + configs/experiment/<name>.yaml (з його `defaults`) + CLI-overrides.
    `experiment` — ім'я з configs/experiment/ або шлях до YAML. None -> лише base.yaml.
    """
    if configs_dir is None:
        from mediscan.paths import project_root

        configs_dir = project_root() / "configs"
    configs_dir = Path(configs_dir)
    merged = read_yaml(configs_dir / "base.yaml")
    if experiment:
        p = Path(experiment)
        exp_path = p if p.suffix in (".yaml", ".yml") else configs_dir / "experiment" / f"{experiment}.yaml"
        if not exp_path.exists():
            available = sorted(x.stem for x in (configs_dir / "experiment").glob("*.yaml"))
            raise ConfigError(f"немає експерименту {experiment!r}; доступні: {available}")
        body = _resolve_defaults(exp_path, configs_dir)
        body.setdefault("experiment", {}).setdefault("name", exp_path.stem)
        merged = deep_merge(merged, body)
    merged = apply_overrides(merged, overrides)
    return config_from_dict(merged)
