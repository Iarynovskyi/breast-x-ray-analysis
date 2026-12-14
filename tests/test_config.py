from pathlib import Path

import pytest

from mediscan.config import (
    Config,
    ConfigError,
    apply_overrides,
    config_from_dict,
    deep_merge,
    load_config,
    parse_override,
)
from mediscan.paths import get_paths


def test_base_yaml_loads_with_expected_defaults(project_root_dir):
    cfg = load_config(project_root_dir / "configs" / "base.yaml")
    assert cfg.runtime.seed == 42
    assert cfg.runtime.num_workers == 2
    assert cfg.runtime.device == "auto"
    assert cfg.paths.runs_root == "runs"
    assert cfg.paths.images_root == "data/raw/mimic-cxr-jpg/files"
    assert cfg.paths.splits_root == "data/processed/splits/strict_v2"
    assert cfg.paths.models_root == "models"


def test_deep_merge_does_not_mutate_inputs():
    a = {"runtime": {"seed": 1, "device": "cpu"}, "x": [1]}
    b = {"runtime": {"seed": 2}}
    out = deep_merge(a, b)
    assert out == {"runtime": {"seed": 2, "device": "cpu"}, "x": [1]}
    assert a["runtime"]["seed"] == 1


@pytest.mark.parametrize(
    ("item", "keys", "value"),
    [
        ("runtime.seed=7", ["runtime", "seed"], 7),
        ("train.lr=1e-4", ["train", "lr"], 1e-4),
        ("runtime.deterministic=true", ["runtime", "deterministic"], True),
        ("paths.runs_root=runs", ["paths", "runs_root"], "runs"),
        ("model.layers=[1, 2]", ["model", "layers"], [1, 2]),
        ("data.note=null", ["data", "note"], None),
    ],
)
def test_parse_override_types(item, keys, value):
    k, v = parse_override(item)
    assert k == keys
    assert v == value


def test_parse_override_rejects_garbage():
    with pytest.raises(ConfigError):
        parse_override("no_equals_sign")
    with pytest.raises(ConfigError):
        parse_override("=5")


def test_overrides_and_extra_sections(tmp_path: Path):
    p = tmp_path / "a.yaml"
    p.write_text("runtime:\n  seed: 1\ntrain:\n  epochs: 14\ncustom:\n  a: 1\n", encoding="utf-8")
    cfg = load_config(p, overrides=["runtime.seed=3", "train.epochs=1", "custom.new.key=x"])
    assert cfg.runtime.seed == 3
    assert cfg.train.epochs == 1
    assert cfg.extra["custom"] == {"a": 1, "new": {"key": "x"}}
    assert "custom:" in cfg.to_yaml()
    with pytest.raises(ConfigError, match="невідомі ключі"):
        load_config(p, overrides=["train.new_key=1"])


def test_unknown_key_in_typed_section_is_error():
    with pytest.raises(ConfigError, match="невідомі ключі"):
        config_from_dict({"runtime": {"sed": 1}})


def test_type_validation():
    with pytest.raises(ConfigError):
        config_from_dict({"runtime": {"seed": "abc"}})
    with pytest.raises(ConfigError):
        config_from_dict({"runtime": {"deterministic": "yes"}})


def test_override_into_scalar_is_error():
    with pytest.raises(ConfigError):
        apply_overrides({"runtime": {"seed": 1}}, ["runtime.seed.x=2"])


def test_roundtrip_to_dict():
    cfg = Config()
    again = config_from_dict(cfg.to_dict())
    assert again == cfg


def test_paths_resolve_relative_to_root(tmp_path: Path):
    paths = get_paths(root=tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.runs_root == (tmp_path / "runs").resolve()
    assert paths.split("strict_val.csv") == (tmp_path / "data/processed/splits/strict_v2/strict_val.csv").resolve()
    assert paths.raw("x.csv.gz") == (tmp_path / "data/raw/mimic-cxr-jpg/x.csv.gz").resolve()
    assert (
        paths.image_path("p10/p1/s2/x.jpg") == (tmp_path / "data/raw/mimic-cxr-jpg/files").resolve() / "p10/p1/s2/x.jpg"
    )


def test_paths_env_override(tmp_path: Path, monkeypatch):
    other = tmp_path / "elsewhere"
    monkeypatch.setenv("MEDISCAN_IMAGES_ROOT", str(other))
    paths = get_paths(root=tmp_path)
    assert paths.images_root == other.resolve()


def test_default_root_is_be_dir(project_root_dir, monkeypatch):
    monkeypatch.delenv("MEDISCAN_ROOT", raising=False)
    assert get_paths().root == project_root_dir.resolve()


def test_yaml_file_scientific_notation(tmp_path: Path):
    p = tmp_path / "t.yaml"
    p.write_text("train:\n  lr: 1e-4\n  weight_decay: 5.0e-2\ncustom:\n  tag: 1e4x\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.train.lr == 1e-4
    assert cfg.train.weight_decay == 0.05
    assert cfg.extra["custom"] == {"tag": "1e4x"}


def test_float_fields_accept_ints_but_not_strings():
    cfg = config_from_dict({"train": {"lr": 1}})
    assert isinstance(cfg.train.lr, float)
    with pytest.raises(ConfigError):
        config_from_dict({"train": {"lr": "fast"}})


def test_train_ema_and_temperature_validation():
    assert config_from_dict({"train": {"ema": True, "temperature": "global"}}).train.ema is True
    with pytest.raises(ConfigError):
        config_from_dict({"train": {"temperature": "isotonic"}})
    with pytest.raises(ConfigError):
        config_from_dict({"train": {"ema_decay": 1.5}})
