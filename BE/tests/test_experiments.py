"""Композиція експериментів і відтворення рецепту run_037 (критерій приймання фази 3)."""

import json
from pathlib import Path

import pytest

from mediscan.config import ConfigError, load_experiment, split_experiment_override
from mediscan.training.cv_trainer import resolved_hparams

# Те, що старий scripts_training/train_asl.py реально передавав в оптимізатор для
# `run_pipeline.py --model convnextv2_tiny --epochs 20 --batch-size 32 --lr 1e-4 --seed 42`
RUN037_LEGACY = {
    "model_name": "convnextv2_tiny",
    "num_epochs": 20,
    "batch_size": 32,
    "accum_steps": 4,
    "effective_batch": 128,
    "lr_head": 1e-4,
    "lr_head_warmup": 5e-4,
    "lr_backbone": 1.5e-5,
    "bb_lr_mult": 0.15,
    "weight_decay_head": 1e-4,
    "weight_decay_backbone": 1e-3,
    "scheduler": "CosineAnnealingLR(T_max=18, eta_min=1e-05)",
    "warmup_epochs_linear_probe": 2,
    "dropout": 0.2,
    "drop_path_rate": 0.25,
    "seed": 42,
    "loss": "ASL",
    "asl_params": {"gamma_neg": 3.0, "gamma_pos": 0.0, "clip": 0.05},
    "uncertain_labels": "U-Ignore (mask -1)",
    "early_stop_patience": 4,
    "img_size": 256,
    "is_xrv": False,
    "limit": None,
}


def test_run037_experiment_reproduces_legacy_recipe():
    cfg = load_experiment("convnextv2_tiny_run037")
    got = resolved_hparams(cfg)
    for key, expected in RUN037_LEGACY.items():
        assert got[key] == pytest.approx(expected) if isinstance(expected, float) else got[key] == expected, key
    assert cfg.data.clahe_clip_train == 2.5 and cfg.data.clahe_clip_eval == 2.0
    assert cfg.data.uncertain_policy == "ignore"


def test_run037_matches_its_metrics_json(be_root: Path):
    mpath = be_root / "runs" / "legacy" / "run_037" / "metrics.json"
    if not mpath.exists():
        pytest.skip("немає локального run_037/metrics.json")
    params = json.loads(mpath.read_text(encoding="utf-8"))["parameters"]
    cfg = load_experiment("convnextv2_tiny_run037")
    assert cfg.model.arch == params["model"]
    assert cfg.train.epochs == params["epochs"]
    assert cfg.train.batch_size == params["batch_size"]
    assert cfg.train.lr == pytest.approx(params["lr"])
    assert cfg.runtime.seed == params["seed"]


def test_smoke_experiment():
    cfg = load_experiment("smoke")
    assert cfg.data.limit == 64
    assert cfg.train.epochs == 3 > cfg.train.warmup_epochs  # проходить і розморожування
    assert cfg.experiment.name == "smoke" and cfg.experiment.tag == "smoke"


def test_baseline_experiment_uses_convnext_small():
    cfg = load_experiment("convnext_small_baseline")
    h = resolved_hparams(cfg)
    assert h["model_name"] == "convnext_small" and h["lr_backbone"] == pytest.approx(1.5e-5)


def test_cli_overrides_win_over_experiment():
    exp, rest = split_experiment_override(["experiment=smoke", "train.epochs=1", "runtime.device=cpu"])
    assert exp == "smoke"
    cfg = load_experiment(exp, rest)
    assert cfg.train.epochs == 1 and cfg.runtime.device == "cpu"


def test_unknown_experiment_lists_available():
    with pytest.raises(ConfigError, match="доступні"):
        load_experiment("does_not_exist")


def test_defaults_cycle_detected(tmp_path: Path):
    (tmp_path / "experiment").mkdir()
    (tmp_path / "base.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "a.yaml").write_text("defaults: [b]\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("defaults: [a]\n", encoding="utf-8")
    (tmp_path / "experiment" / "x.yaml").write_text("defaults: [a]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="циклічні"):
        load_experiment("x", configs_dir=tmp_path)


@pytest.mark.parametrize(
    "arch", ["convnext_tiny", "convnextv2_tiny", "convnext_small", "densenet121", "xrv_densenet121"]
)
def test_every_model_config_loads(arch, be_root: Path):
    cfg = load_experiment(be_root / "configs" / "experiment" / "smoke.yaml", [f"model.arch={arch}"])
    assert cfg.model.arch == arch


def test_ema_experiment():
    cfg = load_experiment("convnext_small_ema")
    h = resolved_hparams(cfg)
    assert cfg.model.arch == "convnext_small" and cfg.model.drop_path_rate == 0.3
    assert cfg.train.epochs == 10 and cfg.train.ema and cfg.train.ema_decay == 0.999
    assert cfg.train.temperature == "per_class"
    assert h["scheduler"] == "CosineAnnealingLR(T_max=8, eta_min=1e-05)" and h["drop_path_rate"] == 0.3
    # baseline не змінився, окрім калібрування після тренування
    base = load_experiment("convnext_small_baseline")
    assert base.train.ema is False and base.train.epochs == 14
