"""Завдання 26.10b, 1–2: «порожній батько при позитивній дитині», consistent-метрика, політики невизначених."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from mediscan.constants import LABELS


def _frame(rows):
    """rows: список dict {клас: значення}; решта класів 0. subject_id = i, study_id = 100 + i."""
    df = pd.DataFrame([{k: r.get(k, 0.0) for k in LABELS} for r in rows])
    df.insert(0, "subject_id", range(len(rows)))
    df.insert(1, "study_id", [100 + i for i in range(len(rows))])
    return df


def _raw(rows):
    """Сирі батьківські мітки (NaN = не згадано)."""
    return pd.DataFrame(
        {
            "subject_id": range(len(rows)),
            "study_id": [100 + i for i in range(len(rows))],
            "Lung Opacity": [r.get("Lung Opacity", np.nan) for r in rows],
            "Enlarged Cardiomediastinum": [r.get("Enlarged Cardiomediastinum", np.nan) for r in rows],
        }
    )


# рядки: 0 — дитина+, батько NaN (мішень); 1 — дитина+, батько явний 0.0; 2 — дитина+, батько -1;
# 3 — дитина+, батько 1; 4 — без дітей, батько NaN; 5 — Cardiomegaly+, EnlCM NaN
SPLIT = [
    {"Atelectasis": 1.0},
    {"Edema": 1.0},
    {"Pneumonia": 1.0, "Lung Opacity": -1.0},
    {"Consolidation": 1.0, "Lung Opacity": 1.0},
    {},
    {"Cardiomegaly": 1.0},
]
RAW = [{}, {"Lung Opacity": 0.0}, {"Lung Opacity": -1.0}, {"Lung Opacity": 1.0}, {}, {}]


def test_blank_parent_mask_and_policies():
    from mediscan.data.hierarchy import analyze_parent_blanks, apply_parent_policy, blank_parent_mask

    df, raw = _frame(SPLIT), _raw(RAW)
    lo, ecm = LABELS.index("Lung Opacity"), LABELS.index("Enlarged Cardiomediastinum")
    m = blank_parent_mask(df[list(LABELS)].to_numpy(), df["subject_id"], df["study_id"], raw)
    assert m[:, lo].tolist() == [True, False, False, False, False, False]
    assert m[:, ecm].tolist() == [False] * 5 + [True]
    assert m.sum() == 2

    ign, st = apply_parent_policy(df, "ignore", raw)
    assert ign.loc[0, "Lung Opacity"] == -1 and ign.loc[5, "Enlarged Cardiomediastinum"] == -1
    assert ign.loc[1, "Lung Opacity"] == 0 and ign.loc[2, "Lung Opacity"] == -1 and ign.loc[4, "Lung Opacity"] == 0
    assert st == {"Lung Opacity": 1, "Enlarged Cardiomediastinum": 1}
    prop, _ = apply_parent_policy(df, "propagate", raw)
    assert prop.loc[0, "Lung Opacity"] == 1 and prop.loc[1, "Lung Opacity"] == 0  # явний 0.0 не чіпаємо
    assert prop.loc[5, "Enlarged Cardiomediastinum"] == 1
    same, st0 = apply_parent_policy(df, "zero", raw)
    assert same is df and st0 == {}
    with pytest.raises(ValueError):
        apply_parent_policy(df, "magic", raw)

    a = analyze_parent_blanks(df, raw)["Lung Opacity"]
    assert a["n_child_pos"] == 4 and a["parent_zero"] == 2
    assert a["zero_from_raw_nan"] == 1 and a["zero_from_raw_explicit_0"] == 1 and a["parent_uncertain"] == 1


def test_consistent_metric_masks_only_blank_parents():
    from mediscan.data.hierarchy import consistent_labels
    from mediscan.evaluation.rescore import consistent_summary

    df, raw = _frame(SPLIT * 20), _raw(RAW * 20)
    df["subject_id"], raw["subject_id"] = range(len(df)), range(len(df))
    df["study_id"], raw["study_id"] = range(100, 100 + len(df)), range(100, 100 + len(df))
    y = df[list(LABELS)].to_numpy(dtype=np.float32)
    yc = consistent_labels(y, df["subject_id"], df["study_id"], raw)
    changed = yc != y
    assert changed.sum() == 40 and (yc[changed] == -1).all()
    p = np.random.default_rng(0).random(y.shape)
    s = consistent_summary(y, p, yc)
    assert s["n_masked"] == {"Enlarged Cardiomediastinum": 20, "Lung Opacity": 20}
    assert 0 <= s["macro_14_consistent"] <= 1


def test_uncertain_policies():
    from mediscan.data.labels import SOFT_TARGET, apply_uncertain_policy

    df = _frame([{"Atelectasis": -1.0, "Cardiomegaly": -1.0, "Fracture": -1.0}, {"Atelectasis": 1.0}])
    same, st = apply_uncertain_policy(df, "ignore")
    assert same is df and st == {}
    ones, _ = apply_uncertain_policy(df, "ones")
    assert (ones[list(LABELS)] != -1).all().all() and ones.loc[0, "Fracture"] == 1
    zeros, _ = apply_uncertain_policy(df, "zeros")
    assert zeros.loc[0, "Atelectasis"] == 0 and zeros.loc[1, "Atelectasis"] == 1
    from mediscan.config import DataConfig

    pc, st = apply_uncertain_policy(df, "per_class", DataConfig().uncertain_map)
    assert pc.loc[0, "Atelectasis"] == 1 and pc.loc[0, "Cardiomegaly"] == 0 and pc.loc[0, "Fracture"] == -1
    assert st["Atelectasis"] == ["ones", 1] and st["Fracture"] == ["ignore", 1]
    soft, _ = apply_uncertain_policy(df, "soft")
    assert soft.loc[0, "Fracture"] == SOFT_TARGET and df.loc[0, "Fracture"] == -1  # оригінал не змінено


def test_soft_targets_in_masked_loss_and_asl():
    from mediscan.training.losses import AsymmetricLossOptimized, masked_mean_loss

    torch.manual_seed(0)
    crit = AsymmetricLossOptimized(gamma_neg=2, gamma_pos=0, clip=0.05)
    logits = torch.zeros(4, 3, requires_grad=True)
    labels = torch.tensor([[-2.0, -1.0, 1.0]] * 4)
    loss = masked_mean_loss(crit, logits, labels, (0.55, 0.85))
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[:, 1].abs().sum() == 0  # -1 маскується
    assert logits.grad[:, 0].abs().sum() > 0  # -2 (soft) вчиться
    # ASL з дробовою ціллю: мінімум по p — всередині (0, 1), а не на краях
    z = torch.linspace(-6, 6, 1201)
    vals = crit(z, torch.full_like(z, 0.7))
    p_star = torch.sigmoid(z[torch.argmin(vals)]).item()
    assert 0.3 < p_star < 0.99
    # жорсткі цілі — без змін відносно старої поведінки (0/1, маска -1)
    labels01 = torch.tensor([[0.0, -1.0, 1.0]])
    l1 = masked_mean_loss(crit, torch.zeros(1, 3), labels01)
    l0 = (crit(torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 1.0]])) * torch.tensor([[1.0, 0.0, 1.0]])).sum() / 2
    assert torch.allclose(l1, l0)


def test_config_validation():
    from mediscan.config import ConfigError, config_from_dict

    assert config_from_dict({"data": {"uncertain_policy": "soft", "uncertain_soft_range": [0.6, 0.9]}})
    for bad in (
        {"data": {"uncertain_policy": "maybe"}},
        {"data": {"uncertain_map": {"Edema": "twos"}}},
        {"data": {"uncertain_map": {"Flu": "ones"}}},
        {"data": {"uncertain_soft_range": [0.9, 0.2]}},
        {"data": {"parent_blank_policy": "half"}},
    ):
        with pytest.raises(ConfigError):
            config_from_dict(bad)


def test_experiment_configs_resolve():
    from mediscan.config import load_experiment

    base = load_experiment("cs046_base")
    assert base.model.backbone_lr_mult == 0.3 and base.train.asl_gamma_neg == 2.0 and base.train.temperature == "platt"
    assert base.train.ema and base.train.epochs == 10 and base.model.drop_path_rate == 0.3
    assert load_experiment("cs_parent_ignore").data.parent_blank_policy == "ignore"
    assert load_experiment("cs_parent_propagate").data.parent_blank_policy == "propagate"
    u = load_experiment("cs_uncertain_perclass").data
    assert u.uncertain_policy == "per_class" and u.uncertain_map["Edema"] == "ones"


def test_load_split_applies_policies_only_to_train(tmp_path, monkeypatch):
    from mediscan.config import load_experiment
    from mediscan.paths import get_paths
    from mediscan.training.cv_trainer import load_split

    data = tmp_path / "data"
    data.mkdir()
    rows = [*SPLIT, {"Atelectasis": -1.0}]
    for s in ("train", "val", "test"):
        _frame(rows).to_csv(data / f"strict_{s}.csv", index=False)
    _raw([*RAW, {}]).to_csv(data / "mimic-cxr-2.0.0-chexpert.csv.gz", index=False)
    cfg = load_experiment(
        "smoke",
        [
            "data.parent_blank_policy=ignore",
            "data.uncertain_policy=ones",
            f"paths.splits_root={data}",
            f"paths.raw_root={data}",
        ],
    )
    paths = get_paths(cfg.paths)
    tr = load_split(cfg, paths, "train")
    va = load_split(cfg, paths, "val")
    assert tr.loc[6, "Atelectasis"] == 1 and va.loc[6, "Atelectasis"] == -1  # U-Ones лише в train
    assert tr.loc[0, "Lung Opacity"] == -1 and va.loc[0, "Lung Opacity"] == 0  # батько лише в train
    # невизначений батько (рядок 2) політика ones перетворює на 1 ДО політики батьків — і батьківська його вже не чіпає
    assert tr.loc[2, "Lung Opacity"] == 1


def test_rescore_writes_outside_run_dir(tmp_path, monkeypatch):
    import mediscan.data.hierarchy as h
    from mediscan.evaluation.rescore import load_rescore, rescore_run
    from tests.fake_runs import make_run, synthetic_val

    root = tmp_path / "runs"
    monkeypatch.setenv("MEDISCAN_RUNS_ROOT", str(root))
    signal, y, df = synthetic_val(n=300)
    run = make_run(root, "run_301_x", signal, y, df, weights=False)
    before = sorted(p.name for p in run.iterdir())
    raw = pd.DataFrame(
        {
            "subject_id": df["subject_id"],
            "study_id": df["study_id"],
            "Lung Opacity": np.nan,
            "Enlarged Cardiomediastinum": 1.0,
        }
    )
    monkeypatch.setattr(h, "load_raw_parents", lambda raw_csv=None: raw)
    out, res = rescore_run("run_301", n_boot=20)
    assert out.parent.name == "_rescore" and sorted(p.name for p in run.iterdir()) == before
    assert res["n_masked"].get("Lung Opacity", 0) > 0 and "Enlarged Cardiomediastinum" not in res["n_masked"]
    assert res["macro_14_consistent"] != res["macro_14"] and "ci_macro_14_consistent" in res
    assert load_rescore("run_301_x", root)["macro_14"] == pytest.approx(res["macro_14"])
    json.dumps(res, default=float)


def test_init_from_loads_pretrained_weights(tmp_path):
    from mediscan.config import load_experiment
    from mediscan.models.classifier import MIMICModel
    from mediscan.training.cv_trainer import build_model

    torch.manual_seed(1)
    src = MIMICModel("resnet18", pretrained=False)
    w = tmp_path / "pre.pth"
    torch.save(src.state_dict(), w)
    cfg = load_experiment("smoke", ["model.arch=resnet18", "model.pretrained=false", f"model.init_from={w}"])
    m = build_model(cfg, init=True)
    assert all(torch.equal(a, b) for a, b in zip(src.state_dict().values(), m.state_dict().values(), strict=True))
    m2 = build_model(cfg)  # без init (напр. завантаження best.pth після тренування) — init_from ігнорується
    assert not torch.equal(next(iter(src.state_dict().values())), next(iter(m2.state_dict().values())))
