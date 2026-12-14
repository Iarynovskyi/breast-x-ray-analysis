from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from mediscan.utils.logging import get_logger

log = get_logger(__name__)


def _views(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    from mediscan.data.chexpert import TRAIN_CSV, VAL_CSV, chexpert_dir, normalize_key

    d = chexpert_dir(paths)
    raw = pd.read_csv(d / "train.csv", usecols=["Path", "Frontal/Lateral"])
    raw["key"] = raw["Path"].map(normalize_key)
    raw["subject_id"] = "chx_" + raw["key"].str.extract(r"patient(\d+)")[0].astype(int).map("{:05d}".format)
    raw["lateral"] = (raw["Frontal/Lateral"] != "Frontal").astype(int)
    raw["_root"] = str(d)
    split_root = Path(paths.chexpert_splits_root)
    tr_pat = set(pd.read_csv(split_root / TRAIN_CSV, usecols=["subject_id"])["subject_id"])
    va_pat = set(pd.read_csv(split_root / VAL_CSV, usecols=["subject_id"])["subject_id"])
    return raw[raw["subject_id"].isin(tr_pat)], raw[raw["subject_id"].isin(va_pat)]


LATERALS_DIR = "data/interim/laterals"


def _mimic_views(paths, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(paths.images_root)
    out = []
    for split in ("train", "val"):
        front = pd.read_csv(paths.split(f"strict_{split}.csv"), usecols=["subject_id", "jpg_path"]).assign(lateral=0)
        lat = pd.read_csv(Path(paths.root) / LATERALS_DIR / f"laterals_{split}.csv", usecols=["subject_id", "jpg_path"])
        lat = lat[[(root / p).exists() for p in lat["jpg_path"]]].assign(lateral=1)
        df = pd.concat([front, lat], ignore_index=True)
        df["key"], df["_root"] = df["jpg_path"], str(root)
        out.append(df)
    tr, va = out
    assert not set(tr["subject_id"]) & set(va["subject_id"]), "пацієнти train і val перетинаються"
    return tr, va


def _chexpert_frontal(paths, split_csv: str, n: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(Path(paths.chexpert_splits_root) / split_csv, usecols=["subject_id", "jpg_path"])
    df = df.sample(n=min(n, len(df)), random_state=seed)
    return df.assign(lateral=0, key=df["jpg_path"], _root=str(paths.chexpert_images_root))


def _balanced(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for v in (0, 1):
        sub = df[df["lateral"] == v]
        parts.append(sub.sample(n=min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


class _ImgDS(torch.utils.data.Dataset):
    def __init__(self, items: list, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import cv2

        it = self.items[i]
        if isinstance(it, np.ndarray):
            rgb = it
        else:
            img = cv2.imread(str(it))
            if img is None:
                raise FileNotFoundError(it)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.tf(image=rgb)["image"]


@torch.no_grad()
def pooled_features(model, items: list, spec, device, batch_size: int = 32, num_workers: int = 0) -> np.ndarray:
    from mediscan.data.preprocess import eval_transform

    loader = torch.utils.data.DataLoader(
        _ImgDS(items, eval_transform(spec)), batch_size=batch_size, num_workers=num_workers
    )
    out = []
    for x in loader:
        out.append(model.get_pooled_features(x.to(device)).float().cpu().numpy())
    return np.vstack(out)


def synthetic_non_xray(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        h, w = int(rng.integers(200, 400)), int(rng.integers(200, 400))
        kind = i % 4
        if kind == 0:
            img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        elif kind == 1:
            yy, xx = np.mgrid[0:h, 0:w]
            c = rng.integers(0, 256, 3)
            img = np.stack([(xx * c[0] / w + yy * c[1] / h) % 256, (xx * c[1] / w) % 256, (yy * c[2] / h) % 256], -1)
            img = img.astype(np.uint8)
        elif kind == 2:
            s = int(rng.integers(8, 40))
            yy, xx = np.mgrid[0:h, 0:w]
            g = (((yy // s) + (xx // s)) % 2 * 255).astype(np.uint8)
            img = np.stack([g, np.roll(g, s // 2, 0), 255 - g], -1)
        else:
            img = np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
            for _ in range(int(rng.integers(5, 15))):
                y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
                img[y0 : y0 + int(rng.integers(5, 60)), x0 : x0 + int(rng.integers(5, 120))] = rng.integers(0, 256, 3)
        out.append(np.ascontiguousarray(img))
    return out


def train_view_detector(
    device=None,
    n_train: int = 3000,
    n_val: int = 600,
    n_mimic: int = 500,
    n_synth: int = 64,
    pca_k: int = 64,
    seed: int = 42,
    batch_size: int = 32,
    num_workers: int = 0,
    out_dir: Path | None = None,
    source: str = "chexpert",
    min_lateral: int = 500,
) -> tuple[Path, dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from mediscan.api.input_guard import VIEW_DETECTOR_FILE, image_stats
    from mediscan.models.registry import active_specs, is_ensemble, load_active_model
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    paths = get_paths()
    device = device or get_device()
    model, info = load_active_model(device)
    spec = active_specs(info)[0]
    enc_md5 = (info["members"][0].get("weights_md5") if is_ensemble(info) else info.get("weights_md5")) or ""
    enc = model.members[0] if is_ensemble(info) else model
    enc_name = info["members"][0]["run"] if is_ensemble(info) else info["run"]

    if source not in ("chexpert", "mimic"):
        raise ValueError(f"source={source!r}: очікується chexpert | mimic")
    tr_all, va_all = _views(paths) if source == "chexpert" else _mimic_views(paths, seed)
    if source == "mimic":
        n_lat = {"train": int(tr_all["lateral"].sum()), "val": int(va_all["lateral"].sum())}
        if n_lat["train"] < min_lateral:
            raise FileNotFoundError(
                f"бічних знімків MIMIC на диску замало: {n_lat} (потрібно ≥ {min_lateral} у train), спершу завантаж їх"
            )
        n_train = min(n_train, n_lat["train"])
        n_val = min(n_val, n_lat["val"])
    tr = _balanced(tr_all, n_train, seed)
    va = _balanced(va_all, n_val, seed)
    log.info(
        "View detector: train %s, held-out %s (енкодер %s на %s)",
        tr["lateral"].value_counts().to_dict(),
        va["lateral"].value_counts().to_dict(),
        enc_name,
        device,
    )

    def feats(df):
        return pooled_features(
            enc,
            [Path(r) / k for r, k in zip(df["_root"], df["key"], strict=True)],
            spec,
            device,
            batch_size,
            num_workers,
        )

    f_tr, f_va = feats(tr), feats(va)
    y_tr, y_va = tr["lateral"].to_numpy(), va["lateral"].to_numpy()
    mean = f_tr.mean(0)
    std = f_tr.std(0) + 1e-6
    clf = LogisticRegression(C=0.1, max_iter=3000)
    clf.fit((f_tr - mean) / std, y_tr)
    p_va = clf.predict_proba((f_va - mean) / std)[:, 1]
    w = clf.coef_[0] / std
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * mean / std))

    from mediscan.api.input_guard import ViewDetector, fit_feature_model

    f_front_tr, f_front_va = f_tr[y_tr == 0], f_va[y_va == 0]
    f_chx_va = None
    if source == "mimic":
        f_chx_tr = feats(_chexpert_frontal(paths, "chexpert_train.csv", n_train, seed))
        f_chx_va = feats(_chexpert_frontal(paths, "chexpert_val.csv", n_val, seed))
        f_front_tr, f_front_va = np.vstack([f_front_tr, f_chx_tr]), np.vstack([f_front_va, f_chx_va])
    fm, comps, eig, res_scale = fit_feature_model(f_front_tr, k=pca_k)
    det = ViewDetector(fm, comps, eig, res_scale, w, b, 0.0, 1.0, enc_md5, {})
    d_front = det.distance(f_front_va)
    det.dist_q50, det.dist_q99 = float(np.percentile(d_front, 50)), float(np.percentile(d_front, 99))
    det_params = det.params()
    s_va = det.scores(f_va)
    assert np.allclose(s_va["p_not_frontal"], p_va, atol=1e-3), "перерахунок коефіцієнтів голови зламався"

    metrics: dict[str, Any] = {
        "heldout": {
            "n_frontal": int((y_va == 0).sum()),
            "n_lateral": int((y_va == 1).sum()),
            "auroc_p_not_frontal": float(roc_auc_score(y_va, p_va)),
            "acc@0.5": float(((p_va >= 0.5) == y_va).mean()),
            "false_alarm_frontal@0.5": float((p_va[y_va == 0] >= 0.5).mean()),
            "miss_lateral@0.5": float((p_va[y_va == 1] < 0.5).mean()),
            "auroc_feature_distance_lateral": float(roc_auc_score(y_va, s_va["feature_distance"])),
            "unreliable_rate_frontal": float((s_va["ood_score"][y_va == 0] >= 0.5).mean()),
            "unreliable_rate_lateral": float((s_va["ood_score"][y_va == 1] >= 0.5).mean()),
        }
    }
    if f_chx_va is not None:
        s_c = det.scores(f_chx_va)
        metrics["chexpert_val_frontal"] = {
            "n": len(f_chx_va),
            "false_alarm_not_frontal@0.5": float((s_c["p_not_frontal"] >= 0.5).mean()),
            "unreliable_rate": float((s_c["ood_score"] >= 0.5).mean()),
            "feature_score>0": float((s_c["feature_score"] > 0).mean()),
        }
    quality_ref: dict[str, Any] = {}
    stats_rows = []
    if n_mimic:
        from mediscan.data.labels import load_labels

        mv = load_labels(str(paths.split("strict_val.csv"))).sample(n=n_mimic, random_state=seed)
        items = [Path(paths.images_root) / p for p in mv["jpg_path"]]
        s_m = det.scores(pooled_features(enc, items, spec, device, batch_size, num_workers))
        metrics["mimic_val_frontal"] = {
            "n": len(items),
            "false_alarm_not_frontal@0.5": float((s_m["p_not_frontal"] >= 0.5).mean()),
            "unreliable_rate": float((s_m["ood_score"] >= 0.5).mean()),
            "feature_score>0": float((s_m["feature_score"] > 0).mean()),
        }
        import cv2

        for p in items:
            img = cv2.imread(str(p))
            if img is not None:
                stats_rows.append(image_stats(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if n_synth:
        f_syn = pooled_features(enc, synthetic_non_xray(n_synth, seed), spec, device, batch_size, 0)
        s_s = det.scores(f_syn)
        metrics["synthetic_non_xray"] = {
            "n": n_synth,
            "flagged_rate": float((s_s["ood_score"] >= 0.5).mean()),
            "mean_ood_score": float(s_s["ood_score"].mean()),
            "median_feature_distance": float(np.median(s_s["feature_distance"])),
            "auroc_distance_vs_heldout_frontal": float(
                roc_auc_score(
                    np.r_[np.zeros((y_va == 0).sum()), np.ones(len(f_syn))],
                    np.r_[s_va["feature_distance"][y_va == 0], s_s["feature_distance"]],
                )
            ),
        }
    if stats_rows:
        st = pd.DataFrame(stats_rows)
        quality_ref = {
            c: [float(st[c].quantile(0.005)), float(st[c].quantile(0.5)), float(st[c].quantile(0.995))]
            for c in ("mean", "std", "lap_var", "colorfulness")
        }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir or Path(paths.runs_root) / f"view_detector_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=False)
    doc = {
        "kind": "view_detector",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "encoder_run": enc_name,
        "encoder_weights_md5": enc_md5,
        "preprocess": spec.to_dict(),
        "features": "pooled backbone features (MIMICModel.get_pooled_features)",
        "head": "LogisticRegression(C=0.1) on standardized features; target 1 = not frontal (lateral)",
        "data": (
            "CheXpert-v1.0-small train.csv frontal vs lateral; split by chexpert_v1 patients"
            if source == "chexpert"
            else "MIMIC-CXR-JPG: frontal strict_v2 train vs LATERAL/LL of strict train patients (head); "
            "feature distance: frontal MIMIC strict train + chexpert_256 train, "
            "quantiles on MIMIC val + chexpert_256 val"
        ),
        "source": source,
        "n_train": tr["lateral"].value_counts().to_dict(),
        "metrics": metrics,
        "quality_ref_mimic": quality_ref,
        **det_params,
    }
    (out_dir / VIEW_DETECTOR_FILE).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    report = {k: v for k, v in doc.items() if k not in ("mean", "std", "coef")}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir, report
