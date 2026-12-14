from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mediscan.data.photo_aug import screen_photo
from mediscan.data.synthetic_docs import document_image
from mediscan.models.xray_gate import GATE_JSON, GATE_ONNX, GATE_SIZE, gate_preprocess, sigmoid
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

IMAGENETTE = "data/external/imagenette/imagenette2"
LFW = "data/external/lfw/lfw_home/lfw_funneled"
NIH_TEST_CSV = "data/processed/splits/nih_cxr14/nih_test.csv"
ARCH = "mobilenetv3_small_100"
TRAIN_LONG, PHOTO_LONG = 320, 512
SYNTH_VAL0, SYNTH_TEST0 = 100_000, 200_000
DOC_VAL0, DOC_TEST0 = 100_000, 200_000
GRAY_VAL_SETS = ("neg/imagenette_holdout_gray", "neg/lfw_val", "neg/documents_val_gray")
GRAY_TEST_SETS = ("neg/imagenette_val_gray", "neg/lfw_test", "neg/documents_test_gray")
CRITERION = {"nih_eval_clean_max": 0.007, "nih_eval_photo_max": 0.015, "gray_caught_min": 0.90}


def load_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def shrink(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= long_side:
        return img
    s = long_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def to_gray3(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)


def synthetic_negative(i: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng([seed, int(i), 7])
    h, w = int(rng.integers(160, 480)), int(rng.integers(160, 480))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    kind = int(i) % 8
    if kind == 0:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    elif kind == 1:
        c = rng.uniform(0, 255, 3)
        img = np.stack([(xx * c[0] / w + yy * c[1] / h) % 256, (xx * c[1] / w) % 256, (yy * c[2] / h) % 256], -1)
    elif kind == 2:
        s = int(rng.integers(8, 48))
        g = (((yy // s) + (xx // s)) % 2 * 255).astype(np.uint8)
        img = np.stack([g, np.roll(g, s // 2, 0), 255 - g], -1)
    elif kind == 3:
        img = np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
        for _ in range(int(rng.integers(5, 20))):
            y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
            img[y0 : y0 + int(rng.integers(5, 80)), x0 : x0 + int(rng.integers(5, 160))] = rng.integers(0, 256, 3)
    elif kind == 4:
        v = rng.integers(0, 256) if rng.random() < 0.5 else rng.integers(0, 256, 3)
        img = np.full((h, w, 3), v, np.uint8)
    elif kind == 5:
        a = float(rng.uniform(0, 2 * np.pi))
        base = (xx * np.cos(a) + yy * np.sin(a)) / max(h, w)
        g = (base - base.min()) / max(float(np.ptp(base)), 1e-6) * rng.uniform(100, 230) + rng.uniform(0, 25)
        img = np.repeat((g + rng.normal(0, rng.uniform(0, 30), g.shape))[..., None], 3, -1)
    elif kind == 6:
        g = cv2.GaussianBlur(rng.normal(128, 60, (h, w)).astype(np.float32), (0, 0), float(rng.uniform(1, 12)))
        img = np.repeat(g[..., None], 3, -1)
    else:
        period = float(rng.uniform(6, 40))
        g = 128 + 100 * np.sign(np.sin(2 * np.pi * yy / period)) * (rng.random((h, 1)) < 0.7)
        img = np.repeat(g[..., None], 3, -1)
    return np.clip(np.asarray(img, np.float32), 0, 255).astype(np.uint8)


Item = tuple[str, Any, int, bool]


class GateDS(torch.utils.data.Dataset):
    def __init__(self, items: list[Item], mode: str, seed: int = 0, gray_p: float = 0.5, photo_p: float = 0.5):
        self.items, self.mode, self.seed, self.gray_p, self.photo_p = items, mode, seed, gray_p, photo_p

    def __len__(self) -> int:
        return len(self.items)

    def _raw(self, i: int) -> np.ndarray:
        src, ref, _, _ = self.items[i]
        if src == "file":
            return load_rgb(ref)
        return document_image(int(ref)) if src == "doc" else synthetic_negative(int(ref))

    def __getitem__(self, i: int):
        _, _, y, gray = self.items[i]
        img = self._raw(i)
        if self.mode == "train":
            rng = np.random.default_rng()
            img = shrink(img, TRAIN_LONG)
            if gray or (y == 1 and rng.random() < self.gray_p):
                img = to_gray3(img)
            if rng.random() < self.photo_p:
                img = screen_photo(img, rng)
            if rng.random() < 0.5:
                img = img[:, ::-1]
            h, w = img.shape[:2]
            ch, cw = int(h * rng.uniform(0.8, 1.0)), int(w * rng.uniform(0.8, 1.0))
            y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
            img = np.ascontiguousarray(img[y0 : y0 + ch, x0 : x0 + cw])
        else:
            if gray:
                img = to_gray3(img)
            if self.mode == "photo":
                img = screen_photo(shrink(img, PHOTO_LONG), np.random.default_rng([self.seed, i]))
        return torch.from_numpy(gate_preprocess(img)[0]), torch.tensor(float(y))


def _files(df: pd.DataFrame, root: Path) -> list[Path]:
    return [root / p for p in df["jpg_path"]]


def lfw_split(root: Path, seed: int) -> dict[str, list[Path]]:
    persons = sorted(p for p in root.iterdir() if p.is_dir())
    u = np.random.default_rng([seed, 5]).random(len(persons))
    parts: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for p, v in zip(persons, u, strict=True):
        parts["train" if v < 0.70 else "val" if v < 0.85 else "test"].extend(sorted(p.glob("*.jpg")))
    return parts


def nih_split(csv: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(csv, usecols=["dicom_id", "subject_id", "jpg_path"])
    pats = np.array(sorted(df["subject_id"].unique()))
    perm = np.random.default_rng(seed).permutation(len(pats))
    cal = set(pats[perm[: len(pats) // 2]])
    return df.assign(part=np.where(df["subject_id"].isin(cal), "cal", "eval"))


def build_sets(
    paths,
    n_pos: int,
    seed: int,
    imagenette: Path,
    lfw: Path,
    n_synth: int = 1500,
    n_synth_eval: int = 300,
    n_lfw_train: int = 4000,
    n_doc_train: int = 4000,
    n_doc_val: int = 600,
    n_doc_test: int = 1200,
) -> dict:
    rng = np.random.default_rng(seed)
    mroot, croot = Path(paths.images_root), Path(paths.chexpert_images_root)
    croot_split = Path(paths.chexpert_splits_root)
    mtr = pd.read_csv(paths.split("strict_train.csv"), usecols=["jpg_path"]).sample(n=n_pos, random_state=seed)
    ctr = pd.read_csv(croot_split / "chexpert_train.csv", usecols=["jpg_path"]).sample(n=n_pos, random_state=seed)
    mva = pd.read_csv(paths.split("strict_val.csv"), usecols=["jpg_path"])
    cva = pd.read_csv(croot_split / "chexpert_val.csv", usecols=["jpg_path"])
    nih = nih_split(Path(paths.root) / NIH_TEST_CSV, seed)
    nroot = Path(paths.nih_images_root)
    inet_tr = sorted((imagenette / "train").rglob("*.JPEG"))
    inet_te = sorted((imagenette / "val").rglob("*.JPEG"))
    perm = rng.permutation(len(inet_tr))
    n_hold = len(inet_tr) // 10
    inet_val = [inet_tr[j] for j in sorted(perm[:n_hold])]
    inet_trn = [inet_tr[j] for j in sorted(perm[n_hold:])]
    lf = lfw_split(lfw, seed)
    lfw_trn = [lf["train"][j] for j in sorted(rng.choice(len(lf["train"]), min(n_lfw_train, len(lf["train"])), False))]

    def files(ps, y, gray=False) -> list[Item]:
        return [("file", str(p), y, gray) for p in ps]

    def synth(start, n) -> list[Item]:
        return [("synth", start + k, 1, False) for k in range(n)]

    def docs(start, n, gray=False) -> list[Item]:
        return [("doc", start + k, 1, gray) for k in range(n)]

    return {
        "train": files(_files(mtr, mroot), 0)
        + files(_files(ctr, croot), 0)
        + files(inet_trn, 1)
        + files(lfw_trn, 1, True)
        + docs(0, n_doc_train)
        + synth(0, n_synth),
        "cal": {"pos": {"nih_cal": files(_files(nih[nih["part"] == "cal"], nroot), 0)}, "neg": {}},
        "val": {
            "pos": {"mimic_val": files(_files(mva, mroot), 0), "chexpert_val": files(_files(cva, croot), 0)},
            "neg": {
                "imagenette_holdout_color": files(inet_val, 1),
                "imagenette_holdout_gray": files(inet_val, 1, True),
                "lfw_val": files(lf["val"], 1, True),
                "documents_val_color": docs(DOC_VAL0, n_doc_val),
                "documents_val_gray": docs(DOC_VAL0, n_doc_val, True),
                "synthetic": synth(SYNTH_VAL0, n_synth_eval),
            },
        },
        "test": {
            "pos": {"nih_eval": files(_files(nih[nih["part"] == "eval"], nroot), 0)},
            "neg": {
                "imagenette_val_color": files(inet_te, 1),
                "imagenette_val_gray": files(inet_te, 1, True),
                "lfw_test": files(lf["test"], 1, True),
                "documents_test_color": docs(DOC_TEST0, n_doc_test),
                "documents_test_gray": docs(DOC_TEST0, n_doc_test, True),
                "synthetic": synth(SYNTH_TEST0, n_synth_eval),
            },
        },
        "nih": nih,
        "counts": {
            "train_pos_mimic": len(mtr),
            "train_pos_chexpert": len(ctr),
            "train_neg_imagenette": len(inet_trn),
            "train_neg_lfw": len(lfw_trn),
            "train_neg_documents": n_doc_train,
            "train_neg_synthetic": n_synth,
            "lfw_images_train_val_test": [len(lf[k]) for k in ("train", "val", "test")],
            "lfw_persons_train_val_test": [len({p.parent.name for p in lf[k]}) for k in ("train", "val", "test")],
            "nih_cal_eval_images": [int((nih["part"] == k).sum()) for k in ("cal", "eval")],
            "nih_cal_eval_patients": [int(nih.loc[nih["part"] == k, "subject_id"].nunique()) for k in ("cal", "eval")],
        },
    }


@torch.no_grad()
def torch_scores(model, items: list[Item], mode: str, device, seed: int, bs: int = 128, workers: int = 4) -> np.ndarray:
    dl = torch.utils.data.DataLoader(GateDS(items, mode, seed), batch_size=bs, num_workers=workers)
    out = []
    for x, _ in dl:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu().numpy().reshape(-1))
    return sigmoid(np.concatenate(out))


def onnx_scores(gate, items: list[Item], mode: str, seed: int, bs: int = 64, workers: int = 4) -> np.ndarray:
    dl = torch.utils.data.DataLoader(GateDS(items, mode, seed), batch_size=bs, num_workers=workers)
    return sigmoid(np.concatenate([gate.logits(x.numpy()) for x, _ in dl]))


def threshold_max_reject(p: np.ndarray, max_reject: float) -> float:
    s = np.sort(np.asarray(p, np.float64))[::-1]
    k = math.floor(max_reject * len(s))
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else 0.0


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def flag_rate(p: np.ndarray, thr: float) -> dict:
    k, n = int((p >= thr).sum()), len(p)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci95": wilson(k, n)}


def score_sets(score_fn, sets: dict) -> dict[str, np.ndarray]:
    out = {}
    for name, items in sets["pos"].items():
        out[f"pos/{name}/clean"] = score_fn(items, "clean")
        out[f"pos/{name}/photo"] = score_fn(items, "photo")
    for name, items in sets["neg"].items():
        out[f"neg/{name}"] = score_fn(items, "clean")
    return out


def pick_threshold(scores: dict[str, np.ndarray], max_reject: float) -> tuple[float, dict[str, float]]:
    per = {k: threshold_max_reject(v, max_reject) for k, v in scores.items() if k.startswith("pos/")}
    return max(per.values()), per


def summarize(scores: dict[str, np.ndarray], thr: float) -> dict[str, dict]:
    return {
        k: {**flag_rate(v, thr), "role": "відкинуто рентгенів" if k.startswith("pos/") else "спіймано не-рентгенів"}
        for k, v in scores.items()
    }


def summarize2(scores: dict[str, np.ndarray], hard: float, soft: float) -> dict[str, dict]:
    return {"hard": summarize(scores, hard), "soft": summarize(scores, soft)}


def train_xray_gate(
    device=None,
    n_pos: int = 6000,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 5e-4,
    max_reject: float = 0.005,
    soft_reject: float = 0.03,
    gray_p: float = 0.5,
    photo_p: float = 0.5,
    num_workers: int = 4,
    seed: int = 42,
    imagenette: str | None = None,
    lfw: str | None = None,
    epoch_eval_n: int = 2000,
    resume: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    import timm

    from mediscan.models.xray_gate import XrayGate
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    torch.manual_seed(seed)
    paths = get_paths()
    device = device or get_device()
    inet = Path(imagenette) if imagenette else Path(paths.root) / IMAGENETTE
    lfw_root = Path(lfw) if lfw else Path(paths.root) / LFW
    if not (inet / "train").is_dir():
        raise FileNotFoundError(f"{inet}: немає Imagenette (imagenette2/train, val)")
    if not lfw_root.is_dir():
        raise FileNotFoundError(f"{lfw_root}: немає LFW (fetch_lfw_people(data_home=data/external/lfw))")
    sets = build_sets(paths, n_pos, seed, inet, lfw_root)
    log.info("xray gate: %s, train %d знімків; %s", ARCH, len(sets["train"]), sets["counts"])
    if resume:
        out_dir = Path(resume) if Path(resume).is_absolute() else Path(paths.runs_root) / resume
        if not (out_dir / "best.pth").exists():
            raise FileNotFoundError(out_dir / "best.pth")
    else:
        out_dir = Path(paths.runs_root) / f"xray_gate_{datetime.now():%Y%m%d_%H%M%S}"
        out_dir.mkdir(parents=True)
        sets["nih"].to_csv(out_dir / "nih_split.csv", index=False)

    model = timm.create_model(ARCH, pretrained=not resume, num_classes=1).to(device)
    dl = torch.utils.data.DataLoader(
        GateDS(sets["train"], "train", seed, gray_p, photo_p),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    rs = np.random.default_rng(seed)

    def sub(items):
        return [items[j] for j in sorted(rs.choice(len(items), min(epoch_eval_n, len(items)), replace=False))]

    cal_small = {"pos": {k: sub(v) for k, v in sets["cal"]["pos"].items()}, "neg": {}}
    gray_small = {"pos": {}, "neg": {k.split("/")[1]: sub(sets["val"]["neg"][k.split("/")[1]]) for k in GRAY_VAL_SETS}}
    history, best, best_state = [], (-1.0, -1), None
    if resume:
        history = pd.read_csv(out_dir / "history.csv").to_dict("records")
        best_state = torch.load(out_dir / "best.pth", map_location="cpu", weights_only=True)
        epochs = len(history)
    for ep in range(1, 0 if resume else epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit = model(x).float().reshape(-1)
            loss = loss_fn(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + float(loss) * len(y), n + len(y)
        model.eval()

        def fn(it, m):
            return torch_scores(model, it, m, device, seed, workers=num_workers)

        thr, _ = pick_threshold(score_sets(fn, cal_small), max_reject)
        caught = {k: v["rate"] for k, v in summarize(score_sets(fn, gray_small), thr).items()}
        row = {
            "epoch": ep,
            "train_loss": tot / max(n, 1),
            "nih_cal_hard_threshold": thr,
            **{f"caught_{k.split('/')[1]}": v for k, v in caught.items()},
            "min_gray_caught": min(caught.values()),
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        log.info("xray gate epoch %d: %s", ep, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if (row["min_gray_caught"], ep) > best:
            best, best_state = (
                (row["min_gray_caught"], ep),
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best_state)
    if not resume:
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        torch.save(best_state, out_dir / "best.pth")
    best_epoch = int(max(history, key=lambda r: (r["min_gray_caught"], r["epoch"]))["epoch"])

    cpu_model = model.float().cpu().eval()
    dummy = torch.from_numpy(gate_preprocess(np.full((256, 256, 3), 128, np.uint8)))
    onnx_path = out_dir / GATE_ONNX
    torch.onnx.export(
        cpu_model,
        (dummy,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logit"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    meta: dict[str, Any] = {
        "kind": "xray_gate",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "arch": ARCH,
        "pretrained": "timm (Hugging Face), ImageNet",
        "onnx": GATE_ONNX,
        "input_size": GATE_SIZE,
        "preprocess": "RGB uint8 -> cv2.resize(224x224, INTER_AREA) -> /255 -> (x - mean) / std ImageNet -> NCHW",
        "output": (
            "logit; p_not_xray = sigmoid(logit); p >= threshold -> not_xray (severe, ненадійно); "
            "інакше p >= soft_threshold -> maybe_not_xray (попередження)"
        ),
        "threshold": None,
        "soft_threshold": None,
        "threshold_rule": (
            f"NIH test (nih_256) поділено за пацієнтами навпіл (seed {seed}); на NIH-cal (чисті й «фото екрана»): "
            f"hard: найменший поріг з часткою відкинутих ≤ {max_reject:.1%} у кожному з двох наборів; soft: те саме "
            f"з ≤ {soft_reject:.1%}. NIH-eval у виборі порогів і епохи не брав участі"
        ),
        "criterion": {
            "rule": (
                f"на NIH-eval hard відкидає ≤ {CRITERION['nih_eval_clean_max']:.1%} чистих і "
                f"≤ {CRITERION['nih_eval_photo_max']:.1%} «фото»; сірих не-рентгенів (Imagenette val сірі, LFW test, "
                f"документи test сірі) hard ловить ≥ {CRITERION['gray_caught_min']:.0%} у кожному наборі"
            ),
            **CRITERION,
        },
        "train": {
            **sets["counts"],
            "epochs": epochs,
            "best_epoch": best_epoch,
            "epoch_rule": (
                "найбільший мінімум частки спійманих сірих негативів val (Imagenette сірі, LFW val, документи val "
                f"сірі; підвибірки до {epoch_eval_n}) за hard-порогом з підвибірки NIH-cal; при рівності: пізніша"
            ),
            "batch_size": batch_size,
            "lr": lr,
            "gray_p_negatives": gray_p,
            "photo_p": photo_p,
            "seed": seed,
            "nih_note": "NIH train-частини на диску немає; NIH test поділено на NIH-cal / NIH-eval (nih_split.csv)",
        },
    }
    gate_json = out_dir / GATE_JSON
    gate_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    gate = XrayGate(gate_json)
    xs = [x for x, _ in torch.utils.data.DataLoader(GateDS(sets["val"]["pos"]["mimic_val"][:64], "photo", seed), 64)]
    with torch.no_grad():
        d_onnx = float(np.max(np.abs(gate.logits(xs[0].numpy()) - cpu_model(xs[0]).numpy().reshape(-1))))
    meta["onnx_vs_pytorch_max_abs_logit"] = d_onnx
    log.info("ONNX проти PyTorch: max |Δ logit| %.2e", d_onnx)

    def onnx_fn(items, mode):
        return onnx_scores(gate, items, mode, seed, workers=num_workers)

    def save(name: str, sc: dict) -> None:
        np.savez_compressed(out_dir / f"scores_{name}.npz", **{k.replace("/", "__"): v for k, v in sc.items()})

    sc = score_sets(onnx_fn, sets["cal"])
    hard, per_hard = pick_threshold(sc, max_reject)
    soft, per_soft = pick_threshold(sc, soft_reject)
    meta.update(
        threshold=hard,
        soft_threshold=soft,
        threshold_per_cal_set={"hard": per_hard, "soft": per_soft},
        threshold_recorded_at=datetime.now().isoformat(timespec="seconds"),
        cal=summarize2(sc, hard, soft),
    )
    gate_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    save("cal", sc)
    log.info("пороги hard %.6f / soft %.6f записано (%s)", hard, soft, meta["threshold_recorded_at"])

    sv = score_sets(onnx_fn, sets["val"])
    save("val", sv)
    meta["val"] = summarize2(sv, hard, soft)
    st = score_sets(onnx_fn, sets["test"])
    save("test", st)
    meta["test"] = summarize2(st, hard, soft)
    th = meta["test"]["hard"]
    clean, photo = th["pos/nih_eval/clean"]["rate"], th["pos/nih_eval/photo"]["rate"]
    gray = {k.split("/")[1]: th[k]["rate"] for k in GRAY_TEST_SETS}
    meta["criterion"].update(
        nih_eval_clean_rejected=clean,
        nih_eval_photo_rejected=photo,
        gray_caught=gray,
        gray_caught_pooled=float(
            sum(th[k]["k"] for k in GRAY_TEST_SETS) / max(1, sum(th[k]["n"] for k in GRAY_TEST_SETS))
        ),
        evaluated_at=datetime.now().isoformat(timespec="seconds"),
        **{
            "pass": bool(
                clean <= CRITERION["nih_eval_clean_max"]
                and photo <= CRITERION["nih_eval_photo_max"]
                and min(gray.values()) >= CRITERION["gray_caught_min"]
            )
        },
    )
    gate_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir, meta
