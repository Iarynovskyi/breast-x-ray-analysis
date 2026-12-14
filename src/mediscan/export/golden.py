from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mediscan.utils.logging import get_logger

log = get_logger(__name__)

GOLDEN_CLASSES = (
    "Pleural Effusion",
    "Cardiomegaly",
    "Edema",
    "Pneumothorax",
    "Atelectasis",
    "Consolidation",
    "Lung Lesion",
    "Fracture",
)
N_NORMAL = 2


def select_val_images(seed: int = 2026) -> list[dict[str, Any]]:
    import pandas as pd

    from mediscan.constants import DEVICES, LABELS, NO_FINDING
    from mediscan.paths import get_paths

    paths = get_paths()
    df = pd.read_csv(paths.split("strict_val.csv"))
    exists = df["jpg_path"].map(lambda p: (Path(paths.images_root) / p).exists())
    df = df[exists]
    path_cols = [n for n in LABELS if n != NO_FINDING and n not in DEVICES]
    picked: list[dict[str, Any]] = []
    used: set[str] = set()
    for i, cls in enumerate(GOLDEN_CLASSES):
        cand = df[(df[cls] == 1) & ~df["jpg_path"].isin(used)]
        row = cand.sample(n=1, random_state=seed + i).iloc[0]
        used.add(row["jpg_path"])
        picked.append({"kind": "val", "why": f"{cls} = 1", "jpg_path": row["jpg_path"]})
    lab = df[path_cols].fillna(0)
    normal = df[(df[NO_FINDING] == 1) & ~lab.isin([1, -1]).any(axis=1) & ~df["jpg_path"].isin(used)]
    for _, row in normal.sample(n=N_NORMAL, random_state=seed).iterrows():
        picked.append({"kind": "val", "why": "No Finding = 1, без патологій", "jpg_path": row["jpg_path"]})
    return picked


def synthetic_inputs() -> list[tuple[str, str, bytes]]:
    gray = np.full((512, 512, 3), 128, np.uint8)
    rng = np.random.default_rng(7)
    base = np.tile(np.linspace(20, 230, 384, dtype=np.float32)[None, :], (512, 1))
    noisy = np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)
    noisy = cv2.rotate(noisy, cv2.ROTATE_90_CLOCKWISE)
    noisy = cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)
    out = []
    for name, why, img in (
        ("synthetic_gray", "однотонне сіре 512x512 (128)", gray),
        ("synthetic_rot_noise", "градієнт + гаусів шум (σ 25), повернуте на 90°, 384x512", noisy),
    ):
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("PNG")
        out.append((name, why, buf.tobytes()))
    return out


def guard_synthetic_inputs() -> list[tuple[str, str, bytes]]:
    rng = np.random.default_rng(11)
    color = rng.integers(0, 256, (320, 300, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:360, 0:360]
    g = (((yy // 24) + (xx // 24)) % 2 * 255).astype(np.uint8)
    checker = np.stack([g, np.roll(g, 12, 0), 255 - g], -1)
    out = []
    for name, why, img in (
        ("synthetic_color_noise", "кольоровий рівномірний шум 320x300", color),
        ("synthetic_color_checker", "кольорова шахівниця 360x360, клітинка 24 px", checker),
    ):
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("PNG")
        out.append((name, why, buf.tobytes()))
    return out


IMAGENETTE_VAL = "data/external/imagenette/imagenette2/val"


def gray_photo_inputs(n: int = 2, seed: int = 2026) -> list[tuple[str, str, bytes]]:
    from mediscan.paths import get_paths

    root = Path(get_paths().root) / IMAGENETTE_VAL
    files = sorted(root.rglob("*.JPEG")) if root.is_dir() else []
    if not files:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for k, j in enumerate(sorted(rng.choice(len(files), n, replace=False))):
        img = cv2.imread(str(files[j]), cv2.IMREAD_GRAYSCALE)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("PNG")
        cls = files[j].parent.name
        out.append((f"gray_photo_{k:02d}", f"Imagenette val {cls}/{files[j].name}, відтінки сірого", buf.tobytes()))
    return out


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG")
    return buf.tobytes()


def gray_face_inputs(n: int = 1, seed: int = 2026) -> list[tuple[str, str, bytes]]:
    from mediscan.paths import get_paths
    from mediscan.training.xray_gate import LFW, lfw_split

    root = Path(get_paths().root) / LFW
    if not root.is_dir():
        return []
    files = lfw_split(root, 42)["test"]
    rng = np.random.default_rng(seed)
    out = []
    for k, j in enumerate(sorted(rng.choice(len(files), n, replace=False))):
        img = cv2.imread(str(files[j]), cv2.IMREAD_GRAYSCALE)
        out.append((f"gray_face_{k:02d}", f"LFW test {files[j].parent.name}/{files[j].name}, сірий", _png(img)))
    return out


def document_inputs(seed: int = 2026) -> list[tuple[str, str, bytes]]:
    from mediscan.data.synthetic_docs import KINDS, document_image
    from mediscan.training.xray_gate import DOC_TEST0

    base = DOC_TEST0 + (seed % 100) * len(KINDS)
    page = cv2.cvtColor(document_image(base + KINDS.index("page")), cv2.COLOR_RGB2GRAY)
    ui = cv2.cvtColor(document_image(base + KINDS.index("ui_light")), cv2.COLOR_RGB2BGR)
    return [
        ("document_00", f"згенерована сторінка тексту №{base}, сірий", _png(page)),
        ("screenshot_00", f"згенерований скриншот інтерфейсу №{base + 2}, кольоровий", _png(ui)),
    ]


def select_lateral_images(n: int = 2, seed: int = 2026) -> list[dict[str, Any]]:
    import pandas as pd

    from mediscan.paths import get_paths

    paths = get_paths()
    df = pd.read_csv(Path(paths.root) / "data/interim/laterals/laterals_val.csv")
    df = df[df["jpg_path"].map(lambda p: (Path(paths.images_root) / p).exists())]
    if len(df) < n:
        raise FileNotFoundError(f"бічних знімків val на диску {len(df)} < {n}")
    rows = df.sample(n=n, random_state=seed)
    return [
        {"kind": "lateral", "why": f"бічна проєкція ({r.ViewPosition})", "jpg_path": r.jpg_path}
        for r in rows.itertuples()
    ]


def _cam_classes(probs: np.ndarray) -> list[int]:
    from mediscan.constants import DEVICES, LABELS, NO_FINDING

    path = [i for i, n in enumerate(LABELS) if n != NO_FINDING and n not in DEVICES]
    top = max(path, key=lambda i: float(probs[i]))
    second = (
        LABELS.index("Pleural Effusion") if top != LABELS.index("Pleural Effusion") else LABELS.index("Cardiomegaly")
    )
    return [top, second]


def export_golden(
    out_dir: str | Path | None = None, device: str = "cpu", seed: int = 2026, guard_inputs: bool = False
) -> dict[str, Any]:
    import torch
    from fastapi.testclient import TestClient

    from mediscan import __version__
    from mediscan.api.app import create_app, load_settings
    from mediscan.api.service import MediScanService
    from mediscan.export.bundle import git_commit, md5
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    paths = get_paths()
    out = Path(out_dir) if out_dir else paths.root / "export" / "golden"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    settings = {**load_settings(), "device": device}
    svc = MediScanService.from_active(
        get_device(device),
        use_nlp=settings["nlp"],
        cam_method=settings["cam_method"],
        threshold_method=settings["threshold_method"],
        strip_comparisons=settings["strip_comparisons"],
        report_consistency=settings["report_consistency"],
    )
    app = create_app(service=svc, settings=settings)
    items: list[dict[str, Any]] = []
    inputs: list[tuple[str, dict, bytes, str]] = []
    for i, it in enumerate(select_val_images(seed)):
        data = (Path(paths.images_root) / it["jpg_path"]).read_bytes()
        inputs.append((f"val_{i:02d}", it, data, "jpg"))
    for name, why, data in synthetic_inputs():
        inputs.append((name, {"kind": "synthetic", "why": why}, data, "png"))
    if guard_inputs:
        for i, it in enumerate(select_lateral_images(seed=seed)):
            data = (Path(paths.images_root) / it["jpg_path"]).read_bytes()
            inputs.append((f"lateral_{i:02d}", it, data, "jpg"))
        for name, why, data in guard_synthetic_inputs():
            inputs.append((name, {"kind": "synthetic", "why": why}, data, "png"))
        for name, why, data in gray_photo_inputs(seed=seed):
            inputs.append((name, {"kind": "gray_photo", "why": why}, data, "png"))
        for name, why, data in gray_face_inputs(seed=seed):
            inputs.append((name, {"kind": "gray_face", "why": why}, data, "png"))
        for name, why, data in document_inputs(seed=seed):
            inputs.append((name, {"kind": "document", "why": why}, data, "png"))

    with TestClient(app) as client:
        for gid, meta, data, ext in inputs:
            d = out / gid
            d.mkdir()
            (d / f"input.{ext}").write_bytes(data)
            r = client.post("/api/analyze", files={"file": (f"input.{ext}", data, f"image/{ext}")})
            if r.status_code != 200:
                raise RuntimeError(f"{gid}: /api/analyze -> {r.status_code} {r.text[:200]}")
            resp = r.json()
            (d / "response.json").write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")
            p_not_xray = None
            if getattr(svc, "xray_gate", None) is not None:
                p_not_xray = svc.xray_gate.p_not_xray(svc._decode(data))
                g = svc.xray_gate
                xr = {"p_not_xray": p_not_xray, "threshold": g.threshold, "soft_threshold": g.soft_threshold}
                (d / "xray.json").write_text(json.dumps(xr, indent=2), encoding="utf-8")
            x = svc.preprocess(data)
            with torch.no_grad():
                logits = svc.cv_model(x).float().cpu().numpy()[0]
                probs = svc.probabilities(x)[0]
                raw = ""
                if svc.nlp is not None:
                    from mediscan.models.captioner import detokenize

                    dd = svc.nlp.decoding
                    words = svc.nlp.model.generate(
                        svc.preprocess_nlp(data),
                        svc.nlp.vocab,
                        method=dd.get("method", "greedy"),
                        beam_size=dd.get("beam_size", 3),
                        max_len=dd.get("max_len", 60),
                        sos_prefix=svc.nlp.sos_prefix,
                        no_repeat_ngram=dd.get("no_repeat_ngram", 3),
                    )[0]
                    raw = detokenize(words) if words else ""
            np.save(d / "preprocessed.npy", x.cpu().numpy().astype(np.float32))
            np.save(d / "logits.npy", logits.astype(np.float32))
            np.save(d / "probs.npy", np.asarray(probs, dtype=np.float32))
            (d / "raw_report.txt").write_text(raw, encoding="utf-8")
            cams = []
            for c in _cam_classes(probs):
                h = client.post(
                    "/api/heatmap", files={"file": (f"input.{ext}", data, f"image/{ext}")}, data={"disease_id": str(c)}
                )
                if h.status_code != 200:
                    raise RuntimeError(f"{gid}: /api/heatmap {c} -> {h.status_code}")
                (d / f"heatmap_{c}.jpg").write_bytes(h.content)
                with svc._lock:
                    cam = svc._cam(x, [c])[0]
                np.save(d / f"cam_{c}.npy", np.asarray(cam, dtype=np.float32))
                cams.append(c)
            items.append(
                {
                    "id": gid,
                    **meta,
                    "cam_classes": cams,
                    "input_md5": md5(d / f"input.{ext}"),
                    "n_detected": sum(p["is_detected"] for p in resp["predictions"]),
                    "unreliable": resp["unreliable"],
                    "p_not_xray": p_not_xray,
                }
            )
            log.info("golden %s: %d виявлено, unreliable=%s", gid, items[-1]["n_detected"], resp["unreliable"])

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo": git_commit(paths.root),
        "mediscan_version": __version__,
        "torch": torch.__version__,
        "device": str(svc.device),
        "settings": {k: v for k, v in settings.items() if k not in ("host", "port", "cors_origin_regex")},
        "health": svc.health(),
        "seed": seed,
        "items": items,
        "tolerances_suggested": {
            "preprocessed": "побітово (max |Δ| = 0) для numpy+OpenCV реалізації",
            "logits": "≤ 1e-4 (ONNX / TorchScript на CPU проти PyTorch)",
            "probs": "≤ 1e-5",
            "is_detected / level / global_report / removed_sentences / input_warnings": "точний збіг",
            "ood_score": "≤ 1e-4",
            "cam": "≤ 1e-3 (max), heatmap JPEG: візуально / PSNR",
        },
        "dua": "MIMIC-CXR: input.jpg, heatmap_*.jpg, cam_*.npy, preprocessed.npy: похідні знімків пацієнтів; "
        "тека лише локально (BE/.gitignore: /export/), не публікувати й не надсилати в зовнішні сервіси",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "README.md").write_text(
        "# Еталонні відповіді API (локально, MIMIC DUA, не комітити й не поширювати)\n\n"
        "Перегенерувати (з BE/): `mediscan export-golden --out export/golden` (CPU).\n"
        "Перевірити пакет проти еталону: `python scripts/bundle_smoke.py --bundle export/app_bundle "
        "--golden export/golden`.\n"
        "Формат файлів описано в `src/mediscan/export/golden.py`.\n",
        encoding="utf-8",
    )
    return {"out": str(out), "n": len(items), "device": str(svc.device), "items": items}
