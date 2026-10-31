"""Тест стійкості до «фото з телефона»: `mediscan robustness --run X` (ран або ансамбль ens_*).

MIMIC val (strict_val.csv) з синтетичними спотвореннями (data/photo_aug.py), кожне ОКРЕМО на 2–3 рівнях сили.
Спотворення застосовується до знімка з диска ДО звичайного eval-препроцесингу моделі (LongestMaxSize + Pad +
CLAHE + Normalize) — так само, як фото користувача потрапляє в застосунок. Випадкові параметри (кут, напрям)
детерміновані для (знімок, спотворення, рівень), тож усі моделі й члени ансамблю бачать ідентичні картинки.

Результат: <run_dir>/robustness.json і таблиця — macro AUROC (14 класів) чистого val і кожного спотворення,
падіння Δ = чистий − спотворений з парним bootstrap 95% CI по пацієнтах, середнє падіння (по всіх налаштуваннях
і по сімействах). Головне число для вибору моделі — `mean_drop` (середнє падіння macro AUROC).

Перевірка CLAHE (`clahe_check`): CLAHE в eval вирівнює локальний контраст і може «з'їдати» фотометричні
спотворення (гамма, яскравість/контраст). Це чесна частина системи (застосунок теж робить CLAHE), але щоб
бачити, що тест не порожній, для вибірки знімків рахуємо, яка частка зміни входу моделі лишається після
CLAHE: ratio = mean|Δ входу з CLAHE| / mean|Δ входу без CLAHE|. ratio ≈ 0 — CLAHE маскує спотворення
повністю, ≈ 1 — не маскує.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
CLEAN = "clean"


def settings(only: list[str] | None = None) -> list[tuple[str, float]]:
    from mediscan.data.photo_aug import ROBUSTNESS_LEVELS

    names = list(ROBUSTNESS_LEVELS) if not only else list(only)
    for n in names:
        if n not in ROBUSTNESS_LEVELS:
            raise ValueError(f"невідоме спотворення {n!r}; доступні {sorted(ROBUSTNESS_LEVELS)}")
    return [(n, float(lv)) for n in names for lv in ROBUSTNESS_LEVELS[n]]


def setting_key(name: str, level: float) -> str:
    return CLEAN if name == CLEAN else f"{name}@{level:g}"


class Distorter:
    """pre(rgb, idx) для FrameDataset: детерміноване спотворення (picklable для DataLoader на Windows)."""

    def __init__(self, name: str, level: float, seed: int = 0):
        self.name, self.level, self.seed = name, float(level), int(seed)

    def __call__(self, rgb, idx):
        from mediscan.data.photo_aug import apply_distortion, seeded_rng

        return apply_distortion(rgb, self.name, self.level, seeded_rng(idx, self.name, self.level, self.seed))


# ---------------------------------------------------------------- логіти членів (кеш)
def member_robustness_logits(
    member,
    df,
    csv: Path,
    todo: list[tuple[str, float]],
    device,
    cache: bool,
    batch_size: int,
    num_workers: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """{setting_key: логіти [N,14]} для clean і кожного спотворення; кеш — <run_dir>/robustness_val.npz."""
    from mediscan.evaluation.targets import FrameDataset, infer_logits, load_member_model
    from mediscan.utils.hashing import file_md5

    path = member.run_dir / "robustness_val.npz"
    base = {
        "weights_md5": member.weights_md5,
        "preprocess": member.spec.to_dict(),
        "csv_md5": file_md5(csv),
        "n": len(df),
        "seed": seed,
        "distortions_version": 1,
    }
    have: dict[str, np.ndarray] = {}
    if cache and path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                if all(meta.get(k) == v for k, v in base.items()):
                    have = {k[3:]: z[k].astype(np.float64) for k in z.files if k.startswith("z__")}
        except Exception as e:  # битий кеш — перерахувати
            log.warning("%s: кеш не прочитано (%s)", path, e)
    need = [(n, lv) for n, lv in [(CLEAN, 0.0), *todo] if setting_key(n, lv) not in have]
    if need:
        model = load_member_model(member, device)
        for i, (n, lv) in enumerate(need, 1):
            key = setting_key(n, lv)
            log.info("%s: %s (%d/%d) на %s", member.run, key, i, len(need), device)
            pre = None if n == CLEAN else Distorter(n, lv, seed)
            have[key] = infer_logits(model, FrameDataset(df, "", member.spec, pre), device, batch_size, num_workers)
            if cache:  # пишемо після кожного налаштування: перерваний прогін не втрачає зроблене
                np.savez_compressed(
                    path,
                    meta=np.array(json.dumps({**base, "run": member.run}, ensure_ascii=False)),
                    **{f"z__{k}": v.astype(np.float32) for k, v in have.items()},
                )
    return have


# ---------------------------------------------------------------- перевірка CLAHE
def clahe_check(df, spec, todo: list[tuple[str, float]], n: int = 128, seed: int = 0) -> dict[str, dict[str, float]]:
    """Яка частка зміни входу моделі від спотворення лишається після eval-CLAHE (на n знімках, CPU)."""
    import albumentations as A
    import cv2

    from mediscan.data.photo_aug import apply_distortion, seeded_rng
    from mediscan.data.preprocess import eval_transform

    with_clahe = eval_transform(spec)
    no_clahe = A.Compose([t for t in with_clahe.transforms if not isinstance(t, A.CLAHE)])  # той самий, без CLAHE
    rows = df.head(n)
    imgs = []
    for _, r in rows.iterrows():
        im = cv2.imread(str(Path(r["_images_root"]) / r["jpg_path"]))
        if im is not None:
            imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    out = {}
    for name, lv in todo:
        dw, dn = [], []
        for i, rgb in enumerate(imgs):
            dist = apply_distortion(rgb, name, lv, seeded_rng(i, name, lv, seed))
            a, b = with_clahe(image=rgb)["image"], with_clahe(image=dist)["image"]
            c, d = no_clahe(image=rgb)["image"], no_clahe(image=dist)["image"]
            dw.append(float((a - b).abs().mean()))
            dn.append(float((c - d).abs().mean()))
        mw, mn = float(np.mean(dw)), float(np.mean(dn))
        out[setting_key(name, lv)] = {"delta_with_clahe": mw, "delta_without_clahe": mn, "ratio": mw / max(mn, 1e-9)}
    return out


# ---------------------------------------------------------------- головна функція
def run_robustness(
    run: str,
    only: list[str] | None = None,
    device=None,
    n_boot: int = 200,
    limit: int | None = None,
    batch_size: int = 64,
    num_workers: int = 4,
    seed: int = 0,
    clahe_n: int = 128,
    out_dir: Path | None = None,
) -> tuple[Path, dict]:
    from mediscan.evaluation.domains import domain_frame
    from mediscan.evaluation.metrics import masked_macro_weighted_auroc, paired_bootstrap_delta
    from mediscan.evaluation.targets import ensemble_logits, resolve_target
    from mediscan.paths import get_paths
    from mediscan.utils.device import get_device

    paths = get_paths()
    device = device or get_device()
    target = resolve_target(run)
    todo = settings(only)
    cache = not limit and not only
    if out_dir is None:
        out_dir = target.run_dir if cache else paths.runs_root / "_smoke" / f"robustness_{target.name}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, csv = domain_frame(paths, "mimic_val", limit)
    per_member = [
        member_robustness_logits(m, df, csv, todo, device, cache, batch_size, num_workers, seed) for m in target.members
    ]
    keys = [CLEAN] + [setting_key(n, lv) for n, lv in todo]
    z = {k: ensemble_logits([pm[k] for pm in per_member]) for k in keys}
    y = df[list(LABELS)].to_numpy(dtype=np.float32)
    groups = df["subject_id"].astype(str).to_numpy()
    clean_macro, _, clean_pc = masked_macro_weighted_auroc(y, z[CLEAN], list(LABELS))
    rows: dict[str, Any] = {}
    for n, lv in todo:
        k = setting_key(n, lv)
        macro, _, pc = masked_macro_weighted_auroc(y, z[k], list(LABELS))
        row = {
            "distortion": n,
            "level": lv,
            "macro": macro,
            "drop": clean_macro - macro,
            "per_class": pc,
            "per_class_drop": {
                c: (clean_pc[c] - pc[c]) if pc[c] is not None and clean_pc[c] is not None else None for c in LABELS
            },
        }
        if n_boot:
            b = paired_bootstrap_delta(y, z[CLEAN], z[k], list(LABELS), groups, n_boot=n_boot, seed=42)
            row["drop_ci"] = list(b["macro_14"]["ci"])
        rows[k] = row
    fam: dict[str, list[float]] = {}
    for r in rows.values():
        fam.setdefault(r["distortion"], []).append(r["drop"])
    worst = max(rows, key=lambda k: rows[k]["drop"]) if rows else None
    res = {
        "run": target.name,
        "kind": target.kind,
        "members": [m.run for m in target.members],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "limit": limit,
        "n_images": len(df),
        "seed": seed,
        "clean_macro": clean_macro,
        "clean_per_class": clean_pc,
        "settings": rows,
        "mean_drop": float(np.mean([r["drop"] for r in rows.values()])) if rows else None,
        "family_mean_drop": {k: float(np.mean(v)) for k, v in fam.items()},
        "worst": {"setting": worst, "drop": rows[worst]["drop"]} if worst else None,
        "note": "синтетичні спотворення (data/photo_aug.py) ≠ справжні фото екрана/плівки; MIMIC val, 14 класів",
    }
    if clahe_n:
        res["clahe_check"] = clahe_check(df, target.members[0].spec, todo, n=clahe_n, seed=seed)
    out = out_dir / "robustness.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return out, res


def format_robustness(res: dict) -> str:
    lines = [
        f"Ран: {res['run']} ({res['kind']}), MIMIC val {res['n_images']} знімків",
        f"Чистий val: macro-14 {res['clean_macro']:.4f}",
        "",
    ]
    head = f"{'спотворення':<28}{'macro':>8}{'Δ падіння':>11}  {'95% CI':<20}{'CLAHE ratio':>12}"
    lines += [head, "-" * len(head)]
    cc = res.get("clahe_check") or {}
    for k, r in res["settings"].items():
        ci = r.get("drop_ci")
        ci_s = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci and ci[0] is not None else ""
        ratio = cc.get(k, {}).get("ratio")
        lines.append(
            f"{k:<28}{r['macro']:>8.4f}{r['drop']:>+11.4f}  {ci_s:<20}{'' if ratio is None else f'{ratio:.2f}':>12}"
        )
    lines += ["-" * len(head), f"Середнє падіння (усі налаштування): {res['mean_drop']:+.4f}"]
    for f, v in sorted(res["family_mean_drop"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {f:<24}{v:+.4f}")
    if res.get("worst"):
        lines.append(f"Найгірше: {res['worst']['setting']} ({res['worst']['drop']:+.4f})")
    lines.append(
        "Δ = чистий − спотворений (додатне = гірше). CLAHE ratio: частка зміни входу, що лишається після CLAHE "
        "(≈0 — CLAHE маскує спотворення, ≈1 — ні)."
    )
    return "\n".join(lines)


def load_robustness(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "robustness.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return None if d.get("limit") else d
