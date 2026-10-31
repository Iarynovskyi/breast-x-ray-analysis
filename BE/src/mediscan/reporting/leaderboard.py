"""Леджер усіх ранів: <runs_root>/index.csv + leaderboard.png + leaderboard.html (розділ 5.4 плану).

best_val_macro рахувався кожним раном під час тренування; для ранів <= run_037 це val на частково
U-Ones мітках (label_regime = u_ones_contaminated), тож їх не можна напряму порівнювати з новими.
test_macro показується лише там, де ран сам його порахував (історично); нові рани — лише з --final.

Узагальнення (28.10): chexpert_val_macro / chexpert_rad_macro / domains_common_mean — з <run_dir>/domains.json
(mediscan eval-domains), robust_mean_drop — середнє падіння macro AUROC з <run_dir>/robustness.json
(mediscan robustness); chexpert_seen = модель бачила CheXpert train (тоді CheXpert — не повністю зовнішній домен).
Фінальну модель для застосунку обирають не лише за best_val_macro (див. README, «Вибір фінальної моделі»).
"""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path

import numpy as np

from mediscan.reporting.run_report import _b64, label_regime

FIELDS = [
    "run_id",
    "kind",
    "date",
    "arch",
    "img_size",
    "label_policy",
    "label_regime",
    "split_md5_val",
    "best_val_macro",
    "val_macro_consistent",
    "chexpert_val_macro",
    "chexpert_rad_macro",
    "domains_common_mean",
    "chexpert_seen",
    "robust_mean_drop",
    "best_epoch",
    "epochs",
    "test_macro",
    "duration",
    "weights_available",
    "report",
    "note",
]
FAMILIES = {
    "ConvNeXt": ("convnext",),
    "DenseNet / XRV": ("densenet", "xrv"),
    "ResNet / EfficientNet": ("resnet", "efficientnet"),
}


def _family(arch: str) -> str:
    a = (arch or "").lower()
    for fam, keys in FAMILIES.items():
        if any(k in a for k in keys):
            return fam
    return "Інше"


def collect_runs(runs_root: Path) -> list[dict]:
    rows = []
    from mediscan.models.registry import iter_run_dirs

    for d in sorted((Path(p) for p in iter_run_dirs(runs_root)), key=lambda p: p.name):
        mpath = d / "metrics.json"
        if not mpath.exists():
            continue
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        cv = m.get("cv_metrics") or {}
        va = cv.get("val_auroc") or []
        cfg = m.get("config") or {}
        md5 = (m.get("split_md5") or {}).get("strict_val.csv")
        if m.get("kind") == "ensemble":  # ансамбль: val з val_summary, без епох і власних ваг
            members = m.get("members") or []
            rows.append(
                {
                    "run_id": d.name,
                    "kind": "ensemble",
                    "date": m.get("run_date") or _mtime(d),
                    "arch": "ensemble: " + " + ".join(x["arch"] for x in members),
                    "img_size": m.get("img_size", 256),
                    "label_policy": "н/д",
                    "label_regime": label_regime(members[0]["run"]) if members else "unknown",
                    "split_md5_val": md5 or "",
                    "best_val_macro": round(float(m["val_summary"]["macro_auroc_14"]), 4),
                    "val_macro_consistent": _consistent(d, m, runs_root),
                    "best_epoch": "",
                    "epochs": "",
                    "test_macro": "",
                    "duration": "",
                    "weights_available": bool(members) and all(x.get("weights") for x in members),
                    "report": (d / "report.html").exists(),
                    "note": "члени: " + ", ".join(x["run"] for x in members),
                    **generalization_columns(d),
                }
            )
            continue
        rows.append(
            {
                "run_id": d.name,
                "kind": "single",
                "date": m.get("run_date") or _mtime(d),
                "arch": m.get("model_name") or (m.get("parameters") or {}).get("model"),
                "img_size": cfg.get("img_size", 256 if "xrv" not in str(m.get("model_name")) else 224),
                "label_policy": cfg.get("uncertain_labels", "н/д"),
                "label_regime": label_regime(d.name),
                "split_md5_val": md5 or "",
                "best_val_macro": round(float(max(va)), 4) if va else "",
                "val_macro_consistent": _consistent(d, m, runs_root),
                "best_epoch": int(np.argmax(va)) + 1 if va else "",
                "epochs": len(va),
                "test_macro": round(float(cv["final_test_auroc"]), 4) if cv.get("final_test_auroc") is not None else "",
                "duration": m.get("duration", ""),
                "weights_available": (d / "best.pth").exists(),
                "report": (d / "report.html").exists(),
                "note": "smoke" if m.get("smoke") else "",
                **generalization_columns(d),
            }
        )
    return rows


def generalization_columns(d: Path) -> dict:
    """Колонки узагальнення з domains.json і robustness.json рану ("" — ще не пораховано)."""
    from mediscan.evaluation.domains import load_domains
    from mediscan.evaluation.robustness import load_robustness

    out = dict.fromkeys(
        ("chexpert_val_macro", "chexpert_rad_macro", "domains_common_mean", "chexpert_seen", "robust_mean_drop"), ""
    )
    dom = load_domains(d)
    if dom:
        ds = dom.get("domains") or {}

        def mac(name):
            v = (ds.get(name) or {}).get("macro")
            return "" if v is None else round(float(v), 4)

        out["chexpert_val_macro"] = mac("chexpert_val")
        out["chexpert_rad_macro"] = mac("chexpert_valid_radiologist")
        common = [x.get("macro_common") for x in ds.values() if x.get("macro_common") is not None]
        out["domains_common_mean"] = round(float(np.mean(common)), 4) if common else ""
        out["chexpert_seen"] = bool(dom.get("chexpert_exposure"))
    rob = load_robustness(d)
    if rob and rob.get("mean_drop") is not None:
        out["robust_mean_drop"] = round(float(rob["mean_drop"]), 4)
    return out


def _consistent(d: Path, m: dict, runs_root: Path):
    """macro_14_consistent: metrics.json нового рану або runs/_rescore/<ран>.json (mediscan rescore)."""
    from mediscan.evaluation.rescore import load_rescore

    v = (m.get("val_summary") or {}).get("macro_auroc_14_consistent")
    if v is None:
        v = (load_rescore(d.name, runs_root) or {}).get("macro_14_consistent")
    return "" if v is None else round(float(v), 4)


def _mtime(d: Path) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(d.stat().st_mtime).date().isoformat()


def _num(run_id: str) -> int | None:
    m = re.search(r"run_(\d{3})", run_id)
    return int(m.group(1)) if m else None


def plot_leaderboard(rows: list[dict], out: Path) -> Path:
    from mediscan.reporting import style as S
    from mediscan.reporting.style import plt

    S.apply_style()
    colors = dict(zip(FAMILIES, (S.SERIES_1, S.SERIES_2, S.SERIES_3), strict=True))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for fam, color in colors.items():
        for regime, filled in (("u_ones_contaminated", False), ("restored", True)):
            pts = [
                (_num(r["run_id"]), r["best_val_macro"])
                for r in rows
                if _family(r["arch"]) == fam
                and r["label_regime"] == regime
                and r["best_val_macro"] != ""
                and _num(r["run_id"]) is not None
            ]
            if not pts:
                continue
            x, y = zip(*pts, strict=True)
            ax.scatter(
                x,
                y,
                s=46,
                color=color if filled else "none",
                edgecolor=color,
                linewidth=1.6,
                label=f"{fam} — {'відновлені мітки' if filled else 'частково U-Ones'}",
            )
    ax.set_xlabel("Номер рану")
    ax.set_ylabel("Best val macro AUROC (під час тренування)")
    ax.set_title("Історія ранів (заповнені = відновлені мітки, порожні = частково U-Ones; прямо не порівнювати)")
    ax.legend(fontsize=7.5, loc="lower right")
    return S.save(fig, out)


def build_leaderboard(runs_root: Path | None = None) -> dict[str, Path]:
    from mediscan.paths import get_paths

    runs_root = runs_root or get_paths().runs_root
    rows = collect_runs(runs_root)
    index = runs_root / "index.csv"
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    fig = plot_leaderboard(rows, runs_root / "leaderboard.png")
    head = "".join(f"<th>{html.escape(c)}</th>" for c in FIELDS)

    def _body(kind):
        return "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in FIELDS) + "</tr>"
            for r in rows
            if r["kind"] == kind
        )

    body = _body("single")
    ens_rows = _body("ensemble")
    ens_html = (
        f"""<h2>Ансамблі</h2><p>Середнє сирих логітів наявних ранів (mediscan ensemble), калібрування й пороги на val.
</p><div class="w"><table><thead><tr>{head}</tr></thead><tbody>{ens_rows}</tbody></table></div>"""
        if ens_rows
        else ""
    )
    page = f"""<!doctype html><html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Лідерборд ранів</title>
<style>:root{{color-scheme:light;--s:#fcfcfb;--s2:#f4f3f0;--b:#e4e3df;--t:#0b0b0b;--t2:#52514e}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{color-scheme:dark;--s:#1a1a19;--s2:#232321;
--b:#383835;--t:#f0efec;--t2:#c3c2b7}}}}
:root[data-theme="dark"]{{color-scheme:dark;--s:#1a1a19;--s2:#232321;--b:#383835;--t:#f0efec;--t2:#c3c2b7}}
body{{margin:0;background:var(--s);color:var(--t);font:14px/1.5 system-ui,sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:24px 16px}}img{{max-width:100%;background:#fcfcfb;border-radius:8px}}
.w{{overflow-x:auto;border:1px solid var(--b);border-radius:8px}}table{{border-collapse:collapse;width:100%;
font-size:12.5px;font-variant-numeric:tabular-nums}}th,td{{padding:5px 9px;border-bottom:1px solid var(--b);
white-space:nowrap}}th{{background:var(--s2);color:var(--t2);text-align:left}}p{{color:var(--t2)}}</style></head>
<body><main><h1>Лідерборд ранів</h1>
<p>Не публікувати (метрики похідні від MIMIC-CXR). best_val_macro для ранів ≤ run_037 пораховано на частково
U-Ones мітках — порівнювати лише в межах одного label_regime.</p>
<p>Узагальнення: chexpert_val_macro / chexpert_rad_macro — macro AUROC на CheXpert val (лейблер) і valid (радіологи,
лише класи з ≥ 10 позитивів і негативів); domains_common_mean — середнє macro по спільних класах трьох доменів;
chexpert_seen = True — модель бачила CheXpert train (той самий домен, не повністю зовнішній); robust_mean_drop —
середнє падіння macro AUROC на MIMIC val із синтетичними фото-спотвореннями (менше = стійкіше).</p>
<img src="{_b64(fig)}" alt="Історія ранів"><h2>Одиночні рани</h2><div class="w"><table><thead><tr>{head}</tr></thead>
<tbody>{body}</tbody></table></div>{ens_html}</main></body></html>"""
    out_html = runs_root / "leaderboard.html"
    out_html.write_text(page, encoding="utf-8")
    return {"index": index, "figure": fig, "html": out_html}
