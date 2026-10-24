"""Леджер усіх ранів: <runs_root>/index.csv + leaderboard.png + leaderboard.html (розділ 5.4 плану).

best_val_macro рахувався кожним раном під час тренування; для ранів <= run_037 це val на частково
U-Ones мітках (label_regime = u_ones_contaminated), тож їх не можна напряму порівнювати з новими.
test_macro показується лише там, де ран сам його порахував (історично); нові рани — лише з --final.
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
    "date",
    "arch",
    "img_size",
    "label_policy",
    "label_regime",
    "split_md5_val",
    "best_val_macro",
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
        rows.append(
            {
                "run_id": d.name,
                "date": m.get("run_date") or _mtime(d),
                "arch": m.get("model_name") or (m.get("parameters") or {}).get("model"),
                "img_size": cfg.get("img_size", 256 if "xrv" not in str(m.get("model_name")) else 224),
                "label_policy": cfg.get("uncertain_labels", "н/д"),
                "label_regime": label_regime(d.name),
                "split_md5_val": md5 or "",
                "best_val_macro": round(float(max(va)), 4) if va else "",
                "best_epoch": int(np.argmax(va)) + 1 if va else "",
                "epochs": len(va),
                "test_macro": round(float(cv["final_test_auroc"]), 4) if cv.get("final_test_auroc") is not None else "",
                "duration": m.get("duration", ""),
                "weights_available": (d / "best.pth").exists(),
                "report": (d / "report.html").exists(),
                "note": "smoke" if m.get("smoke") else "",
            }
        )
    return rows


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
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in FIELDS) + "</tr>" for r in rows)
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
<img src="{_b64(fig)}" alt="Історія ранів"><div class="w"><table><thead><tr>{head}</tr></thead>
<tbody>{body}</tbody></table></div></main></body></html>"""
    out_html = runs_root / "leaderboard.html"
    out_html.write_text(page, encoding="utf-8")
    return {"index": index, "figure": fig, "html": out_html}
