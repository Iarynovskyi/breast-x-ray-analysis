"""Збір даних для ранкового звіту 29.10 (CPU, без інференсу): кандидати, домени, стійкість, compare проти run_055.

    python -X utf8 scripts/night/2026-10-29_collect_report.py  -> logs/night_20261028_report_data.json + таблиці в stdout
Потребує, щоб нічна черга вже порахувала domains.json / robustness.json (mediscan eval-domains / robustness).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BE / "src"))

from mediscan.evaluation.compare import compare_runs  # noqa: E402
from mediscan.evaluation.domains import load_domains  # noqa: E402
from mediscan.evaluation.rescore import load_rescore  # noqa: E402
from mediscan.evaluation.robustness import load_robustness  # noqa: E402
from mediscan.models.registry import find_run_dir  # noqa: E402

STATE = BE / "logs" / "night_20261028_state.json"
BASE = "run_055"


def val_block(run_dir: Path) -> dict:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")) if (run_dir / "metrics.json").exists() else {}
    vs = m.get("val_summary") or {}
    out = {
        "macro_14": vs.get("macro_auroc_14"),
        "macro_14_ci": vs.get("ci_macro_14"),
        "macro_12": vs.get("macro_auroc_12"),
        "consistent": vs.get("macro_auroc_14_consistent"),
        "duration": m.get("duration"),
        "val_source": ((m.get("config") or {}).get("val_source")),
    }
    if out["consistent"] is None:
        r = load_rescore(run_dir.name, BE / "runs") or {}
        out["consistent"] = r.get("macro_14_consistent")
    cv = m.get("cv_metrics") or {}
    va = cv.get("val_auroc") or []
    if va:
        out["best_epoch"] = int(max(range(len(va)), key=lambda i: va[i])) + 1
        out["epochs"] = len(va)
    return out


def main() -> None:
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"steps": {}}
    cands = ["run_055", "ens_004"]
    for s in ("v2t_pre", "v2t_ft", "mixed_ft054", "photoaug"):
        r = (st["steps"].get(s) or {}).get("run")
        if r:
            cands.append(r)
    out = {"state": st, "candidates": {}}
    for c in cands:
        d = Path(find_run_dir(c))
        dom = load_domains(d) or {}
        rob = load_robustness(d) or {}
        rec = {
            "run": d.name,
            "val": val_block(d),
            "domains": {
                k: {
                    "macro": v.get("macro"),
                    "macro_ci": v.get("macro_ci"),
                    "macro_common": v.get("macro_common"),
                    "macro_common_ci": v.get("macro_common_ci"),
                    "n_classes": len(v.get("valid_classes") or []),
                    "per_class": {n: x.get("auroc") for n, x in (v.get("per_class") or {}).items()},
                }
                for k, v in (dom.get("domains") or {}).items()
            },
            "common_classes": dom.get("common_classes"),
            "chexpert_exposure": dom.get("chexpert_exposure"),
            "robustness": {
                "clean_macro": rob.get("clean_macro"),
                "mean_drop": rob.get("mean_drop"),
                "family_mean_drop": rob.get("family_mean_drop"),
                "worst": rob.get("worst"),
                "clahe_check": rob.get("clahe_check"),
                "settings": {k: {"macro": v["macro"], "drop": v["drop"], "drop_ci": v.get("drop_ci")}
                             for k, v in (rob.get("settings") or {}).items()},
            },
        }
        if c != BASE:
            try:
                res = compare_runs(c, BASE, n_boot=2000)
                rec["compare_vs_055"] = {
                    "macro_14": res["macro_14"],
                    "macro_12": res["macro_12"],
                    "consistent": (res.get("consistent") or {}).get("macro_14"),
                    "generalization": res.get("generalization"),
                    "per_class": {n: {"delta": b["delta"], "ci": b["ci"]} for n, b in res["per_class"].items()},
                }
            except Exception as e:  # претрейн (val = CheXpert) не порівнюється на MIMIC val
                rec["compare_vs_055"] = {"error": str(e)}
        out["candidates"][c] = rec
        print(c, json.dumps({k: rec[k] for k in ("val",)}, ensure_ascii=False))
    dst = BE / "logs" / "night_20261028_report_data.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("->", dst)


if __name__ == "__main__":
    main()
