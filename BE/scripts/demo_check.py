"""Прогнати всі знімки з data/interim/demo_val/ через запущений API і порівняти з правильними відповідями.

Спершу: `mediscan serve` (в окремому вікні) і `python scripts/demo_samples.py --n 10`.
Запуск з теки BE:  python scripts/demo_check.py  [--url http://127.0.0.1:8000]

Для кожного знімка друкує: що знайшла модель, що є насправді, влучання / промахи / хибні тривоги
(мітки -1 «невизначено» не рахуються), звіт моделі і звіт радіолога. Підсумок пише в demo_val/check.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

BE = Path(__file__).resolve().parents[1]
DEMO = BE / "data" / "interim" / "demo_val"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--dir", default=str(DEMO))
    args = ap.parse_args()
    demo = Path(args.dir)
    truth = pd.read_csv(demo / "truth.csv")
    rows, tot = [], {"tp": 0, "fn": 0, "fp": 0, "tn": 0}

    for _, t in truth.iterrows():
        with open(demo / t["file"], "rb") as f:
            r = requests.post(f"{args.url}/api/analyze", files={"file": (t["file"], f, "image/jpeg")}, timeout=120)
        r.raise_for_status()
        res = r.json()
        found = {p["name_en"]: p for p in res["predictions"]}
        tp, fn, fp = [], [], []
        for name, p in found.items():
            y = t.get(name)
            if pd.isna(y) or y == -1:
                continue  # невизначено / не згадано як позитив -> 0 у мітках; -1 не рахуємо
            if y == 1 and p["is_detected"]:
                tp.append(name)
            elif y == 1:
                fn.append(f"{name} ({p['probability']:.2f}<{p['threshold']:.2f})")
            elif p["is_detected"]:
                fp.append(f"{name} ({p['probability']:.2f}>{p['threshold']:.2f})")
            else:
                tot["tn"] += 1
        tot["tp"] += len(tp); tot["fn"] += len(fn); tot["fp"] += len(fp)

        print("=" * 100)
        print(f"{t['file']}  ({t['view']})   warnings: {res.get('input_warnings')}  ood: {res.get('ood_score')}")
        print(f"  ЛІКАР:        {t['positives']}" + (f"   | невизначені: {t['uncertain']}" if isinstance(t['uncertain'], str) and t['uncertain'] else ""))
        print(f"  ✅ знайшла:   {', '.join(tp) or '—'}")
        print(f"  ❌ пропустила: {', '.join(fn) or '—'}")
        print(f"  ⚠ зайве:      {', '.join(fp) or '—'}")
        print(f"  Звіт моделі:  {res.get('global_report', '').replace(chr(10), ' ')}")
        ref = " ".join(str(x) for x in (t.get("findings"), t.get("impression")) if isinstance(x, str))
        print(f"  Звіт лікаря:  {ref[:400]}")
        rows.append({"file": t["file"], "doctor": t["positives"], "hit": ", ".join(tp), "missed": ", ".join(fn),
                     "false_alarm": ", ".join(fp), "model_report": res.get("global_report", ""), "doctor_report": ref,
                     "raw": json.dumps(res, ensure_ascii=False)})

    pd.DataFrame(rows).to_csv(demo / "check.csv", index=False, encoding="utf-8-sig")
    sens = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    spec = tot["tn"] / max(tot["tn"] + tot["fp"], 1)
    print("=" * 100)
    print(f"Разом по {len(rows)} знімках: влучань {tot['tp']}, промахів {tot['fn']}, хибних тривог {tot['fp']} | "
          f"чутливість {sens:.2f}, специфічність {spec:.2f} (на 10 знімках це лише ілюстрація, не оцінка)")
    print(f"Таблиця: {demo / 'check.csv'}")


if __name__ == "__main__":
    main()
