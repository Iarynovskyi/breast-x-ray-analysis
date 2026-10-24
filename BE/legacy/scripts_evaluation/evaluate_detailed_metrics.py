"""ЗАСТАРІЛО (шим до фази 6): те саме робить `mediscan eval --split val` (mediscan.evaluation.detailed).

  python scripts_evaluation/evaluate_detailed_metrics.py --split val
  python scripts_evaluation/evaluate_detailed_metrics.py --split test --final   # лише фінальний звіт (правило 7)
"""

import argparse

from mediscan.evaluation.detailed import evaluate_detailed
from mediscan.utils.logging import setup_logging

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_logging()
    evaluate_detailed(split=a.split, model_name=a.model, weights_path=a.weights, thresholds_path=a.thresholds,
                      n_boot=a.n_boot, limit=a.limit, out_path=a.out, final=a.final)
