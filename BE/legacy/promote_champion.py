"""
ЗАСТАРІЛО (шим до фази 6): те саме робить `mediscan promote RUN [...]`.

  python promote_champion.py --run run_041
  python promote_champion.py --run run_037 --from-weights weights/strict_curriculum_weights.pth \
         --arch convnextv2_tiny --val-auroc 0.7807 --test-auroc 0.782

--from-weights потрібен лише для старих ранів (до P0-1), у яких немає run_dir/best.pth:
файл КОПІЮЄТЬСЯ в run_dir/best.pth (оригінал не чіпаємо).
"""

import argparse
import sys

from mediscan.models.registry import promote_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Напр. run_037")
    ap.add_argument("--arch", help="Архітектура (за замовчуванням з metrics.json)")
    ap.add_argument("--from-weights", help="Скопіювати ці ваги в run_dir/best.pth (для старих ранів)")
    ap.add_argument("--val-auroc", type=float, help="Перевизначити val AUROC (напр. після переоцінки)")
    ap.add_argument("--test-auroc", type=float, help="Перевизначити test AUROC")
    ap.add_argument("--force", action="store_true", help="Промоутити навіть якщо val гірший за поточного")
    a = ap.parse_args()
    try:
        info = promote_run(a.run, arch=a.arch, from_weights=a.from_weights, val_auroc=a.val_auroc,
                           test_auroc=a.test_auroc, force=a.force)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        sys.exit(str(e))
    print(f"Чемпіон: {info['arch']} ({info['run']}) val {info['val_auroc']}")


if __name__ == "__main__":
    main()
