"""
Ручна реєстрація чемпіона з наявного рану.

  python promote_champion.py --run run_041
  python promote_champion.py --run run_037 --from-weights weights/strict_curriculum_weights.pth \
         --arch convnextv2_tiny --val-auroc 0.7807 --test-auroc 0.782

--from-weights потрібен лише для старих ранів (до P0-1), у яких немає run_dir/best.pth:
файл КОПІЮЄТЬСЯ в run_dir/best.pth (оригінал не чіпаємо).
"""
import os
import sys
import json
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_registry import PROJECT_ROOT, promote_to_champion, load_champion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='Напр. run_037')
    ap.add_argument('--arch', help='Архітектура (за замовчуванням з metrics.json)')
    ap.add_argument('--from-weights', help='Скопіювати ці ваги в run_dir/best.pth (для старих ранів)')
    ap.add_argument('--val-auroc', type=float, help='Перевизначити val AUROC (напр. після переоцінки)')
    ap.add_argument('--test-auroc', type=float, help='Перевизначити test AUROC')
    ap.add_argument('--force', action='store_true', help='Промоутити навіть якщо val гірший за поточного')
    args = ap.parse_args()

    run_dir = os.path.join(PROJECT_ROOT, 'data', 'experiments', args.run)
    if not os.path.isdir(run_dir):
        sys.exit(f'Немає папки {run_dir}')

    metrics = {}
    mpath = os.path.join(run_dir, 'metrics.json')
    if os.path.exists(mpath):
        with open(mpath, 'r', encoding='utf-8') as f:
            metrics = json.load(f)

    arch = args.arch or metrics.get('model_name')
    if not arch:
        sys.exit('Не вдалося визначити архітектуру: передай --arch')

    best = os.path.join(run_dir, 'best.pth')
    if args.from_weights:
        src = os.path.join(PROJECT_ROOT, args.from_weights) if not os.path.isabs(args.from_weights) else args.from_weights
        if os.path.exists(best):
            sys.exit(f'{best} уже існує — не перезаписую')
        shutil.copy2(src, best)
        print(f'📋 Скопійовано {src} -> {best}')

    cv = metrics.get('cv_metrics') or {}
    val = args.val_auroc if args.val_auroc is not None else (max(cv['val_auroc']) if cv.get('val_auroc') else None)
    test = args.test_auroc if args.test_auroc is not None else cv.get('final_test_auroc')
    if val is None:
        sys.exit('Немає val AUROC: передай --val-auroc')

    try:
        cur = load_champion()
        if not args.force and cur.get('val_auroc') is not None and val <= cur['val_auroc']:
            sys.exit(f"Поточний чемпіон {cur['arch']} ({cur['run']}) має val {cur['val_auroc']} >= {val}. "
                     f"Додай --force, якщо все одно треба.")
    except FileNotFoundError:
        pass

    thr_path = os.path.join(run_dir, 'thresholds.json')
    thresholds = None
    if os.path.exists(thr_path):
        with open(thr_path, 'r', encoding='utf-8') as f:
            thresholds = json.load(f)
    else:
        print('⚠️ У рані немає thresholds.json — запусти scripts_evaluation/find_thresholds.py --champion')

    img_size = (metrics.get('config') or {}).get('img_size', 256)
    promote_to_champion(run_dir, arch, val, test, img_size=img_size, thresholds=thresholds)


if __name__ == '__main__':
    main()
