import os
import sys
import torch
import numpy as np
import json
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, precision_recall_curve

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from mediscan.paths import get_paths  # noqa: E402

_P = get_paths()  # фаза 5: дані/знімки/рани за новими шляхами

from mediscan.data.dataset import MIMICDataset

from mediscan.data.transforms import get_transforms

from mediscan.data.labels import load_and_clean_labels

from mediscan.evaluation.metrics import masked_auroc_per_class
from mediscan.models.classifier import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def find_optimal_thresholds(model_name, weights_path, out_path, limit=None):
    """
    Пороги за Youden (No Finding: F0.5, >=0.35) на strict_val для конкретних ваг.
    Пише out_path (зазвичай run_dir/thresholds.json). Спільний data/optimal_thresholds.json
    більше не перезаписується. Повертає (thresholds, val_macro_auroc).
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[2/4] ⚖️ КАЛІБРУВАННЯ ПОРОГІВ (Youden's J) ДЛЯ {model_name.upper()} <- {weights_path}")

    csv_path = str(_P.split('strict_val.csv'))
    df = pd.read_csv(csv_path)
    existing = df['jpg_path'].apply(lambda x: _P.image_path(x).exists())
    df = load_and_clean_labels(df[existing].copy())
    if limit:
        df = df.head(limit).copy()

    is_xrv = (model_name == 'xrv_densenet121')
    dataset = MIMICDataset(df, image_dir=str(_P.images_root), transform=get_transforms(is_train=False, is_xrv=is_xrv))
    num_workers = 2 if sys.platform == 'win32' else 4
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=num_workers)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True), strict=True)
    model.to(device).eval()

    print(f"Збираємо передбачення для {len(df)} фотографій валідації...")
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_labels.append(labels.numpy())
            all_preds.append(torch.sigmoid(outputs).cpu().numpy())

    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)

    # Логіка Youden (No Finding: F0.5, >=0.35) перенесена в mediscan.evaluation.thresholds без змін
    # (перевірено на синтетиці: результати ідентичні старому циклу).
    from mediscan.evaluation.thresholds import compute_thresholds

    optimal_thresholds = compute_thresholds(all_labels, all_preds, ALL_LABELS, method="youden")
    print("\n--- Розраховані чесні пороги ---")
    for disease, best_thresh in optimal_thresholds.items():
        tag = " [Клінічний захист >= 35%]" if disease == 'No Finding' else ""
        print(f" {disease:<28}: Поріг = {best_thresh * 100:>4.1f}%{tag}")

    per_class = masked_auroc_per_class(all_labels, all_preds, ALL_LABELS)
    scores = [v for v in per_class.values() if v is not None]
    val_auroc = float(np.mean(scores)) if scores else float('nan')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(optimal_thresholds, f, indent=4)

    print(f"\n✅ Пороги збережено у {out_path} (val macro AUROC = {val_auroc:.4f})")
    return optimal_thresholds, val_auroc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Пороги на val: або для чемпіона (--champion), або для довільних ваг")
    ap.add_argument('--champion', action='store_true',
                    help="Порахувати для чемпіона: пише <run_dir>/thresholds.json і оновлює models/champion.json")
    ap.add_argument('--model')
    ap.add_argument('--weights')
    ap.add_argument('--out')
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    if a.champion:
        from mediscan.models.registry import load_champion, update_champion
        champ = load_champion()
        run_dir = os.path.join(project_root, champ['run_dir'])
        out = os.path.join(run_dir, 'thresholds.json')
        if a.limit:
            ap.error("--limit з --champion не дозволено (пороги чемпіона рахуються на повному val)")
        thr, val_auroc = find_optimal_thresholds(champ['arch'], os.path.join(project_root, champ['weights']), out)
        update_champion(thresholds=thr, thresholds_file=os.path.relpath(out, project_root).replace('\\', '/'),
                        thresholds_method="Youden J на strict_val (No Finding: F0.5, >=0.35), відновлені мітки",
                        val_auroc_recomputed=round(val_auroc, 4))
        print(f"🏆 champion.json оновлено порогами з {out}")
    else:
        if not (a.model and a.weights and a.out):
            ap.error("потрібні --model, --weights і --out (або --champion)")
        find_optimal_thresholds(a.model, a.weights, a.out, limit=a.limit)