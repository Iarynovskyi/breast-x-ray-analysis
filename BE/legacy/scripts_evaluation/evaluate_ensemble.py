import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from mediscan.paths import get_paths  # noqa: E402

_P = get_paths()  # фаза 5: дані/знімки/рани за новими шляхами


def registry_find_run_dir(run):
    from mediscan.models.registry import find_run_dir

    try:
        return find_run_dir(run)
    except (FileNotFoundError, ValueError):
        return str(_P.runs_root / run)  # неіснуючий ран -> відфільтрується як «немає best.pth»

from mediscan.models.classifier import MIMICModel
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms
from mediscan.data.labels import load_and_clean_labels
from mediscan.evaluation.metrics import masked_auroc_per_class

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def apply_clinical_hierarchy(probs: np.ndarray) -> np.ndarray:
    """
    Радіологічна ієрархія CheXpert:
    1) Lung Opacity є батьківським надкласом для паренхіматозних затемнень.
    2) Enlarged Cardiomediastinum анатомічно пов'язаний із Cardiomegaly.
    """
    p = probs.copy()
    idx = {name: i for i, name in enumerate(ALL_LABELS)}

    # Дочірні класи для Lung Opacity
    children_idx = [
        idx['Edema'], idx['Consolidation'], idx['Pneumonia'],
        idx['Atelectasis'], idx['Lung Lesion']
    ]
    max_child = np.max(p[:, children_idx], axis=1)
    p[:, idx['Lung Opacity']] = 0.70 * p[:, idx['Lung Opacity']] + 0.30 * max_child

    # Анатомічний зв'язок середостіння та серця
    p[:, idx['Enlarged Cardiomediastinum']] = (
        0.78 * p[:, idx['Enlarged Cardiomediastinum']] +
        0.22 * p[:, idx['Cardiomegaly']]
    )
    return p


def predict_with_tta(model, loader, device):
    """Інференс із Test-Time Augmentation (Оригінал + Горизонтальне віддзеркалення)"""
    preds_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits_orig = model(images)
            logits_flip = model(torch.flip(images, dims=[3]))
            probs = 0.5 * torch.sigmoid(logits_orig) + 0.5 * torch.sigmoid(logits_flip)
            preds_all.append(probs.cpu().numpy())
            labels_all.append(labels.numpy())
    return np.vstack(preds_all), np.vstack(labels_all)


def build_model_configs(extra_runs=()):
    """
    Моделі для ансамблю: чемпіон + рани з runs/[legacy/]<run>/best.pth.
    Беремо ЛИШЕ моделі, натреновані на поточному спліті (збіг md5 strict_*.csv),
    інакше їхні train-пацієнти можуть бути в нашому test (витік, P0-6).
    Тому старі weights/best_xrv_densenet121.pth (16.09, інший спліт) сюди не потрапляють.
    """
    from mediscan.models.registry import load_champion, split_hashes, run_split_md5
    current = split_hashes()
    champ = load_champion()
    configs = [(champ['arch'], os.path.join(project_root, champ['weights']), champ['arch'] == 'xrv_densenet121',
                champ['run'])]
    rejected = []
    for run in extra_runs:
        run_dir = registry_find_run_dir(run)
        w_path = os.path.join(run_dir, 'best.pth')
        mpath = os.path.join(run_dir, 'metrics.json')
        if not os.path.exists(w_path) or not os.path.exists(mpath):
            rejected.append((run, 'немає best.pth або metrics.json'))
            continue
        if run_split_md5(run_dir) != current:
            rejected.append((run, 'інший спліт (md5 не збігається) — можливий витік test'))
            continue
        with open(mpath, 'r', encoding='utf-8') as f:
            arch = json.load(f)['model_name']
        if run == champ['run']:
            continue
        configs.append((arch, w_path, arch == 'xrv_densenet121', run))
    for run, why in rejected:
        print(f"⛔ {run} не береться в ансамбль: {why}")
    return configs


def evaluate_super_ensemble(extra_runs=()):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 95)
    print("🏆 СУПЕР-АНСАМБЛЬ З ПО-КЛАСОВОЮ ОПТИМІЗАЦІЄЮ ВАГ, TTA ТА КЛІНІЧНОЮ ІЄРАРХІЄЮ")
    print("=" * 95)

    model_configs = build_model_configs(extra_runs)
    if len(model_configs) < 2:
        print("ℹ️ Для ансамблю потрібні ≥2 моделі на поточному спліті. Зараз є лише чемпіон "
              f"({model_configs[0][3]}). Додай рани: --runs run_0XX run_0YY")
        return None
    if len(model_configs) > 2:
        raise NotImplementedError("Підбір ваг на val поки реалізовано лише для 2 моделей")

    val_df = load_and_clean_labels(str(_P.split('strict_val.csv')))
    test_df = load_and_clean_labels(str(_P.split('strict_test.csv')))

    val_preds_list, test_preds_list = [], []
    y_val_true, y_test_true = None, None

    for model_name, w_path, is_xrv, run in model_configs:
        print(f"\n🔄 Завантаження {model_name} ({run}) + TTA інференс...")
        model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
        model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True), strict=True)
        model.to(device).eval()

        ds_val = MIMICDataset(val_df, image_dir=str(_P.images_root), transform=get_transforms(is_train=False, is_xrv=is_xrv))
        ds_test = MIMICDataset(test_df, image_dir=str(_P.images_root), transform=get_transforms(is_train=False, is_xrv=is_xrv))

        loader_val = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=2)
        loader_test = DataLoader(ds_test, batch_size=32, shuffle=False, num_workers=2)

        vp, y_val_true = predict_with_tta(model, loader_val, device)
        tp, y_test_true = predict_with_tta(model, loader_test, device)

        val_preds_list.append(vp)
        test_preds_list.append(tp)

    # 1. Підбір оптимальної ваги альфа для КОЖНОГО класу окремо на Val-сеті
    n_models = len(val_preds_list)
    optimal_weights = np.zeros((14, n_models))

    for c_idx, disease in enumerate(ALL_LABELS):
        mask = (y_val_true[:, c_idx] != -1)
        yt = y_val_true[mask, c_idx]

        best_auc = -1.0
        best_w = None
        # Сітка ваг з кроком 0.05
        for w0 in np.linspace(0, 1, 21):
            w = [w0, 1.0 - w0] if n_models == 2 else [1.0]
            blend_val = sum(w[m] * val_preds_list[m][mask, c_idx] for m in range(n_models))
            auc = roc_auc_score(yt, blend_val)
            if auc > best_auc:
                best_auc = auc
                best_w = w
        optimal_weights[c_idx] = best_w

    # 2. Формуємо фінальний прогноз на Test-сеті
    y_ens_test = np.zeros_like(test_preds_list[0])
    for c_idx in range(14):
        y_ens_test[:, c_idx] = sum(
            optimal_weights[c_idx, m] * test_preds_list[m][:, c_idx] for m in range(n_models)
        )

    # 3. Застосовуємо клінічну ієрархію CheXpert
    y_ens_hierarchical = apply_clinical_hierarchy(y_ens_test)

    auroc_m1 = masked_auroc_per_class(y_test_true, test_preds_list[0], ALL_LABELS)
    auroc_ens = masked_auroc_per_class(y_test_true, y_ens_hierarchical, ALL_LABELS)

    print("\n" + "=" * 95)
    print(f"{'Патологія':<26} | {'Базова модель (TTA)':<20} | {'Оптим. ваги':<14} | {'СУПЕР-АНСАМБЛЬ':<20}")
    print("-" * 95)

    for c_idx, disease in enumerate(ALL_LABELS):
        s1 = auroc_m1[disease]
        se = auroc_ens[disease]
        w_str = "/".join([f"{w:.2f}" for w in optimal_weights[c_idx]])
        diff = se - s1
        tag = f" (🟢 +{diff*100:.2f}%)" if diff > 0 else ""
        print(f"{disease:<26} | {s1:>14.4f}       | {w_str:<14} | {se:>10.4f}{tag}")

    mean_1 = np.mean(list(auroc_m1.values()))
    mean_e = np.mean(list(auroc_ens.values()))
    print("=" * 95)
    print(f"{'MACRO AUROC (СЕРЕДНІЙ)':<26} | {mean_1:>14.4f}       | {'':<14} | {mean_e:>10.4f} 🏆")
    print("=" * 95)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=[], help='Додаткові рани (runs/[legacy/]<run>/best.pth)')
    evaluate_super_ensemble(ap.parse_args().runs)