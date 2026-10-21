import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from cv_model import MIMICModel
from main import MIMICDataset, get_transforms, load_and_clean_labels
from sklearn.metrics import average_precision_score, roc_auc_score

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]

UKR_LABELS = {
    'Atelectasis': 'Ателектаз', 'Cardiomegaly': 'Кардіомегалія', 'Consolidation': 'Консолідація',
    'Edema': 'Набряк легень', 'Enlarged Cardiomediastinum': 'Розширення середост.',
    'Fracture': 'Перелом', 'Lung Lesion': 'Ураження легень', 'Lung Opacity': 'Затемнення в легенях',
    'No Finding': 'Без патологій', 'Pleural Effusion': 'Плевральний випіт',
    'Pleural Other': 'Інші плевральні', 'Pneumonia': 'Пневмонія',
    'Pneumothorax': 'Пневмоторакс', 'Support Devices': 'Медичні пристрої'
}


def evaluate_detailed(model_name='densenet121', weights_file='strict_curriculum_weights.pth'):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n{'=' * 110}")
    print(f"🏥 ДЕТАЛЬНИЙ КЛІНІЧНИЙ АУДИТ ПО ВСІХ 14 ПАТОЛОГІЯХ ({model_name.upper()})")
    print(f"{'=' * 110}")

    # 1. Завантажуємо Hold-out Test (10% чистих незнайомих фото)
    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = load_and_clean_labels(pd.read_csv(test_csv))
    is_xrv = (model_name == 'xrv_densenet121')
    test_dataset = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 2. Завантажуємо пороги
    thresh_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(thresh_path, 'r') as f:
        thresholds = json.load(f)

    # 3. Завантажуємо модель
    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', weights_file)
    missing, unexpected = model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True), strict=True)
    model.to(device).eval()

    print(f"Тестуємо на {len(test_df)} сліпих знімках з файлу: {test_csv}...\n")

    test_labels, test_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            test_labels.append(labels.numpy())
            test_preds.append(torch.sigmoid(outputs).cpu().numpy())

    test_labels = np.vstack(test_labels)
    test_preds = np.vstack(test_preds)

    # 4. Розрахунок статистики по кожному класу
    print(
        f"{'Патологія':<23} | {'AUROC':<7} | {'Поріг':<6} | {'Хворих':<7} | {'Знайшов (TP)':<13} | {'Пропустив (FN)':<14} | {'Хибна тривога (FP)':<18} | {'Чутливість':<10}")
    print("-" * 115)

    detailed_results = []
    auroc_list = []

    for i, disease in enumerate(ALL_LABELS):
        raw_labels = test_labels[:, i]
        mask = (raw_labels != -1)  # виключаємо невизначені, а не займаємо позицію 0.5
        y_true = raw_labels[mask]
        y_prob = test_preds[mask, i]
        thresh = thresholds.get(disease, 0.5)

        y_pred = (y_prob >= thresh).astype(int)
        total_positives = int(np.sum(y_true))

        if len(np.unique(y_true)) > 1:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sensitivity = (tp / total_positives * 100) if total_positives > 0 else 0.0
            auroc = roc_auc_score(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
            auroc_list.append(auroc)
        else:
            tn = fp = fn = tp = 0
            sensitivity = 0.0
            auroc = None
            auprc = None

        ukr_name = UKR_LABELS.get(disease, disease)
        auroc_str = f"{auroc:6.4f}" if auroc is not None else "  н/д "
        print(
            f"{ukr_name:<23} | {auroc_str} | {thresh * 100:4.1f}% | {total_positives:>6}  | {tp:>11}   | {fn:>13}   | {fp:>17}   | {sensitivity:8.1f}%")

        detailed_results.append({
            "disease_en": disease,
            "disease_uk": ukr_name,
            "auroc": round(float(auroc), 4) if auroc is not None else None,
            "auprc": round(float(auprc), 4) if auprc is not None else None,
            "baseline_auprc": round(float(total_positives / max(len(y_true), 1)), 4),
            "threshold": round(float(thresh), 4),
            "positives_in_test": total_positives,
            "true_positives": int(tp),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "sensitivity": round(float(sensitivity), 2)
        })

    mean_auroc = np.mean(auroc_list)
    weighted_auc = roc_auc_score(test_labels, test_preds, average='weighted')
    macro_auc = roc_auc_score(test_labels, test_preds, average='macro')

    print("-" * 115)
    print(f"{'СЕРЕДНІЙ ПОКАЗНИК (MACRO)':<23} | {mean_auroc:6.4f} |")
    print("=" * 115)

    print(f"Macro AUROC:    {macro_auc:.4f}")
    print(f"Weighted AUROC: {weighted_auc:.4f}")

    # Зберігаємо у красивий JSON для таблиці в дипломі
    out_dir = os.path.join(project_root, 'data', 'interesting', 'test_detailed_metrics')
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, 'test_detailed_metrics.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=4)
    print(f"\n💾 Детальні табличні дані збережено у: {out_json}")


if __name__ == "__main__":
    # За замовчуванням тестуємо нашу найкращу модель run_006
    evaluate_detailed(model_name='convnextv2_tiny', weights_file='strict_curriculum_weights.pth')