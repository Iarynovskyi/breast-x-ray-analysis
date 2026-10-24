"""
Детальні метрики чемпіона (або вказаних ваг) по 14 класах:
AUROC / AUPRC / TP / FP / FN / чутливість / специфічність за порогами,
macro і weighted AUROC з маскою -1, 95% bootstrap CI (ресемплінг пацієнтів).

  python scripts_evaluation/evaluate_detailed_metrics.py --split val     # для розробки
  python scripts_evaluation/evaluate_detailed_metrics.py --split test    # ЛИШЕ фінальний звіт (правило 7)
"""
import os
import sys
import json
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix, average_precision_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from cv_model import MIMICModel  # noqa: E402
from main import (MIMICDataset, get_transforms, load_and_clean_labels,  # noqa: E402
                  masked_macro_weighted_auroc, bootstrap_auroc_ci)
from model_registry import load_champion, champion_thresholds, get_device  # noqa: E402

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
CORE_EXCLUDE = ('No Finding', 'Support Devices')


def _fmt_ci(ci):
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci and ci[0] is not None else "н/д"


def evaluate_detailed(split='test', model_name=None, weights_path=None, thresholds_path=None,
                      n_boot=1000, limit=None, out_path=None):
    device = get_device()

    champ = None
    if model_name is None or weights_path is None:
        champ = load_champion()
        model_name = model_name or champ['arch']
        weights_path = weights_path or os.path.join(project_root, champ['weights'])

    if thresholds_path:
        with open(thresholds_path, 'r', encoding='utf-8') as f:
            thresholds = json.load(f)
        thr_src = thresholds_path
    elif champ is not None and champion_thresholds(champ):
        thresholds = champion_thresholds(champ)
        thr_src = f"champion.json ({champ['run']})"
    else:
        print("⚠️ Порогів немає ні в champion.json, ні в --thresholds — беру 0.5 для всіх класів")
        thresholds, thr_src = {}, 'default 0.5'

    print(f"\n{'=' * 110}")
    print(f"🏥 ДЕТАЛЬНИЙ АУДИТ ПО 14 ПАТОЛОГІЯХ: {model_name.upper()} | спліт: {split} | пороги: {thr_src}")
    print(f"{'=' * 110}")
    if split == 'test':
        print("⚠️ Тест-сет — лише для фінальних звітів. Рішення (модель/пороги) приймаються на val.")

    csv_path = os.path.join(project_root, 'data', f'strict_{split}.csv')
    df = load_and_clean_labels(pd.read_csv(csv_path))
    if limit:
        df = df.head(limit).copy()
    is_xrv = (model_name == 'xrv_densenet121')
    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))
    num_workers = 2 if sys.platform == 'win32' else 4
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=num_workers)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True), strict=True)
    model.to(device).eval()

    print(f"Оцінюємо {len(df)} знімків ({df['subject_id'].nunique()} пацієнтів) з {csv_path}\n")
    labels_list, preds_list = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            labels_list.append(labels.numpy())
            preds_list.append(torch.sigmoid(outputs).float().cpu().numpy())
    y_all = np.vstack(labels_list)
    p_all = np.vstack(preds_list)

    macro, weighted, per_class = masked_macro_weighted_auroc(y_all, p_all, ALL_LABELS)
    macro12, weighted12, _ = masked_macro_weighted_auroc(y_all, p_all, ALL_LABELS, exclude=CORE_EXCLUDE)

    ci = None
    if n_boot and n_boot > 0:
        print(f"🔁 Bootstrap CI: {n_boot} ресемплів по пацієнтах...")
        ci = bootstrap_auroc_ci(y_all, p_all, ALL_LABELS, groups=df['subject_id'].values, n_boot=n_boot,
                                exclude_sets={'12': CORE_EXCLUDE})

    print(f"{'Патологія':<23} | {'AUROC':<6} | {'95% CI':<18} | {'AUPRC':<6} | {'Поріг':<6} | "
          f"{'Хворих':<6} | {'TP':>5} | {'FN':>5} | {'FP':>5} | {'Sens':>6} | {'Spec':>6}")
    print("-" * 125)

    detailed_results = []
    for i, disease in enumerate(ALL_LABELS):
        mask = (y_all[:, i] != -1)  # невизначені виключаємо
        y_true = y_all[mask, i].astype(int)
        y_prob = p_all[mask, i]
        thresh = float(thresholds.get(disease, 0.5))
        y_pred = (y_prob >= thresh).astype(int)
        n_pos = int(y_true.sum())
        n_neg = int(len(y_true) - n_pos)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = tp / n_pos * 100 if n_pos else 0.0
        spec = tn / n_neg * 100 if n_neg else 0.0
        auroc = per_class[disease]
        auprc = float(average_precision_score(y_true, y_prob)) if 0 < n_pos < len(y_true) else None
        cls_ci = ci['per_class'][disease] if ci else None

        ukr = UKR_LABELS.get(disease, disease)
        a_s = f"{auroc:.4f}" if auroc is not None else " н/д  "
        p_s = f"{auprc:.4f}" if auprc is not None else " н/д  "
        print(f"{ukr:<23} | {a_s} | {_fmt_ci(cls_ci):<18} | {p_s} | {thresh * 100:5.1f}% | {n_pos:>6} | "
              f"{tp:>5} | {fn:>5} | {fp:>5} | {sens:5.1f}% | {spec:5.1f}%")

        detailed_results.append({
            "disease_en": disease, "disease_uk": ukr,
            "auroc": None if auroc is None else round(auroc, 4),
            "auroc_ci95": None if not cls_ci or cls_ci[0] is None else [round(cls_ci[0], 4), round(cls_ci[1], 4)],
            "auprc": None if auprc is None else round(auprc, 4),
            "baseline_auprc": round(n_pos / max(len(y_true), 1), 4),
            "threshold": round(thresh, 4),
            "n_certain": int(len(y_true)), "n_uncertain_masked": int((~mask).sum()),
            "positives": n_pos, "true_positives": int(tp), "false_negatives": int(fn),
            "false_positives": int(fp), "true_negatives": int(tn),
            "sensitivity": round(float(sens), 2), "specificity": round(float(spec), 2),
        })

    print("-" * 125)
    summary = {
        "macro_auroc_14": round(macro, 4), "weighted_auroc_14": round(weighted, 4),
        "macro_auroc_12": round(macro12, 4), "weighted_auroc_12": round(weighted12, 4),
    }
    if ci:
        summary.update({
            "macro_auroc_14_ci95": [round(x, 4) for x in ci['macro']],
            "weighted_auroc_14_ci95": [round(x, 4) for x in ci['weighted']],
            "macro_auroc_12_ci95": [round(x, 4) for x in ci['macro_12']],
            "bootstrap": {"n_boot": ci['n_boot'], "n_patients": ci['n_patients'], "unit": "subject_id"},
        })
    print(f"Macro AUROC (14):    {macro:.4f}  {_fmt_ci(ci['macro']) if ci else ''}")
    print(f"Weighted AUROC (14): {weighted:.4f}  {_fmt_ci(ci['weighted']) if ci else ''}")
    print(f"Macro AUROC (12, без No Finding/Support Devices): {macro12:.4f}  {_fmt_ci(ci['macro_12']) if ci else ''}")

    result = {
        "model": model_name, "weights": os.path.relpath(weights_path, project_root).replace('\\', '/'),
        "run": champ['run'] if champ else None, "split": split, "n_images": int(len(df)),
        "thresholds_source": thr_src, "summary": summary, "per_class": detailed_results,
    }
    if out_path is None:
        out_dir = os.path.join(project_root, 'data', 'interesting', 'test_detailed_metrics')
        suffix = f"_limit{limit}" if limit else ""
        out_path = os.path.join(out_dir, f'{split}_detailed_metrics{suffix}.json')
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    print(f"\n💾 Збережено: {out_path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'test'], default='test')
    ap.add_argument('--model', default=None, help='Дефолт: чемпіон з weights/champion.json')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--thresholds', default=None, help='JSON з порогами (дефолт: з champion.json)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    evaluate_detailed(split=a.split, model_name=a.model, weights_path=a.weights, thresholds_path=a.thresholds,
                      n_boot=a.n_boot, limit=a.limit, out_path=a.out)
