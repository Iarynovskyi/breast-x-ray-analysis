import os
import sys
import pandas as pd
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main_legacy import preprocess_labels

ALL_LABELS = [
    'No Finding', 'Support Devices', 'Pleural Effusion', 'Atelectasis',
    'Lung Opacity', 'Cardiomegaly', 'Edema', 'Pneumonia',
    'Enlarged Cardiomediastinum', 'Consolidation', 'Pneumothorax',
    'Lung Lesion', 'Fracture', 'Pleural Other'
]

def check_distributions():
    print("=" * 95)
    print("🔬 АУДИТ РОЗПОДІЛУ ПАТОЛОГІЙ ДО ТА ПІСЛЯ РОЗПОДІЛУ (80% / 10% / 10%)")
    print("=" * 95)

    data_dir = os.path.join(project_root, 'data')

    # 1. Завантажуємо загальну базу
    base_csv = os.path.join(data_dir, 'mini_metadata_labels_final.csv')
    df_all = pd.read_csv(base_csv)
    existing = df_all['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df_all = preprocess_labels(df_all[existing].copy())

    # 2. Завантажуємо наші спліти
    train_csv = os.path.join(data_dir, 'strict_train.csv')
    val_csv = os.path.join(data_dir, 'strict_val.csv')
    test_csv = os.path.join(data_dir, 'strict_test.csv')

    if not (os.path.exists(train_csv) and os.path.exists(val_csv) and os.path.exists(test_csv)):
        print("❌ Файли strict_train/val/test не знайдено в папці data/!")
        return

    df_train = preprocess_labels(pd.read_csv(train_csv))
    df_val = preprocess_labels(pd.read_csv(val_csv))
    df_test = preprocess_labels(pd.read_csv(test_csv))

    total_all = len(df_all)
    total_train = len(df_train)
    total_val = len(df_val)
    total_test = len(df_test)

    print(f"\nЗагальна кількість фото:")
    print(f"• Початкова база:  {total_all} фото (100%)")
    print(f"• Навчання (Train): {total_train} фото ({total_train/total_all*100:.1f}%)")
    print(f"• Валідація (Val):  {total_val} фото ({total_val/total_all*100:.1f}%)")
    print(f"• Контроль (Test):  {total_test} фото ({total_test/total_all*100:.1f}%)")

    print("\n" + "=" * 95)
    print(f"{'Патологія':<26} | {'ВСЯ БАЗА (2733)':<15} | {'TRAIN (80%)':<15} | {'VAL (10%)':<15} | {'TEST (10%)':<15}")
    print("-" * 95)

    discrepancies = []

    for disease in ALL_LABELS:
        c_all = int(df_all[disease].sum())
        p_all = (c_all / total_all) * 100

        c_tr = int(df_train[disease].sum())
        p_tr = (c_tr / total_train) * 100

        c_val = int(df_val[disease].sum())
        p_val = (c_val / total_val) * 100

        c_ts = int(df_test[disease].sum())
        p_ts = (c_ts / total_test) * 100

        # Перевірка на перекіс між Val та Test більше ніж на 5%
        diff = abs(p_val - p_ts)
        flag = " ⚠️ ПЕРЕКІС" if diff > 5.0 else ""

        str_all = f"{c_all:>4} ({p_all:4.1f}%)"
        str_tr  = f"{c_tr:>4} ({p_tr:4.1f}%)"
        str_val = f"{c_val:>3} ({p_val:4.1f}%)"
        str_ts  = f"{c_ts:>3} ({p_ts:4.1f}%)"

        print(f"{disease:<26} | {str_all:<15} | {str_tr:<15} | {str_val:<15} | {str_ts:<15}{flag}")

    print("=" * 95 + "\n")

if __name__ == "__main__":
    check_distributions()