import os
import sys
import pandas as pd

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


def audit_global_database():
    print("\n" + "=" * 85)
    print("🌍 ГЛОБАЛЬНИЙ АУДИТ БАЗИ ДАНИХ MIMIC-CXR (377 000 ЗНІМКІВ)")
    print("=" * 85)

    data_dir = os.path.join(project_root, 'data')
    meta_path = os.path.join(data_dir, 'mimic-cxr-2.0.0-metadata.csv.gz')
    chex_path = os.path.join(data_dir, 'mimic-cxr-2.0.0-chexpert.csv.gz')

    print("Зчитування глобальних архівів MIT...")
    meta = pd.read_csv(meta_path)
    chex = pd.read_csv(chex_path)

    # Зливаємо і залишаємо тільки фронтальні знімки (PA та AP)
    df_global = pd.merge(meta, chex, on=['subject_id', 'study_id'], how='inner')
    df_global = df_global[df_global['ViewPosition'].isin(['PA', 'AP'])].copy()
    df_global = preprocess_labels(df_global)

    total_global_frontal = len(df_global)
    print(f"Всього фронтальних знімків (PA/AP) у базі MIT: {total_global_frontal}\n")

    # Читаємо те, що вже є у нас локально
    local_path = os.path.join(data_dir, 'mini_metadata_labels_final.csv')
    df_local = pd.read_csv(local_path)
    existing_files = df_local['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df_local = preprocess_labels(df_local[existing_files].copy())

    print(f"{'Патологія':<26} | {'У всій базі MIT':<18} | {'У нас на Mac':<15} | {'Доступно для докачування':<25}")
    print("-" * 88)

    for disease in ALL_LABELS:
        total_mit = int(df_global[disease].sum())
        pct_mit = (total_mit / total_global_frontal) * 100

        total_local = int(df_local[disease].sum())

        # Скільки ще є вільних для скачування
        available_to_fetch = total_mit - total_local

        str_mit = f"{total_mit:>6} ({pct_mit:4.1f}%)"
        str_loc = f"{total_local:>5}"
        str_avail = f"{available_to_fetch:>6} нових фото"

        print(f" {disease:<25} | {str_mit:<18} | {str_loc:<15} | {str_avail:<25}")

    print("=" * 88 + "\n")


if __name__ == "__main__":
    audit_global_database()