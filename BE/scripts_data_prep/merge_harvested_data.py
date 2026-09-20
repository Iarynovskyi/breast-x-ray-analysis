import os
import sys
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir


def merge_data():
    data_dir = os.path.join(project_root, 'data')
    base_csv = os.path.join(data_dir, 'mini_metadata_labels_final.csv')
    new_csv = os.path.join(data_dir, 'targeted_new_metadata.csv')

    df_base = pd.read_csv(base_csv)
    df_new = pd.read_csv(new_csv)

    print(f"Було в базі:    {len(df_base)} записів")
    print(f"Нове замовлення: {len(df_new)} записів")

    df_merged = pd.concat([df_base, df_new], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=['dicom_id']).reset_index(drop=True)

    print("\nСкануємо диск на наявність усіх файлів...")
    existing = df_merged['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df_final = df_merged[existing].copy()

    print(f"✅ РЕАЛЬНО ДОСТУПНО НА ДИСКУ: {len(df_final)} фотографій!")

    df_final.to_csv(base_csv, index=False)
    print(f"💾 Головний файл {base_csv} оновлено!")


if __name__ == "__main__":
    merge_data()