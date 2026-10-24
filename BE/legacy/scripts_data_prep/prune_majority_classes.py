import os
import sys
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main_legacy import preprocess_labels


def prune_dataset():
    print("\n" + "=" * 75)
    print("✂️ РОЗУМНА ОБРІЗКА (UNDERSAMPLING) ДЛЯ ІДЕАЛЬНОГО БАЛАНСУ")
    print("=" * 75)

    data_dir = os.path.join(project_root, 'data')
    base_csv = os.path.join(data_dir, 'mini_metadata_labels_final.csv')
    df = pd.read_csv(base_csv)

    # Фільтруємо фізично наявні
    existing = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = preprocess_labels(df[existing].copy())

    print(f"Початкова кількість фото: {len(df)}")

    # 1. Виділяємо цінні фотографії (де є хоча б одна з рідкісних/середніх хвороб)
    precious_diseases = [
        'Pleural Other', 'Fracture', 'Lung Lesion', 'Pneumothorax',
        'Consolidation', 'Enlarged Cardiomediastinum', 'Pneumonia',
        'Edema', 'Cardiomegaly', 'Lung Opacity', 'Atelectasis', 'Pleural Effusion'
    ]

    # Фото з реальними патологіями залишаємо ВСІ ДО ОДНОГО!
    has_disease_mask = df[precious_diseases].sum(axis=1) > 0
    df_diseases = df[has_disease_mask].copy()
    print(f"• Знімки з патологіями (залишаємо 100%): {len(df_diseases)}")

    # 2. Обрізаємо надлишок чистих "Медичних пристроїв" (без інших хвороб)
    pure_devices_mask = (df['Support Devices'] == 1.0) & (~has_disease_mask)
    df_pure_devices = df[pure_devices_mask].copy()
    # Залишаємо лише 300 чистих пристроїв замість 800+
    df_pure_devices_sampled = df_pure_devices.sample(n=min(300, len(df_pure_devices)), random_state=42)
    print(f"• Чисті пристрої: скорочено з {len(df_pure_devices)} до {len(df_pure_devices_sampled)}")

    # 3. Обрізаємо надлишок "Чисто Здорових" (No Finding)
    pure_healthy_mask = (df['No Finding'] == 1.0) & (df['Support Devices'] == 0.0) & (~has_disease_mask)
    df_pure_healthy = df[pure_healthy_mask].copy()
    # Залишаємо 450 здорових (ідеально для балансу)
    df_pure_healthy_sampled = df_pure_healthy.sample(n=min(450, len(df_pure_healthy)), random_state=42)
    print(f"• Чисті здорові: скорочено з {len(df_pure_healthy)} до {len(df_pure_healthy_sampled)}")

    # 4. Збираємо новий гармонійний датасет
    df_balanced = pd.concat([df_diseases, df_pure_devices_sampled, df_pure_healthy_sampled])
    df_balanced = df_balanced.drop_duplicates(subset=['dicom_id']).sample(frac=1.0, random_state=42).reset_index(
        drop=True)

    print("=" * 75)
    print(f"✅ ФІНАЛЬНИЙ ЗБАЛАНСОВАНИЙ ДАТАСЕТ: {len(df_balanced)} знімків (Замість {len(df)})")

    # Зберігаємо
    df_balanced.to_csv(base_csv, index=False)
    print(f"💾 Базу {base_csv} оновлено!")


if __name__ == "__main__":
    prune_dataset()