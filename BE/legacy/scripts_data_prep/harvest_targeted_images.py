import os
import sys
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main_legacy import preprocess_labels

# ==============================================================================
# 🎛️ КОНСТРУКТОР ТВОГО ЗАМОВЛЕННЯ (Вказуй, скільки нових фото кожної хвороби треба!)
# ==============================================================================
TARGET_HARVEST = {
    'Pleural Other': 2500,                  # бери майже все (в MIT лише 2877 total)
    'Fracture': 4000,                       # майже все (5383 total) — найслабший клас, 0.546 AUROC
    'Lung Lesion': 4500,                    # більшість з 7824 — теж слабкий, 0.676-0.686
    'Enlarged Cardiomediastinum': 4500,     # 0.581-0.625 — регресував відносно zero-shot
    'Consolidation': 4500,                  # 0.652-0.674
    'Pneumothorax': 4500,                   # 0.705-0.743, є простір для покращення
    'Pneumonia': 4000,                      # 0.612-0.626 — стабільно слабкий
    'Edema': 4000,                          # вже 0.795-0.808 — помірний приріст
    'Cardiomegaly': 4000,                   # вже 0.739-0.754 — помірний
    'Lung Opacity': 3000,                   # 0.598-0.651 — концептуально розмитий клас, багато даних мало допомагає
    'Atelectasis': 3000,                    # вже 0.698-0.726
    'Pleural Effusion': 3000,               # вже сильний, 0.783-0.823
    'Support Devices': 2500,                # вже сильний, 0.783-0.819
    'No Finding': 3000,                     # вже сильний, 0.747-0.819
}


def harvest_targeted_dataset():
    print("\n🎯 СНАЙПЕРСЬКИЙ ВИБІР ФОТОГРАФІЙ З БАЗИ MIT")
    print("=" * 70)

    data_dir = os.path.join(project_root, 'data')
    meta_path = os.path.join(data_dir, 'mimic-cxr-2.0.0-metadata.csv.gz')
    chex_path = os.path.join(data_dir, 'mimic-cxr-2.0.0-chexpert.csv.gz')

    # 1. Читаємо повну базу
    print("Завантаження глобальної бази...")
    meta = pd.read_csv(meta_path)
    chex = pd.read_csv(chex_path)
    df_global = pd.merge(meta, chex, on=['subject_id', 'study_id'], how='inner')
    df_global = df_global[df_global['ViewPosition'].isin(['PA', 'AP'])].copy()
    df_global = preprocess_labels(df_global)

    def construct_jpg_path(row):
        sid = str(row['subject_id'])
        return f"p{sid[:2]}/p{sid}/s{row['study_id']}/{row['dicom_id']}.jpg"

    df_global['jpg_path'] = df_global.apply(construct_jpg_path, axis=1)

    # 2. Фільтруємо те, що в нас ВЖЕ скачано
    local_path = os.path.join(data_dir, 'mini_metadata_labels_final.csv')
    df_local = pd.read_csv(local_path)
    already_downloaded_ids = set(df_local['dicom_id'].unique())

    # Залишаємо тільки тих, кого в нас фізично немає
    df_unseen_pool = df_global[~df_global['dicom_id'].isin(already_downloaded_ids)].copy()
    print(f"Пул нових доступних фото: {len(df_unseen_pool)}")

    # 3. Вибираємо точні квоти за замовленням
    harvested_dfs = []

    for disease, count in TARGET_HARVEST.items():
        if count <= 0: continue

        # Шукаємо тих, у кого є ця патологія (1.0)
        candidates = df_unseen_pool[df_unseen_pool[disease] == 1.0]
        actual_take = min(count, len(candidates))

        sampled = candidates.sample(n=actual_take, random_state=42)
        harvested_dfs.append(sampled)

        # Видаляємо відібраних з пулу, щоб один пацієнт не повторювався двічі
        df_unseen_pool = df_unseen_pool.drop(sampled.index)
        print(f"• {disease:<25}: замовлено {count} ➔ відібрано {actual_take} нових фото")

    # Зливаємо все замовлення в одну таблицю
    final_harvest = pd.concat(harvested_dfs).drop_duplicates(subset=['dicom_id']).reset_index(drop=True)
    print("=" * 70)
    print(f"📦 ВСЬОГО ВІДІБРАНО ДЛЯ ДОКАЧУВАННЯ: {len(final_harvest)} унікальних знімків")

    # 4. Генеруємо лінки для wget
    base_url = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/"
    final_harvest['download_url'] = base_url + final_harvest['jpg_path']

    out_urls = os.path.join(data_dir, 'targeted_download_urls.txt')
    final_harvest['download_url'].to_csv(out_urls, index=False, header=False)

    out_meta = os.path.join(data_dir, 'targeted_new_metadata.csv')
    final_harvest.to_csv(out_meta, index=False)

    print(f"✅ Файл лінків збережено у: {out_urls}")
    print(f"✅ Метадані збережено у:     {out_meta}")
    print(f"\nТепер виконай у терміналі команду wget, щоб скачати це точне замовлення!")


if __name__ == "__main__":
    harvest_targeted_dataset()