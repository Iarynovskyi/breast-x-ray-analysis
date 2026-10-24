import os
import pandas as pd

def merge_vision_and_language():
    print("Завантаження баз даних...")
    # 1. Завантажуємо наші картинки
    images_df = pd.read_csv('../data/mini_metadata_labels_final.csv')
    print(f"В базі картинок: {len(images_df)}")

    # 2. Завантажуємо наші тексти
    texts_df = pd.read_csv('../data/reports_clean.csv')
    print(f"В базі текстів: {len(texts_df)}")

    # 3. ЗШИВАЄМО їх по спільному ключу
    multimodal_df = pd.merge(images_df, texts_df, on='study_id', how='inner')
    multimodal_df = multimodal_df.dropna(subset=['full_report'])

    # ============================================================
    # ❗ НОВИЙ БЛОК: ПЕРЕВІРКА ФІЗИЧНОЇ НАЯВНОСТІ КАРТИНОК
    # ============================================================
    print("\nПеревіряємо фізичну наявність картинок на диску...")

    def file_exists(path):
        return os.path.exists(os.path.join("..", path))

    # Створюємо маску: True, якщо файл є, False - якщо немає
    exists_mask = multimodal_df['jpg_path'].apply(file_exists)

    # Залишаємо ТІЛЬКИ ті рядки, де картинка реально існує
    multimodal_df = multimodal_df[exists_mask].copy()
    # ============================================================

    output_file = '../data/multimodal_dataset.csv'
    multimodal_df.to_csv(output_file, index=False)

    print(f"\n✅ УСПІХ! Зшито {len(multimodal_df)} ІДЕАЛЬНИХ пар 'Картинка + Текст' (усі файли існують).")
    print(f"Дані збережено у {output_file}")


if __name__ == "__main__":
    merge_vision_and_language()