import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import GroupShuffleSplit
from scripts_data_prep.audit_jpegs import find_broken_in_df

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main_legacy import preprocess_labels


def build_strict_curriculum():
    print("📊 СТВОРЕННЯ СУВОРОГО ДАТАСЕТУ (80/10/10) БЕЗ ВИТОКУ ПАЦІЄНТІВ")

    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df = pd.read_csv(csv_path)
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()

    # ❗ НОВЕ: виключаємо биті JPEG ЩЕ ДО спліту — вони більше ніколи не потраплять
    # ні в train, ні в val, ні в test, незалежно від того, скільки файлів довантажено
    print("🔍 Перевірка цілісності JPEG перед розбиттям...")
    bad_paths = find_broken_in_df(df, project_root)
    if bad_paths:
        print(f"⚠️ Знайдено {len(bad_paths)} пошкоджених файлів — автоматично виключено з датасету")
        df = df[~df['jpg_path'].isin(bad_paths)].copy()
    else:
        print("✅ Пошкоджених файлів не знайдено")
    # ❗ КРИТИЧНИЙ ФІКС 1: GroupShuffleSplit (Розподіл по subject_id)
    # Відділяємо 20% (Val + Test) так, щоб пацієнти не перетнулися з Train
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df['subject_id']))

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Ділимо залишок навпіл (10% Val і 10% Test)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df['subject_id']))

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Перевірка на витік (Sanity Check)
    assert set(train_df.subject_id) & set(test_df.subject_id) == set(), "🚨 ВИТІК ПАЦІЄНТІВ МІЖ TRAIN ТА TEST!"
    assert set(train_df.subject_id) & set(val_df.subject_id) == set(), "🚨 ВИТІК ПАЦІЄНТІВ МІЖ TRAIN ТА VAL!"
    assert set(val_df.subject_id) & set(test_df.subject_id) == set(), "🚨 ВИТІК ПАЦІЄНТІВ МІЖ VAL ТА TEST!"

    print("✅ Перевірка на витік пацієнтів пройдена успішно!")
    print(f"• Train: {len(train_df)} фото")
    print(f"• Val:   {len(val_df)} фото")
    print(f"• Test:  {len(test_df)} фото")

    data_dir = os.path.join(project_root, 'data')
    train_df.to_csv(os.path.join(data_dir, 'strict_train.csv'), index=False)
    val_df.to_csv(os.path.join(data_dir, 'strict_val.csv'), index=False)
    test_df.to_csv(os.path.join(data_dir, 'strict_test.csv'), index=False)
    print("✅ Файли збережено!")


if __name__ == "__main__":
    build_strict_curriculum()