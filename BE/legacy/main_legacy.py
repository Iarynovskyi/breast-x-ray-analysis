"""Застарілі частини колишнього main.py. Пакет mediscan їх НЕ імпортує.

- preprocess_labels: U-Ones (-1 -> 1). Ще потрібна старим скриптам харвесту/аудиту (P1-4),
  але для тренування й метрик не використовується: там mediscan.data.labels.load_labels.
- create_mini_mimic, show_batch і блок __main__ (генерація urls_to_download.txt) — історія червня 2026.
"""

import os

import matplotlib.pyplot as plt
import torch
import torchvision

from mediscan.constants import IMAGENET_MEAN, IMAGENET_STD, LABELS
from mediscan.data.mimic import get_master_dataframe


def create_mini_mimic(target_size=10000):
    """
    Ця функція викликалась з train.py.
    Вона знаходить тільки ті фото, ЯКІ ВЖЕ Є НА ДИСКУ, і повертає датафрейм для навчання.
    """
    print("Крок 1: Завантаження метаданих...")
    df = get_master_dataframe()

    print("Шукаємо, які саме фото є локально (це може зайняти пару секунд)...")
    existing_files_mask = df["jpg_path"].apply(lambda x: os.path.exists(os.path.join(".", x)))
    available_df = df[existing_files_mask].copy()

    print(f"Знайдено реальних локальних фотографій: {len(available_df)}")
    if len(available_df) == 0:
        raise FileNotFoundError("Жодного фото не знайдено! Перевір шляхи.")

    sample_size = min(target_size, len(available_df))
    return available_df.sample(n=sample_size, random_state=42).copy()


def preprocess_labels(df):
    """ЗАСТАРІЛО (U-Ones): порожні -> 0.0, невизначені (-1.0) -> 1.0."""
    df[list(LABELS)] = df[list(LABELS)].fillna(0.0).replace(-1.0, 1.0)
    return df


def show_batch(images, labels):
    """Утиліта для візуалізації батчу (для перевірки)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    images_to_show = torch.clamp(images[:4] * std + mean, 0, 1)
    grid = torchvision.utils.make_grid(images_to_show, nrow=4)
    plt.figure(figsize=(16, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title("Випадкові 4 рентгени з батчу")
    plt.show()


if __name__ == "__main__":
    print("\n--- СИСТЕМА УПРАВЛІННЯ ДАТАСЕТОМ ---")
    full_df = get_master_dataframe()
    target_df = preprocess_labels(full_df.sample(n=10000, random_state=42).copy())

    print("Скануємо локальні файли, щоб зрозуміти, що ще треба докачати...")
    missing_mask = target_df["jpg_path"].apply(lambda x: not os.path.exists(os.path.join(".", x)))
    df_to_download = target_df[missing_mask].copy()
    print(f"• Наша мета: {len(target_df)} фото")
    print(f"• Вже скачано: {len(target_df) - len(df_to_download)} фото")
    print(f"• ЗАЛИШИЛОСЬ ЗАВАНТАЖИТИ: {len(df_to_download)} фото")
    if len(df_to_download) > 0:
        base_url = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/"
        df_to_download["download_url"] = base_url + df_to_download["jpg_path"]
        df_to_download["download_url"].to_csv("urls_to_download.txt", index=False, header=False)
        print("\n✅ Створено файл urls_to_download.txt зі списком ТІЛЬКИ ВІДСУТНІХ лінків!")
