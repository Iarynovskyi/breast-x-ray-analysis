import os
import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import torchvision


def get_master_dataframe():
    """
    Зчитує оригінальні CSV файли, об'єднує їх та генерує шляхи до зображень.
    Повертає повний відфільтрований датафрейм (тільки фронтальні знімки PA/AP).
    """
    metadata_df = pd.read_csv('data/mimic-cxr-2.0.0-metadata.csv.gz')
    chexpert_df = pd.read_csv('data/mimic-cxr-2.0.0-chexpert.csv.gz')

    # Об'єднуємо по ID
    merged_df = pd.merge(metadata_df, chexpert_df, on=['subject_id', 'study_id'], how='inner')

    # Залишаємо тільки потрібні проекції
    filtered_df = merged_df[merged_df['ViewPosition'].isin(['PA', 'AP'])].copy()

    # Генеруємо шлях до JPG файлу
    def construct_jpg_path(row):
        sub_id_str = str(row['subject_id'])
        return f"p{sub_id_str[:2]}/p{sub_id_str}/s{row['study_id']}/{row['dicom_id']}.jpg"

    filtered_df['jpg_path'] = filtered_df.apply(construct_jpg_path, axis=1)
    return filtered_df


def create_mini_mimic(target_size=10000):
    """
    Ця функція викликається з train.py.
    Вона знаходить тільки ті фото, ЯКІ ВЖЕ Є НА ДИСКУ, і повертає датафрейм для навчання.
    """
    print("Крок 1: Завантаження метаданих...")
    df = get_master_dataframe()

    print("Шукаємо, які саме фото є локально (це може зайняти пару секунд)...")
    existing_files_mask = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(".", x)))
    available_df = df[existing_files_mask].copy()

    print(f"Знайдено реальних локальних фотографій: {len(available_df)}")
    if len(available_df) == 0:
        raise FileNotFoundError("Жодного фото не знайдено! Перевір шляхи.")

    # Беремо випадкову вибірку з ТИХ, ЩО Є (але не більше target_size)
    sample_size = min(target_size, len(available_df))
    mini_df = available_df.sample(n=sample_size, random_state=42).copy()

    return mini_df


def preprocess_labels(df):
    """
    Очищення міток діагнозів. Замінює порожні на 0.0, а невизначені (-1.0) на 1.0.
    """
    chexpert_labels = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
        'Lung Opacity', 'No Finding', 'Pleural Effusion',
        'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
    ]
    df[chexpert_labels] = df[chexpert_labels].fillna(0.0).replace(-1.0, 1.0)
    return df


class MIMICDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        self.labels = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
            'Lung Opacity', 'No Finding', 'Pleural Effusion',
            'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
        ]

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.image_dir, row['jpg_path'])

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Не вдалося знайти фото: {img_path}")

        # Захист від обрізаних/пошкоджених JPEG (cv2 не кидає None на них!)
        h, w = image.shape[:2]
        if h < 100 or w < 100:
            raise ValueError(f"Підозріло мале/бите зображення: {img_path} ({h}x{w})")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        labels_arr = row[self.labels].values.astype(np.float32)
        labels_tensor = torch.tensor(labels_arr)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, labels_tensor


def get_transforms(is_train=True, is_xrv=False):
    """ Повертає аугментації для тренування або валідації """
    if is_xrv:
        if is_train:
            return A.Compose([
                A.LongestMaxSize(max_size=256),
                A.PadIfNeeded(256, 256, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.Affine(translate_percent=(-0.05, 0.05), scale=(0.90, 1.10), rotate=(-10, 10),
                         fill=0, border_mode=cv2.BORDER_CONSTANT, p=0.7),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.CenterCrop(224, 224),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.LongestMaxSize(max_size=256),
                A.PadIfNeeded(256, 256, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.CenterCrop(224, 224),
                ToTensorV2()
            ])
        # Звичайний режим з CLAHE для ImageNet-моделей (DenseNet, ResNet)
    else:
        # Для сучасних ImageNet-моделей (ConvNeXt-Tiny з CLAHE)
        if is_train:
            return A.Compose([
                A.LongestMaxSize(max_size=256),
                A.PadIfNeeded(min_height=256, min_width=256, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.CLAHE(clip_limit=2.5, tile_grid_size=(8, 8), p=1.0),
                A.Affine(scale=(0.95, 1.05), translate_percent=(-0.04, 0.04), rotate=(-10, 10), p=0.6),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.LongestMaxSize(max_size=256),
                A.PadIfNeeded(min_height=256, min_width=256, border_mode=cv2.BORDER_CONSTANT, fill=0),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])


def show_batch(images, labels):
    """ Утиліта для візуалізації батчу (для перевірки) """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    images_to_show = images[:4] * std + mean
    images_to_show = torch.clamp(images_to_show, 0, 1)

    grid = torchvision.utils.make_grid(images_to_show, nrow=4)
    plt.figure(figsize=(16, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis('off')
    plt.title("Випадкові 4 рентгени з батчу")
    plt.show()

def load_and_clean_labels(csv_path):
    """
    Уніфікована обробка міток для ВСІХ скриптів (train/val/test/thresholds/eval).
    NaN -> 0.0, а -1 (невизначено) ЗАЛИШАЄТЬСЯ як -1 і маскується там, де рахуються метрики.
    НІКОЛИ не використовуй тут preprocess_labels (U-Ones) — вона застаріла.
    """
    chexpert_labels = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
        'Lung Opacity', 'No Finding', 'Pleural Effusion',
        'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
    ]
    df = pd.read_csv(csv_path) if isinstance(csv_path, str) else csv_path
    df[chexpert_labels] = df[chexpert_labels].fillna(0.0)
    return df


def masked_auroc_per_class(all_labels, all_preds, label_names):
    """
    Рахує AUROC по кожному класу, ВИКЛЮЧАЮЧИ рядки з -1 (а не занулюючи їх).
    Повертає dict {назва: auroc або None}.
    """
    from sklearn.metrics import roc_auc_score
    results = {}
    for i, name in enumerate(label_names):
        y_true = all_labels[:, i]
        y_prob = all_preds[:, i]
        mask = (y_true != -1)
        yt, yp = y_true[mask], y_prob[mask]
        if len(np.unique(yt)) < 2:
            results[name] = None
        else:
            results[name] = float(roc_auc_score(yt, yp))
    return results


def masked_macro_weighted_auroc(all_labels, all_preds, label_names, exclude=()):
    """
    Macro = просте середнє masked per-class AUROC; weighted = зважене кількістю позитивів (=1)
    серед впевнених міток. -1 виключаються (sklearn average='macro' на них падає).
    exclude: класи, які не враховуються (напр. ('No Finding', 'Support Devices')).
    """
    per_class = masked_auroc_per_class(all_labels, all_preds, label_names)
    aucs, weights = [], []
    for i, name in enumerate(label_names):
        if name in exclude or per_class[name] is None:
            continue
        aucs.append(per_class[name])
        weights.append(float((all_labels[:, i] == 1).sum()))
    if not aucs:
        return float('nan'), float('nan'), per_class
    macro = float(np.mean(aucs))
    weighted = float(np.average(aucs, weights=weights)) if sum(weights) > 0 else float('nan')
    return macro, weighted, per_class


def bootstrap_auroc_ci(all_labels, all_preds, label_names, groups, n_boot=1000, seed=42,
                       alpha=0.05, exclude_sets=None):
    """
    95% bootstrap CI з ресемплінгом ПАЦІЄНТІВ (groups = subject_id), а не знімків:
    знімки одного пацієнта корельовані.
    Повертає {'per_class': {name: (lo, hi)}, 'macro': (lo, hi), 'weighted': (lo, hi),
              'macro_<key>': (lo, hi) для кожного exclude_sets[key]}.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    exclude_sets = exclude_sets or {}
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind='stable')
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    n_pat, n_cls = len(uniq), len(label_names)

    per_class_samples = np.full((n_boot, n_cls), np.nan)
    for b in range(n_boot):
        pats = rng.integers(0, n_pat, n_pat)
        idx = np.concatenate([order[starts[p]:starts[p] + counts[p]] for p in pats])
        Y, P = all_labels[idx], all_preds[idx]
        for c in range(n_cls):
            m = Y[:, c] != -1
            yt = Y[m, c]
            if yt.size and 0 < yt.sum() < yt.size:
                per_class_samples[b, c] = roc_auc_score(yt, P[m, c])

    pos = np.array([float((all_labels[:, c] == 1).sum()) for c in range(n_cls)])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    def ci(x):
        x = x[~np.isnan(x)]
        return (float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))) if x.size else (None, None)

    out = {'per_class': {name: ci(per_class_samples[:, c]) for c, name in enumerate(label_names)},
           'n_boot': n_boot, 'n_patients': int(n_pat), 'alpha': alpha}
    out['macro'] = ci(np.nanmean(per_class_samples, axis=1))
    w = np.where(np.isnan(per_class_samples), 0.0, pos[None, :])
    out['weighted'] = ci(np.nansum(per_class_samples * w, axis=1) / w.sum(axis=1))
    for key, excl in exclude_sets.items():
        keep = [c for c, n in enumerate(label_names) if n not in excl]
        out[f'macro_{key}'] = ci(np.nanmean(per_class_samples[:, keep], axis=1))
    return out

if __name__ == "__main__":
    print("\n--- СИСТЕМА УПРАВЛІННЯ ДАТАСЕТОМ ---")

    # 1. Беремо 10 000 випадкових записів із ЗАГАЛЬНОЇ бази (наша мета)
    full_df = get_master_dataframe()
    target_df = full_df.sample(n=10000, random_state=42).copy()
    target_df = preprocess_labels(target_df)

    # 2. Перевіряємо, чого нам не вистачає
    print("Скануємо локальні файли, щоб зрозуміти, що ще треба докачати...")
    missing_mask = target_df['jpg_path'].apply(lambda x: not os.path.exists(os.path.join(".", x)))
    df_to_download = target_df[missing_mask].copy()

    total_target = len(target_df)
    already_have = total_target - len(df_to_download)

    print(f"\nСтатистика:")
    print(f"• Наша мета: {total_target} фото")
    print(f"• Вже скачано: {already_have} фото")
    print(f"• ЗАЛИШИЛОСЬ ЗАВАНТАЖИТИ: {len(df_to_download)} фото")

    # 3. Генеруємо файл для wget
    if len(df_to_download) > 0:
        base_url = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/"
        df_to_download['download_url'] = base_url + df_to_download['jpg_path']
        df_to_download['download_url'].to_csv('urls_to_download.txt', index=False, header=False)
        print("\n✅ Створено файл urls_to_download.txt зі списком ТІЛЬКИ ВІДСУТНІХ лінків!")
        print("Запусти в терміналі команду wget для продовження завантаження.")
    else:
        print("\n✅ Ура! Усі 10 000 фотографій вже є на твоєму диску. Качати нічого не треба.")