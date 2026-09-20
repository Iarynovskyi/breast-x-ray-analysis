import os
import sys
import torch
import numpy as np
import pandas as pd
import skimage.io
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

# Словник перекладу класів: Наші назви -> Офіційні назви XRV
CLASS_MAPPING = {
    'Atelectasis': 'Atelectasis',
    'Cardiomegaly': 'Cardiomegaly',
    'Consolidation': 'Consolidation',
    'Edema': 'Edema',
    'Enlarged Cardiomediastinum': 'Enlarged Cardiomediastinum',
    'Fracture': 'Fracture',
    'Lung Lesion': 'Lung Lesion',
    'Lung Opacity': 'Lung Opacity',
    'Pleural Effusion': 'Effusion',
    'Pneumonia': 'Pneumonia',
    'Pneumothorax': 'Pneumothorax'
    # Pleural Other прибрано: 'Pleural_Thickening' в XRV — інше означення, ніж CheXpert 'Pleural Other'
    # No Finding та Support Devices немає у стандартному XRV
}


def zero_shot_test():
    print("=" * 80)
    print("🚀 ZERO-SHOT ТЕСТ: Офіційна модель XRV без донавчання")
    print("=" * 80)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Пристрій: {device}")

    # 1. Завантажуємо офіційну модель (без нашого fine-tuning)
    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device)
    model.eval()

    # Трансформації строго за офіційною документацією XRV
    transform = xrv.datasets.XRayCenterCrop()
    resizer = xrv.datasets.XRayResizer(224)

    # 2. Завантажуємо наш тестовий датасет
    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    df = pd.read_csv(test_csv)

    # Фільтруємо фізично існуючі файли
    existing = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing].copy()
    print(f"Тестуємо на {len(df)} чистих знімках...")

    y_true_dict = {our_name: [] for our_name in CLASS_MAPPING.keys()}
    y_pred_dict = {our_name: [] for our_name in CLASS_MAPPING.keys()}

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Обробка знімків"):
            img_path = os.path.join(project_root, row['jpg_path'])

            # Читаємо зображення через skimage (як просить XRV)
            try:
                img = skimage.io.imread(img_path)
                if img.shape[0] < 100 or img.shape[1] < 100:
                    continue
                img = xrv.datasets.normalize(img, 255)
            except Exception as e:
                print(f"⚠️ Пропущено биту картинку {img_path}: {e}")
                continue

            # Робимо 1 канал
            if img.ndim == 2:
                img = img[None, ...]
            else:
                img = img[:, :, 0][None, ...]

            img = transform(img)
            img = resizer(img)

            img_tensor = torch.from_numpy(img).unsqueeze(0).to(device)

            # Отримуємо передбачення
            preds = model(img_tensor).cpu().numpy()[0]

            # Збираємо мітки
            for our_name, xrv_name in CLASS_MAPPING.items():
                if xrv_name in model.pathologies:
                    idx = model.pathologies.index(xrv_name)

                    # Очищення мітки (-1.0 стає 0.0, NaN стає 0.0) для чесного тесту
                    # -1 (невизначено) ПОВНІСТЮ виключаємо з порівняння, а не занулюємо
                    true_label = row.get(our_name, np.nan)
                    if pd.isna(true_label) or true_label == -1.0:
                        continue

                    y_true_dict[our_name].append(true_label)
                    y_pred_dict[our_name].append(preds[idx])

    print("\n" + "=" * 50)
    print("📊 РЕЗУЛЬТАТИ ZERO-SHOT (Офіційна модель):")
    print("=" * 50)

    auroc_list = []
    for our_name in CLASS_MAPPING.keys():
        y_true = np.array(y_true_dict[our_name])
        y_pred = np.array(y_pred_dict[our_name])

        if len(np.unique(y_true)) > 1:
            auroc = roc_auc_score(y_true, y_pred)
            auroc_list.append(auroc)
            print(f"{our_name:<26} : {auroc:.4f}")
        else:
            print(f"{our_name:<26} : Недостатньо хворих у тесті")

    print("-" * 50)
    print(f"🏆 СЕРЕДНІЙ ZERO-SHOT AUROC: {np.mean(auroc_list):.4f}")
    print("=" * 50)


if __name__ == "__main__":
    zero_shot_test()