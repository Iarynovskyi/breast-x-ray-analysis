import os
import sys
import torch
import json
import pandas as pd

# Додаємо корінь проєкту, щоб бачити main.py та cv_model.py
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.models.classifier import MIMICDenseNet
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms

UKR_LABELS = {
    'Atelectasis': 'Ателектаз', 'Cardiomegaly': 'Кардіомегалія', 'Consolidation': 'Консолідація',
    'Edema': 'Набряк легень', 'Enlarged Cardiomediastinum': 'Розширення середостіння',
    'Fracture': 'Перелом', 'Lung Lesion': 'Ураження легень', 'Lung Opacity': 'Затемнення в легенях',
    'No Finding': 'Без патологій', 'Pleural Effusion': 'Плевральний випіт',
    'Pleural Other': 'Інші плевральні патології', 'Pneumonia': 'Пневмонія',
    'Pneumothorax': 'Пневмоторакс', 'Support Devices': 'Медичні пристрої'
}


def analyze_advanced(image_index=1):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Завантажуємо розумні пороги
    thresholds_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    if not os.path.exists(thresholds_path):
        raise FileNotFoundError(f"Не знайдено {thresholds_path}")

    with open(thresholds_path, 'r') as f:
        thresholds_dict = json.load(f)

    # 2. Завантажуємо НАЙКРАЩІ ВАГИ ЗОРУ (Curriculum)
    model = MIMICDenseNet(num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', 'curriculum_weights.pth')
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # 3. Завантажуємо датасет
    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df = pd.read_csv(csv_path)
    # Фільтруємо наявні фото
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()

    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False))

    input_tensor, real_labels = dataset[image_index]
    input_tensor_batch = input_tensor.unsqueeze(0).to(device)
    file_path = dataset.dataframe.iloc[image_index]['jpg_path']

    print(f"\n{'=' * 95}")
    print(f" СМАРТ-АНАЛІЗ ЗНІМКА: {file_path}")
    print(f"{'=' * 95}")

    with torch.no_grad():
        outputs = model(input_tensor_batch)
        probabilities = torch.sigmoid(outputs)[0]

    results = []
    for i, disease in enumerate(dataset.labels):
        prob = probabilities[i].item() * 100
        custom_threshold = thresholds_dict.get(disease, 0.5) * 100
        ukr_name = UKR_LABELS.get(disease, disease)
        actual_val = real_labels[i].item()
        results.append((prob, custom_threshold, ukr_name, disease, actual_val))

    results.sort(reverse=True, key=lambda x: x[0])

    print(f" {'ПРОГНОЗ МОДЕЛІ':<30} | {'ПОРІГ':<7} | {'ФАКТ (З БАЗИ)':<15} | СТАТУС")
    print("-" * 95)

    for prob, custom_thresh, ukr_name, disease, actual_val in results:
        is_predicted = prob >= custom_thresh
        is_actually_sick = actual_val == 1.0

        if is_predicted:
            pred_str = f"🔴 {prob:5.1f}% | {ukr_name}"
        else:
            pred_str = f"🟢 {prob:5.1f}% | {ukr_name}"

        thresh_str = f"{custom_thresh:4.1f}%"
        fact_str = "Є ХВОРОБА" if is_actually_sick else "НЕМАЄ"

        if is_predicted and is_actually_sick:
            status = "✅ ВЛУЧАННЯ"
        elif not is_predicted and not is_actually_sick:
            status = "✅ ВІРНО"
        elif is_predicted and not is_actually_sick:
            status = "❌ ХИБНА ТРИВОГА"
        elif not is_predicted and is_actually_sick:
            status = "❌ ПРОПУСТИЛА"

        print(f" {pred_str:<30} | {thresh_str:<7} | Факт: {fact_str:<9} | {status}")

    print(f"{'=' * 95}\n")


if __name__ == "__main__":
    analyze_advanced(image_index=67)