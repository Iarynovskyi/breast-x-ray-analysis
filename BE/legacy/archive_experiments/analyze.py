import torch
from mediscan.models.classifier import MIMICDenseNet
from main_legacy import create_mini_mimic, preprocess_labels
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms

UKR_LABELS = {
    'Atelectasis': 'Ателектаз',
    'Cardiomegaly': 'Кардіомегалія',
    'Consolidation': 'Консолідація',
    'Edema': 'Набряк легень',
    'Enlarged Cardiomediastinum': 'Розширення середостіння',
    'Fracture': 'Перелом',
    'Lung Lesion': 'Ураження легень',
    'Lung Opacity': 'Затемнення в легенях',
    'No Finding': 'Без патологій',
    'Pleural Effusion': 'Плевральний випіт',
    'Pleural Other': 'Інші плевральні патології',
    'Pneumonia': 'Пневмонія',
    'Pneumothorax': 'Пневмоторакс',
    'Support Devices': 'Медичні пристрої'
}


def analyze_all_diseases(image_index=1):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    model = MIMICDenseNet(num_classes=14, pretrained=False)
    # Завантажуємо навчені ваги
    model.load_state_dict(torch.load('baseline_weights.pth', map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    raw_df = create_mini_mimic()
    df = preprocess_labels(raw_df)
    dataset = MIMICDataset(df, image_dir="..", transform=get_transforms(is_train=False))

    input_tensor, real_labels = dataset[image_index]
    input_tensor_batch = input_tensor.unsqueeze(0).to(device)
    file_path = dataset.dataframe.iloc[image_index]['jpg_path']

    print(f"\n{'=' * 85}")
    print(f" АНАЛІЗ ЗНІМКА: {file_path}")
    print(f"{'=' * 85}")

    # Отримуємо передбачення моделі
    with torch.no_grad():
        outputs = model(input_tensor_batch)
        probabilities = torch.sigmoid(outputs)[0]

    results = []

    # Збираємо дані до купи (Ймовірність, Назва, Фактична наявність)
    for i, disease in enumerate(dataset.labels):
        prob = probabilities[i].item() * 100
        ukr_name = UKR_LABELS.get(disease, disease)
        actual_val = real_labels[i].item()  # 1.0 якщо хворий, 0.0 якщо здоровий
        results.append((prob, ukr_name, disease, actual_val))

    # Сортуємо результати від найбільшого відсотка до найменшого
    results.sort(reverse=True, key=lambda x: x[0])

    print(f" {'ПРОГНОЗ МОДЕЛІ':<35} | {'ФАКТИЧНИЙ ДІАГНОЗ (з бази)':<20} | СТАТУС")
    print("-" * 85)

    for prob, ukr_name, disease, actual_val in results:
        is_predicted = prob >= 50.0
        is_actually_sick = actual_val == 1.0

        # Форматування тексту прогнозу
        if is_predicted:
            pred_str = f"🔴 {prob:5.1f}% | {ukr_name}"
        else:
            pred_str = f"🟢 {prob:5.1f}% | {ukr_name}"

        # Форматування фактичного діагнозу
        if is_actually_sick:
            fact_str = "Є ХВОРОБА"
        else:
            fact_str = "НЕМАЄ"

        # Логіка порівняння (Confusion Matrix)
        if is_predicted and is_actually_sick:
            status = "✅ ВЛУЧАННЯ (True Positive)"
        elif not is_predicted and not is_actually_sick:
            status = "✅ ВІРНО (True Negative)"
        elif is_predicted and not is_actually_sick:
            status = "❌ ХИБНА ТРИВОГА (False Positive)"
        elif not is_predicted and is_actually_sick:
            status = "❌ ПРОПУСТИЛА (False Negative)"

        print(f" {pred_str:<35} | Факт: {fact_str:<14} | {status}")

    print(f"{'=' * 85}\n")


if __name__ == "__main__":
    # Спробуй різні індекси (0, 1, 2, 5, 10), щоб подивитись різні випадки
    analyze_all_diseases(image_index=1)