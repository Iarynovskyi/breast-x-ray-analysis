import os
import sys
import torch
import cv2
import numpy as np
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.data.transforms import get_transforms
from multimodal_model import MedicalReportGenerator


def generate_medical_report(image_index=5):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🩺 ВІРТУАЛЬНИЙ AI-РАДІОЛОГ (Генерація тексту)")

    # 1. Завантажуємо Мультимодальну Модель
    advanced_weights = os.path.join(project_root, 'weights', 'advanced_weights.pth')
    model = MedicalReportGenerator(encoder_weights_path=advanced_weights)

    multimodal_weights = os.path.join(project_root, 'weights', 'multimodal_weights.pth')
    try:
        model.load_state_dict(torch.load(multimodal_weights, map_location='cpu', weights_only=True))
        print("✅ Мовний мозок завантажено!")
    except Exception as e:
        print(f"Помилка завантаження ваг: {e}")
        return

    model.to(device)
    model.eval()

    # 2. Беремо тестову картинку з датасету
    csv_path = os.path.join(project_root, 'data', 'multimodal_dataset.csv')
    df = pd.read_csv(csv_path)
    sample = df.iloc[image_index]

    image_path = os.path.join(project_root, sample['jpg_path'])
    real_report = sample['full_report']

    print(f"\n📂 Аналізуємо рентген: {sample['jpg_path']}")

    image = cv2.imread(image_path)
    if image is None:
        print(f"Помилка: Не знайдено файл {image_path}")
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_transforms(is_train=False)
    image_tensor = transform(image=image)['image'].unsqueeze(0).to(device)

    # 3. ГЕНЕРАЦІЯ
    print("⏳ AI пише звіт...")
    with torch.no_grad():
        visual_features = model.encoder(image_tensor).unsqueeze(1)
        projected_features = model.projection(visual_features)

        generated_ids = [model.tokenizer.bos_token_id]

        for _ in range(80):
            input_tensor = torch.tensor([generated_ids]).to(device)
            outputs = model.decoder(input_ids=input_tensor, encoder_hidden_states=projected_features)
            next_token = torch.argmax(outputs.logits[0, -1, :]).item()
            generated_ids.append(next_token)
            if next_token == model.tokenizer.eos_token_id:
                break

    generated_text = model.tokenizer.decode(generated_ids, skip_special_tokens=True)

    # 4. ВІДОБРАЖЕННЯ
    print(f"\n{'=' * 80}")
    print("📝 ЗГЕНЕРОВАНИЙ ЗВІТ (Штучний Інтелект):")
    print("-" * 80)
    print(generated_text.replace('. ', '.\n'))
    print(f"{'=' * 80}")

    print("\n🧐 РЕАЛЬНИЙ ЗВІТ (Живий Лікар):")
    print("-" * 80)
    print(real_report.replace('. ', '.\n'))
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    generate_medical_report(image_index=67)