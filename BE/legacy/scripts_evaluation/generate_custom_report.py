import os
import sys
import cv2
import torch
import pandas as pd
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.data.transforms import get_transforms
from mediscan.models.captioner import Vocabulary, CustomMedicalCaptioner


def generate_caption(image_index=5, max_length=60):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🩺 ВІРТУАЛЬНИЙ AI-РАДІОЛОГ (Медичний Писар)")

    csv_path = os.path.join(project_root, 'data', 'multimodal_dataset.csv')
    df = pd.read_csv(csv_path)
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()

    vocab = Vocabulary(freq_threshold=3)
    vocab.build_vocabulary(df['full_report'].tolist())

    embed_size = 256
    hidden_size = 512
    vocab_size = len(vocab)
    encoder_path = os.path.join(project_root, 'weights', 'curriculum_weights.pth')

    model = CustomMedicalCaptioner(embed_size, hidden_size, vocab_size, encoder_path)
    weights_path = os.path.join(project_root, 'weights', 'custom_nlp_weights.pth')

    try:
        model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        print("✅ Ваги моделі успішно завантажено!")
    except Exception as e:
        print(f"Помилка завантаження ваг: {e}")
        return

    model.to(device)
    model.eval()

    sample = df.iloc[image_index]
    image_path = os.path.join(project_root, sample['jpg_path'])
    real_report = sample['full_report']

    print(f"\n📂 Аналізуємо рентген: {sample['jpg_path']}")

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_transforms(is_train=False)
    image_tensor = transform(image=image)['image'].unsqueeze(0).to(device)

    print("⏳ AI пише звіт...")
    generated_words = []

    with torch.no_grad():
        cv_logits = model.encoder(image_tensor)
        cv_probs = torch.sigmoid(cv_logits)

        visual_features = model.encoder.model.features(image_tensor)
        visual_features = torch.nn.functional.adaptive_avg_pool2d(visual_features, (1, 1)).flatten(1)

        combined_features = torch.cat((visual_features, cv_probs), dim=1)
        mapped_features = model.feature_projection(combined_features)

        inputs = torch.tensor([[vocab.stoi["<SOS>"]]]).to(device)
        h, c = None, None

        for _ in range(max_length):
            embeddings = model.decoder.embed(inputs)

            if h is None:
                embeddings = torch.cat((mapped_features.unsqueeze(1), embeddings), dim=1)
                lstm_out, (h, c) = model.decoder.lstm(embeddings)
                outputs = model.decoder.linear(lstm_out[:, -1, :])
            else:
                lstm_out, (h, c) = model.decoder.lstm(embeddings, (h, c))
                outputs = model.decoder.linear(lstm_out.squeeze(1))

            temperature = 0.5
            probs = torch.softmax(outputs / temperature, dim=1)
            predicted_idx = torch.multinomial(probs, 1).item()

            if predicted_idx == vocab.stoi["<EOS>"]:
                break

            word = vocab.itos.get(predicted_idx, "<UNK>")
            if word not in ["<SOS>", "<PAD>", "<UNK>"]:
                generated_words.append(word)

            inputs = torch.tensor([[predicted_idx]]).to(device)

    generated_text = " ".join(generated_words)
    generated_text = generated_text.replace(' .', '.').replace(' ,', ',')
    sentences = generated_text.split('. ')
    sentences = [s.capitalize() for s in sentences if s]
    formatted_text = '.\n'.join(sentences) + ('.' if sentences else '')

    print(f"\n{'=' * 80}")
    print("📝 ЗГЕНЕРОВАНИЙ ЗВІТ (Медичний Писар):")
    print("-" * 80)
    print(formatted_text)
    print(f"{'=' * 80}")

    print("\n🧐 РЕАЛЬНИЙ ЗВІТ (Живий Лікар):")
    print("-" * 80)
    print(real_report)
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    generate_caption(image_index=42)