import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from cv_model import MIMICDenseNet


class MedicalReportGenerator(nn.Module):
    def __init__(self, encoder_weights_path='baseline_weights.pth'):
        super(MedicalReportGenerator, self).__init__()

        # ==========================================
        # 1. ОЧІ (Зоровий Енкодер - DenseNet121)
        # ==========================================
        print("Ініціалізація зорового модуля (DenseNet121)...")
        self.encoder = MIMICDenseNet(num_classes=14, pretrained=False)

        # Намагаємося завантажити навчені ваги, якщо вони є
        try:
            self.encoder.load_state_dict(torch.load(encoder_weights_path, map_location='cpu', weights_only=True))
            print(f"✅ Успішно завантажено досвід зору з {encoder_weights_path}")
        except Exception as e:
            print(f"⚠️ Ваги {encoder_weights_path} не знайдено. Використовуються базові ваги.")

        # Відрізаємо "голову" класифікатора, бо нам більше не потрібні 14 відсотків.
        # Нам потрібні "фічі" (features) перед останнім шаром.
        self.encoder.model.classifier = nn.Identity()
        # У DenseNet121 кількість фіч перед класифікатором = 1024
        encoder_out_features = 1024

        # ==========================================
        # 2. РОТ (Мовний Декодер - DistilGPT-2)
        # ==========================================
        print("Ініціалізація мовного модуля (DistilGPT-2)...")
        # Ми кажемо GPT-2: "Дозволь підключити до тебе картинку" (add_cross_attention=True)
        config = GPT2Config.from_pretrained('distilgpt2', add_cross_attention=True)
        self.decoder = GPT2LMHeadModel.from_pretrained('distilgpt2', config=config)

        # Налаштування Токенізатора (словника)
        self.tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
        # GPT-2 за замовчуванням не має токена [PAD] (заповнювача порожнечі), додаємо його
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Розмір "мозку" GPT-2 = 768 нейронів
        decoder_hidden_size = config.n_embd

        # ==========================================
        # 3. МІСТ (З'єднуємо Очі і Рот)
        # ==========================================
        # Перетворюємо 1024 нейронів DenseNet у 768 нейронів GPT-2
        self.projection = nn.Linear(encoder_out_features, decoder_hidden_size)

    def forward(self, images, input_ids, attention_mask):
        """
        Як працює потік даних: Картинка -> DenseNet -> Міст -> GPT-2 -> Текст (Loss)
        """
        # 1. Пропускаємо картинку через очі
        # Вихід буде мати розмір: [Batch Size, 1024]
        visual_features = self.encoder(images)

        # 2. Додаємо штучний вимір "довжини послідовності", щоб GPT-2 думала,
        # що картинка - це просто ще одне слово. Розмір: [Batch Size, 1, 1024]
        visual_features = visual_features.unsqueeze(1)

        # 3. Перекладаємо через Міст. Розмір стає: [Batch Size, 1, 768]
        projected_features = self.projection(visual_features)

        # 4. Передаємо картинку (encoder_hidden_states) і правильний текст (input_ids) у GPT-2
        # Модель сама порахує помилку (Loss) генерації слова за словом!
        outputs = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=projected_features,
            labels = input_ids
        )

        return outputs.loss


# ==========================================
# ТЕСТУВАННЯ АРХІТЕКТУРИ
# ==========================================
if __name__ == "__main__":
    print("\n--- ТЕСТУВАННЯ МУЛЬТИМОДАЛЬНОГО ПАЙПЛАЙНУ ---")
    model = MedicalReportGenerator()

    # Створюємо фейкову картинку (1 рентген)
    dummy_image = torch.randn(1, 3, 224, 224)

    # Створюємо фейковий текст від лікаря
    sample_text = "The heart size is normal. No pneumonia."
    # Перекладаємо текст у цифри (токени), які розуміє GPT-2
    tokens = model.tokenizer(sample_text, return_tensors="pt")

    print("\nПропускаємо картинку та текст через нейромережу...")
    # Робимо тестовий прогін
    loss = model(dummy_image, tokens['input_ids'], tokens['attention_mask'])

    print(f"\n✅ УСПІХ! Нейромережа з'єдналася. Поточна помилка (Loss) генерації: {loss.item():.4f}")
    print("Архітектура готова до навчання на нашому мультимодальному датасеті!")