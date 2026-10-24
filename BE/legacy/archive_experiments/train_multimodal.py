import os
import cv2
import torch
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Імпортуємо аугментації та нашу модель
from mediscan.data.transforms import get_transforms
from multimodal_model import MedicalReportGenerator


# ==========================================
# 1. МУЛЬТИМОДАЛЬНИЙ ДАТАСЕТ
# ==========================================
class MultimodalDataset(Dataset):
    def __init__(self, csv_file, tokenizer, transform, max_length=128):
        self.df = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length
        self.image_dir = ".."

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- 1. ОБРОБКА КАРТИНКИ ---
        img_path = os.path.join(self.image_dir, row['jpg_path'])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Не знайдено фото: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image_tensor = augmented['image']

        # --- 2. ОБРОБКА ТЕКСТУ ---
        report = str(row['full_report'])
        # Токенізуємо текст (перетворюємо слова у цифри для GPT-2)
        encoded = self.tokenizer(
            report,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )

        # squeeze(0) знімає зайвий вимір, який додає tokenizer
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)

        return image_tensor, input_ids, attention_mask


# ==========================================
# 2. ТРЕНУВАЛЬНИЙ ЦИКЛ
# ==========================================
def train_multimodal():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n--- НАВЧАННЯ AI-РАДІОЛОГА (Генерація тексту) ---")
    print(f"Пристрій: {device}")

    # Завантажуємо модель
    model = MedicalReportGenerator(encoder_weights_path='../weights/advanced_weights.pth').to(device)

    # ❗ ЗАМОРОЗКА ОЧЕЙ (Вчимо тільки міст і текст)
    print("Заморожуємо зоровий енкодер (DenseNet)...")
    for param in model.encoder.parameters():
        param.requires_grad = False

    # Створюємо датасети
    print("Завантаження даних...")
    # Використовуємо наш новий зшитий файл!
    dataset = MultimodalDataset('../data/multimodal_dataset.csv', model.tokenizer, transform=get_transforms(is_train=True))

    # Спліт на Train / Val (90% на 10%)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Batch size = 8 або 16 (GPT-2 жере багато пам'яті, якщо падає - зменш до 4)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # Оптимізатор ТІЛЬКИ для розморожених параметрів
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)

    num_epochs = 10
    best_loss = float('inf')

    for epoch in range(num_epochs):
        print(f"\n--- Епоха {epoch + 1}/{num_epochs} ---")

        # ТРЕНУВАННЯ
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, leave=False)
        for images, input_ids, attention_mask in loop:
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            optimizer.zero_grad()
            # Наш forward сам рахує Loss!
            loss = model(images, input_ids, attention_mask)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_description(f"Batch Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # ВАЛІДАЦІЯ
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, input_ids, attention_mask in val_loader:
                images = images.to(device)
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                loss = model(images, input_ids, attention_mask)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ЗБЕРЕЖЕННЯ
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), '../weights/multimodal_weights.pth')
            print("✅ Збережено нові ваги (multimodal_weights.pth)")


if __name__ == "__main__":
    train_multimodal()