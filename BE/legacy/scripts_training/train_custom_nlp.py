import os
import sys
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# Налаштовуємо шляхи
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from mediscan.paths import get_paths  # noqa: E402

_P = get_paths()  # фаза 5: дані/знімки/рани за новими шляхами

# 💡 Нові оновлені імпорти!
from mediscan.data.transforms import get_transforms
from mediscan.models.captioner import Vocabulary, CustomMedicalCaptioner
from mediscan.models.classifier import MIMICModel


class CustomMultimodalDataset(Dataset):
    def __init__(self, csv_file, vocab, transform):
        self.df = pd.read_csv(csv_file)
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(_P.image_path(row['jpg_path']))
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)['image']

        caption = str(row['full_report'])
        numericalized = [self.vocab.stoi["<SOS>"]] + self.vocab.numericalize(caption)
        return image, torch.tensor(numericalized)


class MyCollate:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = torch.cat([item[0].unsqueeze(0) for item in batch], dim=0)
        targets = pad_sequence([item[1] for item in batch], batch_first=True, padding_value=self.pad_idx)
        return imgs, targets


def train_nlp(num_epochs=10, model_name='densenet121', encoder_weights_path=None, run_dir=None):
    """
    encoder_weights_path: ваги CV-енкодера (за замовчуванням — чемпіон з weights/champion.json).
    run_dir: куди зберегти ваги NLP (run_dir/nlp.pth). Спільний weights/custom_nlp_weights.pth
             більше не перезаписується (P0-1).
    """
    from datetime import datetime
    if encoder_weights_path is None:
        from mediscan.models.registry import load_champion, champion_weights_path
        champ = load_champion()
        if champ['arch'] != model_name:
            raise ValueError(f"Чемпіон — {champ['arch']}, а model_name={model_name}. Передай encoder_weights_path явно.")
        encoder_weights_path = champion_weights_path(champ)
    if run_dir is None:
        run_dir = str(_P.runs_root / f"nlp_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    save_path = os.path.join(run_dir, 'nlp.pth')
    if os.path.exists(save_path):
        raise FileExistsError(save_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[3/4] 📝 ТРЕНУВАННЯ МОВНОГО ДЕКОДЕРА (LSTM SCRIBE) ДЛЯ {model_name.upper()}...")

    csv_path = str(_P.nlp('multimodal_dataset.csv'))
    df = pd.read_csv(csv_path)
    existing_files = df['jpg_path'].apply(lambda x: _P.image_path(x).exists())
    df = df[existing_files].copy()

    vocab = Vocabulary(freq_threshold=3)
    vocab.build_vocabulary(df['full_report'].tolist())

    # 💡 Враховуємо XRV специфіку:
    is_xrv = (model_name == 'xrv_densenet121')
    dataset = CustomMultimodalDataset(
        csv_file=csv_path,
        vocab=vocab,
        transform=get_transforms(is_train=True, is_xrv=is_xrv)
    )
    pad_idx = vocab.stoi["<PAD>"]

    train_size = int(0.9 * len(dataset))
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=MyCollate(pad_idx=pad_idx))
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=MyCollate(pad_idx=pad_idx))

    # Передаємо model_name у модель, щоб вона сама виставила правильний розмір (1024 або 2048)
    print(f"Енкодер: {model_name} <- {encoder_weights_path}")
    model = CustomMedicalCaptioner(256, 512, len(vocab), encoder_weights_path, model_name=model_name).to(device)

    # Заморожуємо зір, вчимо лише міст і текст
    for param in model.encoder.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)

    nlp_history = {'train_loss': [], 'val_loss': []}

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, leave=False, desc=f"NLP Ep {epoch + 1}/{num_epochs}")
        for images, captions in loop:
            images, captions = images.to(device), captions.to(device)
            optimizer.zero_grad()
            outputs = model(images, captions)
            loss = criterion(outputs.reshape(-1, outputs.shape[2]), captions.reshape(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, captions in val_loader:
                images, captions = images.to(device), captions.to(device)
                outputs = model(images, captions)
                val_loss += criterion(outputs.reshape(-1, outputs.shape[2]), captions.reshape(-1)).item()

        avg_val = val_loss / len(val_loader)
        nlp_history['train_loss'].append(avg_train)
        nlp_history['val_loss'].append(avg_val)

        print(f"NLP Епоха {epoch + 1:2d}: Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

    torch.save(model.state_dict(), save_path)
    nlp_history['weights_path'] = save_path
    nlp_history['encoder_weights_path'] = encoder_weights_path
    nlp_history['vocab_size'] = len(vocab)
    # Конфіг для API (формат як models/nlp/nlp_config.json)
    import json
    with open(os.path.join(run_dir, 'nlp_config.json'), 'w', encoding='utf-8') as f:
        json.dump({'weights': os.path.relpath(save_path, project_root).replace('\\', '/'),
                   'encoder_arch': model_name, 'encoder_weights': encoder_weights_path,
                   'embed_size': 256, 'hidden_size': 512, 'vocab_size': len(vocab),
                   'vocab_source': 'data/processed/nlp/multimodal_dataset.csv', 'vocab_freq_threshold': 3}, f, indent=4)
    print(f"✅ Ваги мовної моделі збережено: {save_path}")

    return nlp_history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='convnext_tiny', help="Model architecture")
    parser.add_argument('--epochs', type=int, default=10, help="Number of epochs for NLP")
    parser.add_argument('--encoder-weights', default=None, help="Ваги CV-енкодера (дефолт: чемпіон)")
    parser.add_argument('--run-dir', default=None, help="Куди зберегти nlp.pth")
    args = parser.parse_args()

    train_nlp(num_epochs=args.epochs, model_name=args.model,
              encoder_weights_path=args.encoder_weights, run_dir=args.run_dir)