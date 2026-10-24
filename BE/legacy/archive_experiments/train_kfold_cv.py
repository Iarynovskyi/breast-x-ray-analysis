import sys
import os
import json

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from tqdm import tqdm

from mediscan.data.dataset import MIMICDataset

from mediscan.data.transforms import get_transforms

from main_legacy import preprocess_labels
from mediscan.models.classifier import MIMICDenseNet

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def train_kfold():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🔄 СТАРТ 5-FOLD КРОС-ВАЛІДАЦІЇ (ЧИСТІ ДАНІ БЕЗ ДУБЛЮВАННЯ)")
    print(f"Пристрій: {device}")

    # 1. Завантажуємо ЧИСТІ реальні наявні фото
    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df = pd.read_csv(csv_path)
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].reset_index(drop=True)
    df = preprocess_labels(df)

    print(f"Усього чистих фотографій: {len(df)}")

    # 2. Налаштовуємо K-Fold (5 фолдів)
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    fold_results = []
    history = {'fold_auroc': [], 'avg_train_loss': [], 'avg_val_loss': []}

    weights_dir = os.path.join(project_root, 'weights')
    os.makedirs(weights_dir, exist_ok=True)

    # === ЦИКЛ ПО 5 ФОЛДАХ ===
    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"\n{'=' * 50}")
        print(f"🌀 ФОЛД {fold + 1}/{k_folds}")
        print(f"{'=' * 50}")

        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()

        # Розраховуємо математичний штраф (pos_weight) БЕЗ дублювання картинок!
        positives = train_df[ALL_LABELS].sum().values
        negatives = len(train_df) - positives
        pos_weight = negatives / (positives + 1e-5)
        pos_weight_tensor = torch.clamp(torch.tensor(pos_weight, dtype=torch.float32).to(device), max=3.0)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        train_dataset = MIMICDataset(train_df, image_dir=project_root, transform=get_transforms(is_train=True))
        val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        # Свіжа модель на кожен фолд!
        model = MIMICDenseNet(num_classes=14, pretrained=True).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

        num_epochs = 4  # 4 епохи на фолд більш ніж достатньо
        best_fold_auroc = 0.0

        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0

            loop = tqdm(train_loader, leave=False)
            for images, labels in loop:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            # Валідація
            model.eval()
            val_loss = 0.0
            all_labels, all_preds = [], []

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

                    all_labels.append(labels.cpu().numpy())
                    all_preds.append(torch.sigmoid(outputs).cpu().numpy())

            avg_val_loss = val_loss / len(val_loader)
            all_labels, all_preds = np.vstack(all_labels), np.vstack(all_preds)

            auroc_scores = []
            for i in range(14):
                if len(np.unique(all_labels[:, i])) > 1:
                    score = roc_auc_score(all_labels[:, i], all_preds[:, i])
                    auroc_scores.append(score)

            mean_auroc = np.mean(auroc_scores) if auroc_scores else 0.0

            print(
                f"Фолд {fold + 1} | Епоха {epoch + 1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val AUROC: {mean_auroc:.4f}")

            if mean_auroc > best_fold_auroc:
                best_fold_auroc = mean_auroc
                # Якщо це найкращий фолд взагалі, зберігаємо ваги
                if fold == 0 or mean_auroc > max(history['fold_auroc'] if history['fold_auroc'] else [0]):
                    torch.save(model.state_dict(), os.path.join(weights_dir, 'kfold_best_weights.pth'))

        fold_results.append(best_fold_auroc)
        history['fold_auroc'].append(best_fold_auroc)
        history['avg_train_loss'].append(avg_train_loss)
        history['avg_val_loss'].append(avg_val_loss)

    final_kfold_auroc = np.mean(fold_results)
    history['final_kfold_auroc'] = final_kfold_auroc

    print(f"\n{'=' * 60}")
    print(f"🏆 5-FOLD КРОС-ВАЛІДАЦІЯ ЗАВЕРШЕНА!")
    print(f"Результати по фолдах: {[round(r, 4) for r in fold_results]}")
    print(f"🌟 ЧЕСНИЙ СЕРЕДНІЙ K-FOLD AUROC: {final_kfold_auroc:.4f}")
    print(f"{'=' * 60}")

    # Зберігаємо історію
    history_json = os.path.join(project_root, 'data', 'kfold_history.json')
    with open(history_json, 'w') as f:
        json.dump(history, f, indent=4)


if __name__ == "__main__":
    train_kfold()