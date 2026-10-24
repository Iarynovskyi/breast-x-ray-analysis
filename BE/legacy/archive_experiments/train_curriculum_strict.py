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

PHASES = [
    ['Support Devices'],
    ['Support Devices', 'Pleural Effusion', 'Atelectasis'],
    ['Support Devices', 'Pleural Effusion', 'Atelectasis', 'Lung Opacity', 'Cardiomegaly', 'Edema', 'Pneumonia'],
    [d for d in ALL_LABELS if d != 'No Finding']
]


def train_strict(epochs_per_phase=3):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[1/4] 🏋️ ТРЕНУВАННЯ CV МОДЕЛІ (CURRICULUM STRICT)...")

    weights_dir = os.path.join(project_root, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    best_weights_path = os.path.join(weights_dir, 'strict_curriculum_weights.pth')

    val_csv = os.path.join(project_root, 'data', 'strict_val.csv')
    val_df = preprocess_labels(pd.read_csv(val_csv))
    val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = MIMICDenseNet(num_classes=14, pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_auroc_phase4 = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_auroc': []}

    for phase_idx, active_diseases in enumerate(PHASES):
        print(f"\n--- Фаза {phase_idx + 1}/4 (Активних хвороб: {len(active_diseases)}) ---")

        mask = [1.0 if (label in active_diseases or label == 'No Finding') else 0.0 for label in ALL_LABELS]
        mask_tensor = torch.tensor(mask, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(weight=mask_tensor)

        train_csv = os.path.join(project_root, 'data', f'strict_phase_{phase_idx + 1}.csv')
        train_df = preprocess_labels(pd.read_csv(train_csv))
        train_dataset = MIMICDataset(train_df, image_dir=project_root, transform=get_transforms(is_train=True))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        for epoch in range(epochs_per_phase):
            model.train()
            train_loss = 0.0

            loop = tqdm(train_loader, leave=False, desc=f"Ep {epoch + 1}/{epochs_per_phase}")
            for images, labels in loop:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            model.eval()
            val_loss = 0.0
            all_labels, all_preds = [], []

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    val_loss += criterion(outputs, labels).item()
                    all_labels.append(labels.cpu().numpy())
                    all_preds.append(torch.sigmoid(outputs).cpu().numpy())

            avg_val_loss = val_loss / len(val_loader)
            all_labels, all_preds = np.vstack(all_labels), np.vstack(all_preds)

            auroc_scores = []
            for i, disease in enumerate(ALL_LABELS):
                if disease in active_diseases or disease == 'No Finding':
                    if len(np.unique(all_labels[:, i])) > 1:
                        score = roc_auc_score(all_labels[:, i], all_preds[:, i])
                        auroc_scores.append(score)

            mean_auroc = np.mean(auroc_scores) if auroc_scores else 0.0

            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_auroc'].append(mean_auroc)

            print(
                f"Епоха {len(history['train_loss'])}: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | AUROC: {mean_auroc:.4f}")

            # ❗ Зберігаємо ваги суто на 4 фазі, як ми й домовились!
            if phase_idx == 3:
                if mean_auroc > best_auroc_phase4:
                    best_auroc_phase4 = mean_auroc
                    torch.save(model.state_dict(), best_weights_path)
            else:
                torch.save(model.state_dict(), best_weights_path)

        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.75

    # ФІНАЛЬНИЙ ІСПИТ (HOLD-OUT TEST)
    print("\n🔍 Проведення фінального тесту (Hold-out 10%)...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    model.eval()

    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = preprocess_labels(pd.read_csv(test_csv))
    test_dataset = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    test_labels, test_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            test_labels.append(labels.numpy())
            test_preds.append(torch.sigmoid(model(images.to(device))).cpu().numpy())

    test_labels, test_preds = np.vstack(test_labels), np.vstack(test_preds)
    test_scores = [roc_auc_score(test_labels[:, i], test_preds[:, i]) for i in range(14) if
                   len(np.unique(test_labels[:, i])) > 1]

    history['final_test_auroc'] = float(np.mean(test_scores))
    print(f"🎯 Фінальний Hold-out AUROC: {history['final_test_auroc']:.4f}")

    return history


if __name__ == "__main__":
    train_strict()