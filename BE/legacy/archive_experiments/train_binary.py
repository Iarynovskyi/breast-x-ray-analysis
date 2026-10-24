import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np

from main_legacy import create_mini_mimic, preprocess_labels

from mediscan.data.dataset import MIMICDataset

from mediscan.data.transforms import get_transforms
from mediscan.models.classifier import MIMICDenseNet

# ВКАЗУЄМО, ЯКУ ХВОРОБУ ВЧИМО!
# Pleural Effusion знаходиться під індексом 9 у списку dataset.labels
TARGET_DISEASE_IDX = 9
TARGET_NAME = 'Pleural Effusion (Плевральний випіт)'


def train_binary_expert():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🌟 ТРЕНУВАННЯ ЕКСПЕРТА: {TARGET_NAME} 🌟")
    print(f"Пристрій: {device}")

    raw_df = create_mini_mimic()
    df = preprocess_labels(raw_df)

    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)

    train_dataset = MIMICDataset(train_df, image_dir="..", transform=get_transforms(is_train=True))
    val_dataset = MIMICDataset(val_df, image_dir="..", transform=get_transforms(is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # УВАГА! num_classes=1 (Бінарна класифікація: є хвороба чи ні)
    model = MIMICDenseNet(num_classes=1, pretrained=True).to(device)

    # Рахуємо вагу спеціально для ЦІЄЇ хвороби
    labels_cols = train_dataset.labels
    target_col = labels_cols[TARGET_DISEASE_IDX]
    positives = train_df[target_col].sum()
    negatives = len(train_df) - positives
    pos_weight = negatives / (positives + 1e-5)

    print(f"\nСтатистика для {TARGET_NAME}:")
    print(f"Хворих: {int(positives)} | Здорових: {int(negatives)} | Штраф: x{pos_weight:.1f}")

    # Передаємо вагу у Loss функцію
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    num_epochs = 15
    best_auroc = 0.0
    early_stopping_patience = 4
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Епоха {epoch + 1}/{num_epochs} [LR: {current_lr:.6f}] ---")

        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            # ВІДРІЗАЄМО ВСІ ІНШІ ХВОРОБИ, ЗАЛИШАЄМО ТІЛЬКИ ЦІЛЬОВУ
            target_labels = labels[:, TARGET_DISEASE_IDX].unsqueeze(1).to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, target_labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                target_labels = labels[:, TARGET_DISEASE_IDX].unsqueeze(1).to(device)

                outputs = model(images)
                loss = criterion(outputs, target_labels)
                val_loss += loss.item()

                all_labels.append(target_labels.cpu().numpy())
                all_preds.append(torch.sigmoid(outputs).cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        all_labels = np.vstack(all_labels)
        all_preds = np.vstack(all_preds)

        # Рахуємо AUROC тільки для однієї хвороби
        if len(np.unique(all_labels)) > 1:
            mean_auroc = roc_auc_score(all_labels, all_preds)
        else:
            mean_auroc = 0.0

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"AUROC для {TARGET_NAME}: {mean_auroc:.4f}")
        scheduler.step(mean_auroc)

        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            epochs_no_improve = 0
            # Зберігаємо ваги спеціально для цього експерта!
            torch.save(model.state_dict(), 'expert_pleural_effusion.pth')
            print("✅ Модель експерта збережена (expert_pleural_effusion.pth)")
        else:
            epochs_no_improve += 1
            print(f"⚠️ Метрика не покращується {epochs_no_improve} епох(у) підряд.")
            if epochs_no_improve >= early_stopping_patience:
                print(f"\n🛑 Спрацював Early Stopping! Найкращий AUROC: {best_auroc:.4f}")
                break


if __name__ == "__main__":
    train_binary_expert()