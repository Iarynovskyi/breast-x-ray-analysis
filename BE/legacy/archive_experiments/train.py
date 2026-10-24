import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score
import numpy as np

from main_legacy import create_mini_mimic, preprocess_labels

from mediscan.data.dataset import MIMICDataset

from mediscan.data.transforms import get_transforms
from mediscan.models.classifier import MIMICDenseNet


def train_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")

    raw_df = create_mini_mimic()
    df = preprocess_labels(raw_df)

    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)

    train_dataset = MIMICDataset(train_df, image_dir="..", transform=get_transforms(is_train=True))
    val_dataset = MIMICDataset(val_df, image_dir="..", transform=get_transforms(is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = MIMICDenseNet(num_classes=14, pretrained=True).to(device)

    labels_cols = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
        'Lung Opacity', 'No Finding', 'Pleural Effusion',
        'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
    ]

    positives = train_df[labels_cols].sum().values
    negatives = len(train_df) - positives

    pos_weight = negatives / (positives + 1e-5)
    pos_weight_tensor = torch.clamp(torch.tensor(pos_weight, dtype=torch.float32).to(device), max=3.0)

    print("\n--- Розраховані штрафи для рідкісних хвороб ---")
    for name, weight in zip(labels_cols, pos_weight):
        print(f"{name}: x{weight:.1f}")
    print("-----------------------------------------------\n")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.2, patience=2
    )

    num_epochs = 15
    best_auroc = 0.0
    writer = SummaryWriter('../runs/mimic_experiment_1')

    early_stopping_patience = 3
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Епоха {epoch + 1}/{num_epochs} [LR: {current_lr:.6f}] ---")

        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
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
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                all_labels.append(labels.cpu().numpy())
                all_preds.append(torch.sigmoid(outputs).cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        all_labels = np.vstack(all_labels)
        all_preds = np.vstack(all_preds)

        try:
            auroc_scores = []
            for i in range(14):
                if len(np.unique(all_labels[:, i])) > 1:
                    score = roc_auc_score(all_labels[:, i], all_preds[:, i])
                    auroc_scores.append(score)

            mean_auroc = np.mean(auroc_scores) if auroc_scores else 0.0
        except Exception as e:
            print(f"Помилка розрахунку AUROC: {e}")
            mean_auroc = 0.0

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Mean AUROC: {mean_auroc:.4f}")
        scheduler.step(mean_auroc)

        writer.add_scalars('Loss', {'Train': avg_train_loss, 'Validation': avg_val_loss}, epoch)
        writer.add_scalar('Metric/Mean_AUROC', mean_auroc, epoch)

        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            epochs_no_improve = 0
            torch.save(model.state_dict(), 'baseline_weights.pth')
            print("✅ Модель збережена (baseline_weights.pth)")
        else:
            epochs_no_improve += 1
            print(f"⚠️ Метрика не покращується {epochs_no_improve} епох(у) підряд.")

            if epochs_no_improve >= early_stopping_patience:
                print(f"\n🛑 Спрацював Early Stopping! Тренування зупинено на епосі {epoch + 1}.")
                print(f"Найкращий результат (AUROC): {best_auroc:.4f}")
                break

    writer.close()


if __name__ == "__main__":
    train_model()