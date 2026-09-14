import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main import MIMICDataset, get_transforms, preprocess_labels
from cv_model import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


def train_asl(model_name='densenet121', num_epochs=12, batch_size=16, lr=1e-4, weight_decay=1e-4, dropout=0.2):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[1/4] Training CV MODEL: {model_name.upper()}")
    print(f"Parameters: LR={lr} | WD={weight_decay} | Dropout={dropout} | Epochs={num_epochs} | Batch={batch_size}")

    weights_dir = os.path.join(project_root, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    best_weights_path = os.path.join(weights_dir, f'best_{model_name}.pth')

    train_csv = os.path.join(project_root, 'data', 'strict_train.csv')
    val_csv = os.path.join(project_root, 'data', 'strict_val.csv')

    train_df = preprocess_labels(pd.read_csv(train_csv))
    val_df = preprocess_labels(pd.read_csv(val_csv))

    train_dataset = MIMICDataset(train_df, image_dir=project_root, transform=get_transforms(is_train=True))
    val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    positives = train_df[ALL_LABELS].sum().values
    negatives = len(train_df) - positives
    pos_weight = negatives / (positives + 1e-5)
    pos_weight_tensor = torch.clamp(torch.tensor(pos_weight, dtype=torch.float32).to(device), max=2.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=True, dropout=dropout).to(device)

    for param in model.backbone.parameters(): param.requires_grad = False
    for param in model.classifier.parameters(): param.requires_grad = True

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr * 5, weight_decay=weight_decay)

    best_auroc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_auroc': []}
    unfrozen = False

    for epoch in range(num_epochs):
        if epoch == 2 and not unfrozen:
            print(f"\nFine-tuning the entire {model_name} model...")
            for param in model.parameters(): param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(num_epochs - 2), eta_min=1e-6)
            unfrozen = True

        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, leave=False, desc=f"{model_name} Ep {epoch + 1}/{num_epochs}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)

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

        avg_val = val_loss / len(val_loader)
        all_labels, all_preds = np.vstack(all_labels), np.vstack(all_preds)

        auroc_scores = [roc_auc_score(all_labels[:, i], all_preds[:, i]) for i in range(14) if
                        len(np.unique(all_labels[:, i])) > 1]
        mean_auroc = float(np.mean(auroc_scores)) if auroc_scores else 0.0

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        history['val_auroc'].append(mean_auroc)

        print(
            f"Epoch {epoch + 1:2d}/{num_epochs} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Mean AUROC: {mean_auroc:.4f}")

        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            torch.save(model.state_dict(), best_weights_path)
            # Duplicate to standard name for backend
            torch.save(model.state_dict(), os.path.join(weights_dir, 'strict_curriculum_weights.pth'))
            print(f"  Best AUROC: {best_auroc:.4f}")

        if unfrozen: scheduler.step()

    # Final test
    print("\nFinal test on hold-out set (10%)...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    model.eval()

    test_csv = os.path.join(project_root, 'data', 'strict_test.csv')
    test_df = preprocess_labels(pd.read_csv(test_csv))
    test_dataset = MIMICDataset(test_df, image_dir=project_root, transform=get_transforms(is_train=False))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_labels, test_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            test_labels.append(labels.numpy())
            test_preds.append(torch.sigmoid(model(images.to(device))).cpu().numpy())

    test_labels, test_preds = np.vstack(test_labels), np.vstack(test_preds)
    test_scores = [roc_auc_score(test_labels[:, i], test_preds[:, i]) for i in range(14) if
                   len(np.unique(test_labels[:, i])) > 1]

    history['final_test_auroc'] = float(np.mean(test_scores))
    print(f"Final Hold-out AUROC ({model_name}): {history['final_test_auroc']:.4f}")

    return history
