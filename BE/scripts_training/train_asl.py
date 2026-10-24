import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from main import MIMICDataset, get_transforms, load_and_clean_labels, masked_auroc_per_class
from cv_model import MIMICModel

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]

class AsymmetricLossOptimized(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8):
        super(AsymmetricLossOptimized, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        # x: logits, y: targets (0 or 1)
        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos

        # Асиметричний margin (відсікає легкі нулі)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss = -one_sided_w * (los_pos + los_neg)
        else:
            loss = -(los_pos + los_neg)

        return loss

def train_asl(model_name='xrv_densenet121', num_epochs=15, batch_size=16, lr=5e-5,
              weight_decay=1e-4, dropout=0.2, seed=42, freeze_backbone_always=False,
              run_dir=None, limit=None):
    """
    run_dir: папка рану (data/experiments/run_XXX). Найкращі ваги -> run_dir/best.pth.
             Обов'язкова: спільний файл у weights/ більше не перезаписується (P0-1).
    limit:   взяти лише перші N рядків train/val/test (швидкий smoke-test).
    """
    if run_dir is None:
        raise ValueError("train_asl: передай run_dir (ваги зберігаються в run_dir/best.pth)")
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random; random.seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[1/4] 🚀 ЧИСТЕ ТРЕНУВАННЯ (Maskable BCE + Linear Probing)")
    print(f"Модель: {model_name.upper()} | Base LR={lr} | Епох: {num_epochs}")

    os.makedirs(run_dir, exist_ok=True)
    best_weights_path = os.path.join(run_dir, 'best.pth')
    if os.path.exists(best_weights_path):
        raise FileExistsError(f"{best_weights_path} уже існує — новий ран має писати в нову папку")

    train_df = load_and_clean_labels(os.path.join(project_root, 'data', 'strict_train.csv'))
    val_df = load_and_clean_labels(os.path.join(project_root, 'data', 'strict_val.csv'))
    if limit:
        train_df, val_df = train_df.head(limit).copy(), val_df.head(limit).copy()

    is_xrv = (model_name == 'xrv_densenet121')
    train_dataset = MIMICDataset(train_df, image_dir=project_root,
                                 transform=get_transforms(is_train=True, is_xrv=is_xrv))
    val_dataset = MIMICDataset(val_df, image_dir=project_root, transform=get_transforms(is_train=False, is_xrv=is_xrv))

    # ❗ ПРИСКОРЕННЯ: Вмикаємо багатопотоковість для Mac
    num_workers = 2 if sys.platform == 'win32' else min(6, os.cpu_count() or 0)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True,  persistent_workers=(num_workers > 0),
                              prefetch_factor=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=True, persistent_workers=(num_workers > 0),
                            prefetch_factor=4 if num_workers > 0 else None)
    # Рахуємо ваги класів, ігноруючи -1 (невизначеності)
    valid_positives = (train_df[ALL_LABELS] == 1.0).sum().values
    valid_negatives = (train_df[ALL_LABELS] == 0.0).sum().values
    pos_weight = np.sqrt(valid_negatives / (valid_positives + 1e-5))
    pos_weight_tensor = torch.clamp(torch.tensor(pos_weight, dtype=torch.float32).to(device), min=1.0, max=2.0)

    model = MIMICModel(model_name=model_name, num_classes=14, pretrained=True, dropout=dropout).to(device)

    print("\nПрогрів класифікатора (Епохи 1-2)...")
    for param in model.backbone.parameters(): param.requires_grad = False
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr * 5, weight_decay=weight_decay)

    best_auroc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_auroc': []}
    unfrozen = False
    scheduler = None
    patience = 4
    epochs_without_improvement = 0
    asl_params = dict(gamma_neg=3, gamma_pos=0, clip=0.05)
    criterion = AsymmetricLossOptimized(**asl_params)
    accum_steps = 4
    warmup_epochs = 2
    bb_lr_mult = 0.15 if 'convnext' in model_name else 0.35
    bb_wd = weight_decay * 10 if 'convnext' in model_name else weight_decay
    eta_min = 1e-5

    # Повний конфіг рану — потрапляє в metrics.json
    history['config'] = {
        'model_name': model_name, 'num_epochs': num_epochs, 'batch_size': batch_size,
        'accum_steps': accum_steps, 'effective_batch': batch_size * accum_steps,
        'lr_head': lr, 'lr_head_warmup': lr * 5, 'lr_backbone': lr * bb_lr_mult, 'bb_lr_mult': bb_lr_mult,
        'weight_decay_head': weight_decay, 'weight_decay_backbone': bb_wd,
        'scheduler': f'CosineAnnealingLR(T_max={num_epochs - warmup_epochs}, eta_min={eta_min})',
        'warmup_epochs_linear_probe': warmup_epochs, 'dropout': dropout, 'seed': seed,
        'loss': 'ASL', 'asl_params': asl_params, 'uncertain_labels': 'U-Ignore (mask -1)',
        'early_stop_patience': patience, 'img_size': 256, 'is_xrv': is_xrv,
        'transforms_train': repr(train_dataset.transform), 'limit': limit,
    }

    for epoch in range(num_epochs):
        if epoch == warmup_epochs and not unfrozen:
            print("\n🔥 Розморожуємо Backbone для Fine-Tuning (дискримінативні LR)...")
            for param in model.parameters(): param.requires_grad = True
            optimizer = optim.AdamW([
                {'params': model.backbone.parameters(), 'lr': lr * bb_lr_mult, 'weight_decay': bb_wd},
                {'params': model.classifier.parameters(), 'lr': lr, 'weight_decay': weight_decay},
            ])
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(num_epochs - warmup_epochs), eta_min=eta_min)
            unfrozen = True

        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, leave=False, desc=f"Ep {epoch + 1}/{num_epochs}")

        optimizer.zero_grad()

        for batch_idx, (images, labels) in enumerate(loop):
            images, labels = images.to(device), labels.to(device)

            mask = (labels != -1).float()
            clean_labels = torch.where(labels == -1, torch.zeros_like(labels), labels)

            outputs = model(images)

            loss = criterion(outputs, clean_labels)
            loss = (loss * mask).sum() / mask.sum().clamp(min=1)

            loss = loss / accum_steps
            loss.backward()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * accum_steps

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_labels, all_preds = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                mask = (labels != -1).float()
                clean_labels = torch.where(labels == -1, torch.zeros_like(labels), labels)

                outputs = model(images)
                loss = criterion(outputs, clean_labels)
                val_loss += ((loss * mask).sum() / mask.sum().clamp(min=1)).item()

                # Зберігаємо для AUROC тільки впевнені мітки (відкидаємо -1)
                all_labels.append(labels.cpu().numpy())
                all_preds.append(torch.sigmoid(outputs).cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        all_labels, all_preds = np.vstack(all_labels), np.vstack(all_preds)

        from main import masked_auroc_per_class
        per_class = masked_auroc_per_class(all_labels, all_preds, ALL_LABELS)
        auroc_scores = [v for v in per_class.values() if v is not None]
        mean_auroc = np.mean(auroc_scores) if auroc_scores else 0.0

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_auroc'].append(mean_auroc)

        print(
            f"Епоха {epoch + 1:2d}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Mean AUROC: {mean_auroc:.4f}")

        # ЗБЕРЕЖЕННЯ НАЙКРАЩОЇ МОДЕЛІ (Без SWA)
        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            torch.save(model.state_dict(), best_weights_path)
            print(f"  ⭐ Збережено рекорд AUROC: {best_auroc:.4f}")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\n⏹️ Early stopping: {patience} епохи без покращення val AUROC")
                break

        if unfrozen and scheduler is not None: scheduler.step()

    # ФІНАЛЬНИЙ ТЕСТ НА 10%
    print("\n🔍 Фінальний іспит на сліпих 10% (Hold-out Test)...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
    model.eval()

    test_df = load_and_clean_labels(os.path.join(project_root, 'data', 'strict_test.csv'))
    if limit:
        test_df = test_df.head(limit).copy()
    test_dataset = MIMICDataset(test_df, image_dir=project_root,
                                transform=get_transforms(is_train=False, is_xrv=is_xrv))
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    test_labels, test_preds = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            test_labels.append(labels.numpy())  # оригінальні мітки, з -1
            test_preds.append(torch.sigmoid(outputs).cpu().numpy())

    test_labels, test_preds = np.vstack(test_labels), np.vstack(test_preds)
    from main import masked_auroc_per_class
    per_class_test = masked_auroc_per_class(test_labels, test_preds, ALL_LABELS)
    test_scores = [v for v in per_class_test.values() if v is not None]

    history['final_test_auroc'] = float(np.mean(test_scores))
    history['per_class_test_auroc'] = per_class_test  # ← зберігай, знадобиться для таблиці в дипломі
    history['best_val_auroc'] = float(best_auroc)
    history['best_weights_path'] = best_weights_path
    print("\n📊 Per-class Test AUROC:")
    for name, val in per_class_test.items():
        print(f"  {name:<28}: {val:.4f}" if val is not None else f"  {name:<28}: н/д")

    return history