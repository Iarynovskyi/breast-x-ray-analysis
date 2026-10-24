"""MIMICModel: timm-бекбон (або XRV DenseNet-121) + Dropout + Linear на 14 міток CheXpert."""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from mediscan.constants import LABELS

ALL_LABELS = list(LABELS)  # сумісність зі старим кодом (cv_model.ALL_LABELS)


class MIMICModel(nn.Module):
    def __init__(self, model_name="densenet121", num_classes=14, pretrained=True, dropout=0.2, drop_path_rate=None):
        """drop_path_rate=None зберігає стару поведінку: 0.25 для convnext, без drop path для інших."""
        super().__init__()
        self.model_name = model_name

        if model_name == "xrv_densenet121":
            print("🏥 Завантаження медичних ваг TorchXRayVision (DenseNet-121 ALL)...")
            import torchxrayvision as xrv

            self.xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all")
            self.backbone = self.xrv_model.features
            in_features = 1024

            self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))

            xrv_pathologies = list(self.xrv_model.pathologies)

            name_map = {"Pleural Effusion": "Effusion"}

            copied_count = 0
            with torch.no_grad():
                for our_idx, our_name in enumerate(ALL_LABELS):
                    target_xrv_name = name_map.get(our_name, our_name)
                    if target_xrv_name in xrv_pathologies:
                        xrv_idx = xrv_pathologies.index(target_xrv_name)
                        self.classifier[1].weight[our_idx] = self.xrv_model.classifier.weight[xrv_idx]
                        self.classifier[1].bias[our_idx] = self.xrv_model.classifier.bias[xrv_idx]
                        copied_count += 1

            print(f"✅ [Warm-Start] Успішно перенесено готові ваги для {copied_count}/14 патологій з TorchXRayVision!")
        else:
            self.xrv_model = None
            if drop_path_rate is None:
                kwargs = {"drop_path_rate": 0.25} if "convnext" in model_name else {}
            else:
                kwargs = {"drop_path_rate": float(drop_path_rate)}
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, **kwargs)
            in_features = self.backbone.num_features

            # Для XRV класифікатор уже створено й ініціалізовано warm-start вагами вище.
            # Раніше цей блок стояв поза else і затирав warm-start (P0-2).
            self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))

    def get_pooled_features(self, x):
        if self.model_name == "xrv_densenet121":
            x_gray = x[:, 0:1, :, :].float()
            x_xrv = (x_gray / 255.0) * 2048.0 - 1024.0
            features = self.backbone(x_xrv)
            features = F.relu(features, inplace=True)
        else:
            features = self.backbone(x)
        return F.adaptive_avg_pool2d(features, (1, 1)).flatten(1) if features.dim() > 2 else features

    def forward(self, x):
        if self.model_name == "xrv_densenet121":
            x_gray = x[:, 0:1, :, :].float()  # uint8 -> float
            x_xrv = (x_gray / 255.0) * 2048.0 - 1024.0

            assert -1100 <= x_xrv.min() <= 0 and 0 <= x_xrv.max() <= 1100, (
                f"XRV range broken: [{x_xrv.min():.1f}, {x_xrv.max():.1f}]"
            )

            features = self.backbone(x_xrv)

            # ❗ ФІКС: Повертаємо загублений ReLU перед пулінгом!
            features = F.relu(features, inplace=True)

            features = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
            logits = self.classifier(features)
            return logits

        else:
            features = self.backbone(x)
            logits = self.classifier(features)
            return logits


MIMICDenseNet = MIMICModel
