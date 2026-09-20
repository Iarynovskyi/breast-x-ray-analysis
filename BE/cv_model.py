import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class MIMICModel(nn.Module):
    def __init__(self, model_name='densenet121', num_classes=14, pretrained=True, dropout=0.2):
        super(MIMICModel, self).__init__()
        self.model_name = model_name

        if model_name == 'xrv_densenet121':
            print("🏥 Завантаження медичних ваг TorchXRayVision (DenseNet-121 ALL)...")
            import torchxrayvision as xrv
            self.xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all")
            self.backbone = self.xrv_model.features
            in_features = 1024
        else:
            self.xrv_model = None
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            in_features = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def get_pooled_features(self, x):
        if self.model_name == 'xrv_densenet121':
            x_gray = x[:, 0:1, :, :].float()
            x_xrv = (x_gray / 255.0) * 2048.0 - 1024.0
            features = self.backbone(x_xrv)
            features = F.relu(features, inplace=True)
        else:
            features = self.backbone(x)
        return F.adaptive_avg_pool2d(features, (1, 1)).flatten(1) if features.dim() > 2 else features

    def forward(self, x):
        if self.model_name == 'xrv_densenet121':
            x_gray = x[:, 0:1, :, :].float()  # uint8 -> float
            x_xrv = (x_gray / 255.0) * 2048.0 - 1024.0

            assert -1100 <= x_xrv.min() <= 0 and 0 <= x_xrv.max() <= 1100, \
                f"XRV range broken: [{x_xrv.min():.1f}, {x_xrv.max():.1f}]"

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