import torch
import torch.nn as nn
import timm


class MIMICModel(nn.Module):
    def __init__(self, model_name='densenet121', num_classes=14, pretrained=True, dropout=0.2):
        super(MIMICModel, self).__init__()
        self.model_name = model_name

        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        in_features = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


MIMICDenseNet = MIMICModel
