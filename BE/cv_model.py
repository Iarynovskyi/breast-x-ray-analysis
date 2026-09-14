# import torch
# import torch.nn as nn
# import timm
#
#
# class MIMICDenseNet(nn.Module):
#     def __init__(self, num_classes=14, pretrained=True):
#         super(MIMICDenseNet, self).__init__()
#
#         self.model = timm.create_model('densenet121', pretrained=pretrained)
#
#         in_features = self.model.classifier.in_features
#
#         self.model.classifier = nn.Sequential(
#             nn.Dropout(p=0.3),
#             nn.Linear(in_features, num_classes)
#         )
#
#     def forward(self, x):
#         return self.model(x)
#
#
#
# if __name__ == "__main__":
#     print("Ініціалізація моделі DenseNet121...")
#     model = MIMICDenseNet(num_classes=14, pretrained=True)
#
#     dummy_input = torch.randn(2, 3, 224, 224)
#
#     print("Пропускаємо тестовий тензор через модель...")
#     logits = model(dummy_input)
#
#     print(f"\nФормат вхідного тензора (зображення): {dummy_input.shape}")
#     print(f"Формат вихідного тензора (логіти):     {logits.shape} (Очікується: Batch, 14)")
#
#     if logits.shape == torch.Size([2, 14]):
#         print("✅ Acceptance Criteria виконано: Модель приймає зображення і видає логіти для 14 класів!")

import torch
import torch.nn as nn
import timm


class MIMICModel(nn.Module):
    def __init__(self, model_name='densenet121', num_classes=14, pretrained=True, dropout=0.2):
        super(MIMICModel, self).__init__()
        self.model_name = model_name

        # Завантажуємо будь-яку архітектуру (densenet121, resnet50, efficientnet_b0 тощо)
        # num_classes=0 автоматично видає нам чистий вектор ознак без старого класифікатора!
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        # timm сам знає розмірність ознак будь-якої моделі (in_features)
        in_features = self.backbone.num_features

        # Наш універсальний класифікатор з регуляризацією
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


# Для зворотної сумісності зі старими скриптами
MIMICDenseNet = MIMICModel