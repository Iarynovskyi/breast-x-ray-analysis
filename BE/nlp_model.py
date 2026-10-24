import os
import sys
import torch
import torch.nn as nn
from collections import Counter

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir
sys.path.append(project_root)

from cv_model import MIMICModel


class Vocabulary:
    def __init__(self, freq_threshold=3):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list):
        print("Будуємо власний словник з текстів лікарів...")
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in sentence.lower().replace('.', ' .').replace(',', ' ,').split():
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1
        print(f"Словник створено! Унікальних слів: {len(self.itos)}")

    def numericalize(self, text):
        tokenized_text = text.lower().replace('.', ' .').replace(',', ' ,').split()
        return [self.stoi["<SOS>"]] + \
            [self.stoi.get(word, self.stoi["<UNK>"]) for word in tokenized_text] + \
            [self.stoi["<EOS>"]]


class RNNDecoder(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(RNNDecoder, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, combined_features, captions):
        embeddings = self.embed(captions[:, :-1])
        embeddings = torch.cat((combined_features.unsqueeze(1), embeddings), dim=1)
        lstm_out, _ = self.lstm(embeddings)
        outputs = self.linear(lstm_out)
        return outputs


class CustomMedicalCaptioner(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, encoder_weights_path=None, model_name='densenet121'):
        super(CustomMedicalCaptioner, self).__init__()
        self.model_name = model_name

        # 1. Зоровий енкодер. encoder_weights_path=None -> ваги прийдуть разом з повним
        #    state_dict NLP-моделі (інференс). strict=True: невідповідність архітектури має падати,
        #    а не мовчки лишати енкодер випадковим.
        self.encoder = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
        if encoder_weights_path is not None:
            self.encoder.load_state_dict(torch.load(encoder_weights_path, map_location='cpu', weights_only=True),
                                         strict=True)

        # 💡 Чіткі розмірності ознак:
        FEATURE_DIMS = {
            'densenet121': 1024,
            'xrv_densenet121': 1024,
            'resnet50': 2048,
            'efficientnet_b0': 1280,
            'convnext_tiny': 768
        }
        if hasattr(self.encoder, 'backbone') and hasattr(self.encoder.backbone, 'num_features'):
            encoder_out_features = self.encoder.backbone.num_features
        else:
            encoder_out_features = FEATURE_DIMS.get(model_name, 768 if 'convnext' in model_name else 1024)

        print(f"🤖 NLP модуль успішно адаптувався під {model_name}: вихідний розмір = {encoder_out_features}")

        # 2. Проекція (768 + 14 = 782) та декодер
        self.feature_projection = nn.Linear(encoder_out_features + 14, embed_size)
        self.decoder = RNNDecoder(embed_size, hidden_size, vocab_size)

    def extract_visual_features(self, images):
        """ Використовуємо універсальний метод із cv_model.py """
        return self.encoder.get_pooled_features(images)

    def forward(self, images, captions):
        cv_logits = self.encoder(images)
        cv_probs = torch.sigmoid(cv_logits)

        visual_features = self.extract_visual_features(images)

        combined_features = torch.cat((visual_features, cv_probs), dim=1)
        mapped_features = self.feature_projection(combined_features)

        outputs = self.decoder(mapped_features, captions)
        return outputs