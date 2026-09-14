import torch
import torch.nn as nn
from collections import Counter
from cv_model import MIMICModel


class Vocabulary:
    def __init__(self, freq_threshold=3):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in sentence.lower().replace('.', ' .').replace(',', ' ,').split():
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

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
    def __init__(self, embed_size, hidden_size, vocab_size, encoder_weights_path, model_name='densenet121'):
        super(CustomMedicalCaptioner, self).__init__()

        # 💡 Універсально завантажуємо ту модель, яку передали в пайплайн
        self.encoder = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
        self.encoder.load_state_dict(torch.load(encoder_weights_path, map_location='cpu', weights_only=True),
                                     strict=False)

        # Автоматично визначаємо розмір (DenseNet=1024, ResNet50=2048)
        with torch.no_grad():
            dummy = torch.randn(1, 3, 320, 320)
            feat = self.encoder.backbone(dummy)
            encoder_out_features = feat.shape[1]

        print(f"🤖 NLP модуль успішно адаптувався під {model_name}: вихідний розмір = {encoder_out_features}")

        self.feature_projection = nn.Linear(encoder_out_features + 14, embed_size)
        self.decoder = RNNDecoder(embed_size, hidden_size, vocab_size)

    def forward(self, images, captions):
        cv_logits = self.encoder(images)
        cv_probs = torch.sigmoid(cv_logits)

        visual_features = self.encoder.backbone(images)
        if len(visual_features.shape) > 2:
            visual_features = torch.nn.functional.adaptive_avg_pool2d(visual_features, (1, 1)).flatten(1)

        combined_features = torch.cat((visual_features, cv_probs), dim=1)
        mapped_features = self.feature_projection(combined_features)

        outputs = self.decoder(mapped_features, captions)
        return outputs