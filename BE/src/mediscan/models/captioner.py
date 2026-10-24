"""NLP: словник, LSTM-декодер і CustomMedicalCaptioner (енкодер = MIMICModel).

Фаза 6 (CLAUDE.md, розділ 8):
- Vocabulary.save/load -> vocab.json поруч з вагами (більше не будуємо словник з диска при кожному старті);
- generate(): детерміноване декодування greedy / beam (k=3) з блокуванням повторів n-грам;
  `sampling` (multinomial, T=0.5) лишився як опція для порівняння зі старою поведінкою API;
- sos_prefix: поточні ваги (run_034) натреновано з ПОДВІЙНИМ <SOS> (баг 8.3), тож для них
  декодування стартує з [SOS, SOS]; нові ваги з nlp_trainer — з одного SOS.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from mediscan.models.classifier import MIMICModel
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
SPECIALS = ("<PAD>", "<SOS>", "<EOS>", "<UNK>")


def tokenize(text: str) -> list[str]:
    return text.lower().replace(".", " .").replace(",", " ,").split()


def detokenize(words: list[str]) -> str:
    """Як у старому API: склеїти пунктуацію, кожне речення з великої літери на новому рядку."""
    raw = " ".join(words).replace(" .", ".").replace(" ,", ",")
    sentences = raw.split(". ")
    text = ".\n".join(s.capitalize() for s in sentences if s)
    return text if text.endswith(".") else text + "."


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
            for word in tokenize(sentence):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1
        log.info("Словник: %d токенів (поріг частоти %d)", len(self.itos), self.freq_threshold)

    def numericalize(self, text):
        """[SOS] + слова + [EOS] — SOS додається ТУТ і більше ніде (баг 8.3)."""
        return (
            [self.stoi["<SOS>"]]
            + [self.stoi.get(word, self.stoi["<UNK>"]) for word in tokenize(text)]
            + [self.stoi["<EOS>"]]
        )

    # -------------------------------------------------------------- серіалізація
    def to_dict(self) -> dict:
        return {"freq_threshold": self.freq_threshold, "itos": [self.itos[i] for i in range(len(self.itos))]}

    @classmethod
    def from_dict(cls, d: dict) -> Vocabulary:
        v = cls(d.get("freq_threshold", 3))
        v.itos = dict(enumerate(d["itos"]))
        v.stoi = {w: i for i, w in v.itos.items()}
        if [v.itos[i] for i in range(4)] != list(SPECIALS):
            raise ValueError("vocab.json: перші 4 токени мають бути <PAD>, <SOS>, <EOS>, <UNK>")
        return v

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> Vocabulary:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RNNDecoder(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, combined_features, captions):
        embeddings = self.embed(captions[:, :-1])
        embeddings = torch.cat((combined_features.unsqueeze(1), embeddings), dim=1)
        lstm_out, _ = self.lstm(embeddings)
        outputs = self.linear(lstm_out)
        return outputs


def _banned_by_ngram(tokens: list[int], n: int) -> set[int]:
    """Токени, які утворили б уже бачену n-граму (no_repeat_ngram_size)."""
    if n <= 0 or len(tokens) < n - 1:
        return set()
    prefix = tuple(tokens[len(tokens) - (n - 1) :]) if n > 1 else ()
    banned = set()
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n - 1]) == prefix:
            banned.add(tokens[i + n - 1])
    return banned


class CustomMedicalCaptioner(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, encoder_weights_path=None, model_name="densenet121"):
        super().__init__()
        self.model_name = model_name

        # 1. Зоровий енкодер. encoder_weights_path=None -> ваги прийдуть разом з повним
        #    state_dict NLP-моделі (інференс). strict=True: невідповідність архітектури має падати,
        #    а не мовчки лишати енкодер випадковим.
        self.encoder = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
        if encoder_weights_path is not None:
            self.encoder.load_state_dict(
                torch.load(encoder_weights_path, map_location="cpu", weights_only=True), strict=True
            )
        encoder_out_features = (
            self.encoder.backbone.num_features
            if hasattr(self.encoder.backbone, "num_features")
            else (768 if "convnext" in model_name else 1024)
        )
        log.info("NLP-енкодер %s: ознак %d", model_name, encoder_out_features)

        # 2. Проекція ([pooled ‖ sigmoid(14)] -> embed) та декодер
        self.feature_projection = nn.Linear(encoder_out_features + 14, embed_size)
        self.decoder = RNNDecoder(embed_size, hidden_size, vocab_size)

    def extract_visual_features(self, images):
        return self.encoder.get_pooled_features(images)

    def encode(self, images):
        """Зображення -> вектор умови для декодера (і ймовірності CV-голови енкодера)."""
        cv_probs = torch.sigmoid(self.encoder(images))
        visual = self.extract_visual_features(images)
        return self.feature_projection(torch.cat((visual, cv_probs), dim=1)), cv_probs

    def forward(self, images, captions):
        mapped_features, _ = self.encode(images)
        return self.decoder(mapped_features, captions)

    # -------------------------------------------------------------- декодування
    def _step(self, token: int, state, device):
        emb = self.decoder.embed(torch.tensor([[token]], device=device))
        out, state = self.decoder.lstm(emb, state)
        return torch.log_softmax(self.decoder.linear(out[:, -1, :]), dim=-1)[0], state

    def _start(self, feat, vocab, sos_prefix: int):
        sos = torch.full((1, sos_prefix), vocab.stoi["<SOS>"], dtype=torch.long, device=feat.device)
        x = torch.cat((feat.unsqueeze(1), self.decoder.embed(sos)), dim=1)
        out, state = self.decoder.lstm(x)
        return torch.log_softmax(self.decoder.linear(out[:, -1, :]), dim=-1)[0], state

    @torch.no_grad()
    def generate(
        self,
        images,
        vocab: Vocabulary,
        method: str = "greedy",
        beam_size: int = 3,
        max_len: int = 60,
        sos_prefix: int = 1,
        no_repeat_ngram: int = 3,
        temperature: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> list[list[str]]:
        """Звіт для кожного зображення батчу -> список слів (без спецтокенів)."""
        if method not in ("greedy", "beam", "sampling"):
            raise ValueError("method: greedy | beam | sampling")
        feats, _ = self.encode(images)
        specials = {vocab.stoi[t] for t in SPECIALS}
        eos = vocab.stoi["<EOS>"]
        results = []
        for b in range(feats.shape[0]):
            feat = feats[b : b + 1]
            if method == "beam":
                tokens = self._beam(feat, vocab, beam_size, max_len, sos_prefix, no_repeat_ngram, eos)
            else:
                tokens = self._greedy_or_sample(
                    feat, vocab, method, max_len, sos_prefix, no_repeat_ngram, eos, temperature, generator
                )
            results.append([vocab.itos[t] for t in tokens if t not in specials])
        return results

    def _greedy_or_sample(self, feat, vocab, method, max_len, sos_prefix, ngram, eos, temperature, generator):
        logp, state = self._start(feat, vocab, sos_prefix)
        tokens: list[int] = []
        for _ in range(max_len):
            content = [t for t in tokens if t >= 4]
            for t in _banned_by_ngram(content, ngram):
                logp[t] = -math.inf
            if method == "greedy":
                nxt = int(torch.argmax(logp))
            else:
                probs = torch.softmax(logp / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=generator))
            if nxt == eos:
                break
            tokens.append(nxt)
            logp, state = self._step(nxt, state, feat.device)
        return tokens

    def _beam(self, feat, vocab, k, max_len, sos_prefix, ngram, eos):
        logp0, state0 = self._start(feat, vocab, sos_prefix)
        beams = [([], 0.0, state0, logp0)]  # (токени, сумарний log p, стан LSTM, log p наступного)
        finished: list[tuple[list[int], float]] = []
        for _ in range(max_len):
            cand = []
            for toks, score, state, logp in beams:
                lp = logp.clone()
                for t in _banned_by_ngram([t for t in toks if t >= 4], ngram):
                    lp[t] = -math.inf
                top = torch.topk(lp, k)
                for v, i in zip(top.values.tolist(), top.indices.tolist(), strict=True):
                    if math.isinf(v):
                        continue
                    cand.append(([*toks, i], score + v, state))
            cand.sort(key=lambda c: c[1] / max(len(c[0]), 1) ** 0.7, reverse=True)
            beams = []
            for toks, score, state in cand:
                if toks[-1] == eos:
                    finished.append((toks[:-1], score))
                else:
                    logp, new_state = self._step(toks[-1], state, feat.device)
                    beams.append((toks, score, new_state, logp))
                if len(beams) == k:
                    break
            if not beams or len(finished) >= k:
                break
        pool = finished or [(b[0], b[1]) for b in beams]
        best = max(pool, key=lambda c: c[1] / max(len(c[0]), 1) ** 0.7)
        return best[0]
