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
import re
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


# Пост-обробка звіту (29.10, api.strip_comparisons). Модель навчена на звітах MIMIC, де багато речень
# порівнюють з попереднім знімком («As compared to the previous radiograph…», «Compared to ___…»); у застосунку
# попереднього знімка немає, тож такі речення — вигадка. «___» — анонімізовані дати/імена/час MIMIC.
# Вирізаються ЦІЛІ речення: частина з них несе знахідку («…, the effusion has increased»), але без опори на
# попередній знімок вона однаково некоректна.
_COMPARISON_RE = re.compile(
    r"\b(compar(?:e|ed|es|ing|ison|isons|able)|previous(?:ly)?|prior(?:s)?|interval(?:ly)?|since|earlier)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREV_END_RE = re.compile(r"\b(dr|mr|mrs|ms|vs|approx|e\.g|i\.e)\.$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Речення звіту (крапка + пробіл/новий рядок), без розрізання після «Dr.», «approx.» тощо."""
    out: list[str] = []
    for part in (s.strip() for s in _SENTENCE_SPLIT_RE.split(text or "")):
        if not part:
            continue
        if out and _ABBREV_END_RE.search(out[-1]):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


def is_comparison_sentence(sentence: str) -> bool:
    return "___" in sentence or bool(_COMPARISON_RE.search(sentence))


def strip_comparisons(text: str) -> str:
    """Прибрати речення-порівняння з попереднім знімком і речення з «___». Може повернути порожній рядок."""
    kept = [s for s in split_sentences(text) if not is_comparison_sentence(s)]
    return "\n".join(kept)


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


class AttnDecoder(nn.Module):
    """Show-Attend-Tell (Xu et al., 2015): LSTMCell з адитивною увагою по просторовій карті енкодера.

    spatial [B, L, D] — остання stage енкодера (convnext @256 px: 8x8 = 64 позиції по 768);
    g [B, G] = [pooled ‖ sigmoid(14)] ініціалізує стан (h0, c0).
    Крок t: контекст = Σ α·spatial, α = softmax(v·tanh(W_f f + W_h h)); «воротар» β = σ(W h);
    вхід LSTMCell = [embed(слово_{t-1}) ‖ β·контекст]. Крок 0 — нульовий вхід (передбачає <SOS>), як у LSTM-варіанті,
    тож вихід має ту саму довжину T, що й captions, і тренер рахує лос однаково для обох декодерів.
    """

    def __init__(self, embed_size, hidden_size, vocab_size, feat_dim, global_dim, attn_dim=256, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.spatial_norm = nn.LayerNorm(feat_dim)
        self.init_h = nn.Linear(global_dim, hidden_size)
        self.init_c = nn.Linear(global_dim, hidden_size)
        self.att_f = nn.Linear(feat_dim, attn_dim)
        self.att_h = nn.Linear(hidden_size, attn_dim)
        self.att_v = nn.Linear(attn_dim, 1)
        self.f_beta = nn.Linear(hidden_size, feat_dim)
        self.cell = nn.LSTMCell(embed_size + feat_dim, hidden_size)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def prepare(self, g, spatial):
        """-> (стан (h, c), нормована карта, її проєкція для уваги)."""
        spatial = self.spatial_norm(spatial.float())
        return (torch.tanh(self.init_h(g)), torch.tanh(self.init_c(g))), spatial, self.att_f(spatial)

    def step(self, emb, state, spatial, sp_proj):
        h, c = state
        e = self.att_v(torch.tanh(sp_proj + self.att_h(h).unsqueeze(1))).squeeze(2)
        alpha = torch.softmax(e, dim=1)
        ctx = torch.sigmoid(self.f_beta(h)) * (alpha.unsqueeze(2) * spatial).sum(1)
        h, c = self.cell(torch.cat((emb, ctx), dim=1), (h, c))
        return self.linear(self.drop(h)), (h, c), alpha

    def forward(self, g, spatial, captions):
        state, spatial, sp = self.prepare(g, spatial)
        b, t = captions.shape
        emb = self.embed(captions[:, :-1])
        inputs = torch.cat((torch.zeros(b, 1, emb.shape[2], device=emb.device, dtype=emb.dtype), emb), dim=1)
        outs = []
        for i in range(t):
            o, state, _ = self.step(inputs[:, i], state, spatial, sp)
            outs.append(o)
        return torch.stack(outs, dim=1)


class TransformerDecoder(nn.Module):
    """B1 (02.11): Transformer-декодер з нуля (pre-LN), крос-увага на просторові токени енкодера.

    memory = [start(g) ‖ LayerNorm(spatial)·W + pos] — 1 + 64 токени (convnext @256: 8x8 по 768);
    вхід декодера = [start(g), embed(captions[:, :-1])] + позиційні ембеддинги, causal mask;
    start(g) — «початковий токен» з g = [pooled ‖ sigmoid(14)], тобто з ймовірностей класифікатора.
    Вихід має ту саму довжину T, що й captions (крок 0 передбачає <SOS>), як у lstm / attn — тренер той самий.
    """

    def __init__(
        self,
        vocab_size,
        feat_dim,
        global_dim,
        d_model=512,
        n_layers=4,
        n_heads=8,
        ff_dim=2048,
        dropout=0.1,
        max_len=1024,
        n_spatial=64,
    ):
        super().__init__()
        self.d_model, self.max_len = d_model, max_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.mem_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d_model))
        self.mem_pos = nn.Parameter(torch.randn(1, n_spatial, d_model) * 0.02)
        self.start = nn.Sequential(nn.LayerNorm(global_dim), nn.Linear(global_dim, d_model))
        layer = nn.TransformerDecoderLayer(
            d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.dec = nn.TransformerDecoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, vocab_size)

    def memory(self, g, spatial):
        """-> (start-токен [B, 1, d], memory [B, 1 + L, d])."""
        st = self.start(g.float()).unsqueeze(1)
        m = self.mem_proj(spatial.float())
        if m.shape[1] == self.mem_pos.shape[1]:
            m = m + self.mem_pos
        return st, torch.cat((st, m), dim=1)

    def logits(self, start, memory, tokens):
        """start [B,1,d], memory, tokens [B, t] -> логіти [B, t + 1, V] (позиція 0 — від start)."""
        x = torch.cat((start, self.embed(tokens) * math.sqrt(self.d_model)), dim=1)
        t = x.shape[1]
        if t > self.max_len:
            raise ValueError(f"послідовність {t} > max_len {self.max_len}")
        x = self.drop(x + self.pos(torch.arange(t, device=x.device)))
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype)
        h = self.dec(x, memory, tgt_mask=mask, tgt_is_causal=True)
        return self.out(h)

    def forward(self, g, spatial, captions):
        start, mem = self.memory(g, spatial)
        return self.logits(start, mem, captions[:, :-1])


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
    def __init__(
        self,
        embed_size,
        hidden_size,
        vocab_size,
        encoder_weights_path=None,
        model_name="densenet121",
        decoder: str = "lstm",
        transformer_cfg: dict | None = None,
    ):
        super().__init__()
        self.model_name = model_name
        if decoder not in ("lstm", "attn", "transformer"):
            raise ValueError("decoder: lstm | attn | transformer")
        if decoder != "lstm" and model_name == "xrv_densenet121":
            raise ValueError(f"decoder={decoder} не підтримує xrv_densenet121")
        self.decoder_type = decoder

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

        # 2. lstm: проекція ([pooled ‖ sigmoid(14)] -> embed) + LSTM; attn: увага по просторовій карті, g — стан
        if decoder == "lstm":
            self.feature_projection = nn.Linear(encoder_out_features + 14, embed_size)
            self.decoder = RNNDecoder(embed_size, hidden_size, vocab_size)
        elif decoder == "attn":
            self.decoder = AttnDecoder(
                embed_size, hidden_size, vocab_size, encoder_out_features, encoder_out_features + 14
            )
        else:
            self.decoder = TransformerDecoder(
                vocab_size, encoder_out_features, encoder_out_features + 14, **(transformer_cfg or {})
            )

    input_kind = "tensor"  # generate() приймає тензор [B, 3, H, W] після препроцесингу енкодера

    @property
    def spatial(self) -> bool:
        """Декодер працює з просторовою картою (кеш *_attn.npz)."""
        return self.decoder_type in ("attn", "transformer")

    def param_counts(self) -> dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        tot = sum(p.numel() for p in self.parameters())
        return {"total": tot, "frozen": enc, "trainable": tot - enc}

    def extract_visual_features(self, images):
        return self.encoder.get_pooled_features(images)

    def encode(self, images):
        """Зображення -> вектор умови для декодера (і ймовірності CV-голови енкодера)."""
        cv_probs = torch.sigmoid(self.encoder(images))
        visual = self.extract_visual_features(images)
        return self.feature_projection(torch.cat((visual, cv_probs), dim=1)), cv_probs

    def spatial_and_global(self, images):
        """attn: (g = [pooled ‖ sigmoid(logits)] [B, D+14], spatial [B, L, D]) за ОДИН прохід енкодера (timm)."""
        bb = self.encoder.backbone
        f = bb.forward_features(images)  # [B, D, H, W]
        pooled = bb.forward_head(f)  # num_classes=0 -> pooled, як backbone(x)
        logits = self.encoder.classifier(pooled)
        g = torch.cat((pooled, torch.sigmoid(logits)), dim=1)
        return g, f.flatten(2).transpose(1, 2)

    def forward(self, images, captions):
        if self.spatial:
            g, spatial = self.spatial_and_global(images)
            return self.decoder(g, spatial, captions)
        mapped_features, _ = self.encode(images)
        return self.decoder(mapped_features, captions)

    @torch.no_grad()
    def encoder_features(self, images):
        """[pooled ‖ sigmoid(logits)] замороженого енкодера — те, що encode() подає в feature_projection.
        Для кешу фіч (mediscan train-nlp --cache-features); енкодер має бути в eval()."""
        return torch.cat((self.extract_visual_features(images), torch.sigmoid(self.encoder(images))), dim=1)

    def forward_from_features(self, feats, captions, spatial=None):
        """Як forward, але з кешованих фіч (енкодер не викликається). attn / transformer: feats = g, spatial — карта."""
        if self.spatial:
            return self.decoder(feats, spatial, captions)
        return self.decoder(self.feature_projection(feats), captions)

    # -------------------------------------------------------------- декодування
    # ctx — умова одного знімка: lstm — вектор feat [1, E]; attn — (g [1, G], spatial [1, L, D]).
    def _contexts(self, images) -> list:
        if self.spatial:
            g, sp = self.spatial_and_global(images)
            return [(g[b : b + 1], sp[b : b + 1]) for b in range(g.shape[0])]
        feats, _ = self.encode(images)
        return [feats[b : b + 1] for b in range(feats.shape[0])]

    def _step(self, token: int, state, ctx):
        if self.decoder_type == "transformer":
            start, mem, toks = state
            toks = [*toks, token]
            out = self.decoder.logits(start, mem, torch.tensor([toks], device=mem.device))[:, -1]
            return torch.log_softmax(out, dim=-1)[0], (start, mem, toks)
        if self.decoder_type == "attn":
            (h, c), spatial, sp = state
            emb = self.decoder.embed(torch.tensor([token], device=h.device))
            out, hc, _ = self.decoder.step(emb, (h, c), spatial, sp)
            return torch.log_softmax(out, dim=-1)[0], (hc, spatial, sp)
        emb = self.decoder.embed(torch.tensor([[token]], device=ctx.device))
        out, state = self.decoder.lstm(emb, state)
        return torch.log_softmax(self.decoder.linear(out[:, -1, :]), dim=-1)[0], state

    def _start(self, ctx, vocab, sos_prefix: int):
        if self.decoder_type == "transformer":
            g, spatial = ctx
            start, mem = self.decoder.memory(g, spatial)
            out = self.decoder.logits(start, mem, torch.zeros((1, 0), dtype=torch.long, device=g.device))[:, -1]
            logp, state = torch.log_softmax(out, dim=-1)[0], (start, mem, [])
            for _ in range(sos_prefix):
                logp, state = self._step(vocab.stoi["<SOS>"], state, ctx)
            return logp, state
        if self.decoder_type == "attn":
            g, spatial = ctx
            hc, spatial, sp = self.decoder.prepare(g, spatial)
            zero = torch.zeros(1, self.decoder.embed.embedding_dim, device=g.device)
            out, hc, _ = self.decoder.step(zero, hc, spatial, sp)  # крок 0: нульовий вхід (як у тренуванні)
            state = (hc, spatial, sp)
            logp = torch.log_softmax(out, dim=-1)[0]
            for _ in range(sos_prefix):
                logp, state = self._step(vocab.stoi["<SOS>"], state, ctx)
            return logp, state
        sos = torch.full((1, sos_prefix), vocab.stoi["<SOS>"], dtype=torch.long, device=ctx.device)
        x = torch.cat((ctx.unsqueeze(1), self.decoder.embed(sos)), dim=1)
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
        specials = {vocab.stoi[t] for t in SPECIALS}
        eos = vocab.stoi["<EOS>"]
        if self.decoder_type == "transformer" and method == "greedy":
            toks = self._batched_greedy(images, vocab, max_len, sos_prefix, no_repeat_ngram, eos)
            return [[vocab.itos[t] for t in ts if t not in specials] for ts in toks]
        results = []
        for feat in self._contexts(images):
            if method == "beam":
                tokens = self._beam(feat, vocab, beam_size, max_len, sos_prefix, no_repeat_ngram, eos)
            else:
                tokens = self._greedy_or_sample(
                    feat, vocab, method, max_len, sos_prefix, no_repeat_ngram, eos, temperature, generator
                )
            results.append([vocab.itos[t] for t in tokens if t not in specials])
        return results

    def _batched_greedy(self, images, vocab, max_len, sos_prefix, ngram, eos) -> list[list[int]]:
        """Greedy для transformer одразу на батч (повний перерахунок префікса на кроці; те саме, що _greedy)."""
        g, spatial = self.spatial_and_global(images)
        start, mem = self.decoder.memory(g, spatial)
        b = g.shape[0]
        seq = torch.full((b, sos_prefix), vocab.stoi["<SOS>"], dtype=torch.long, device=g.device)
        out: list[list[int]] = [[] for _ in range(b)]
        done = [False] * b
        for _ in range(max_len):
            logp = torch.log_softmax(self.decoder.logits(start, mem, seq)[:, -1].float(), dim=-1)
            nxt = []
            for i in range(b):
                if done[i]:
                    nxt.append(eos)
                    continue
                lp = logp[i]
                for t in _banned_by_ngram([t for t in out[i] if t >= 4], ngram):
                    lp[t] = -math.inf
                n = int(torch.argmax(lp))
                if n == eos:
                    done[i] = True
                else:
                    out[i].append(n)
                nxt.append(n)
            if all(done):
                break
            seq = torch.cat((seq, torch.tensor(nxt, device=g.device).unsqueeze(1)), dim=1)
        return out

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
            logp, state = self._step(nxt, state, feat)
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
                    logp, new_state = self._step(toks[-1], state, feat)
                    beams.append((toks, score, new_state, logp))
                if len(beams) == k:
                    break
            if not beams or len(finished) >= k:
                break
        pool = finished or [(b[0], b[1]) for b in beams]
        best = max(pool, key=lambda c: c[1] / max(len(c[0]), 1) ** 0.7)
        return best[0]
