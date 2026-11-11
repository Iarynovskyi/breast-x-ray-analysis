"""Метрики генерації звітів «як у літературі» (02.11.2026): CheXbert F1, RadGraph F1, BERTScore.

Навіщо: наш rule-based розмітник (text_metrics.label_report) зручний, але з публікаціями його не порівняти.
LLaVA-Rad, MAIRA-2, CheXagent та ін. звітують:
- **CheXbert F1** (Smit et al., 2020): CheXbert розмічає 14 класів і в згенерованому, і в референсному тексті;
  F1 = збіг цих розміток (НЕ з мітками датасету). micro / macro F1 по 14 класах і по 5 основних
  (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion). Невизначене (uncertain) — у двох варіантах:
  як позитив (`uncertain_positive`, так робить f1chexbert / LLaVA-Rad — режим «rrg») і як негатив
  (`uncertain_negative`). Порожнє («blank») = негатив;
- **RadGraph F1** (Jain et al., 2021; Delbrouck et al., 2022): збіг сутностей і зв'язків графа RadGraph,
  три рівні — simple (сутності), partial (сутності + наявність зв'язку), complete (сутності + зв'язки);
  модель `radgraph` (оригінальна), не `radgraph-xl`;
- **BERTScore** (Zhang et al., 2020): F1 по контекстних ембеддингах, дефолт distilroberta-base без idf і без
  rescale (як ReXrank); модель — параметр.

Ваги: CheXbert і RadGraph — публічний (не gated) репозиторій Hugging Face `StanfordAIMI/RRG_scorers`
(кеш ~/.cache/huggingface); BERTScore — `distilroberta-base`. Тексти звітів НЕ надсилаються нікуди: усе
рахується локально (DUA). Пакети: f1chexbert (лише архітектура bert_labeler), radgraph, bert-score;
radgraph потребує transformers < 5 (його вбудований AllenNLP кличе tokenizer.encode_plus).

Розмітки CheXbert для референсів кешуються в data/interim/report_labels/ (ключ — md5 текстів), бо референси
не змінюються між запусками eval-nlp.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from mediscan.constants import LABELS
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
HF_REPO = "StanfordAIMI/RRG_scorers"
# порядок голів CheXbert (stanfordmlgroup/CheXbert, src/constants.py)
CHEXBERT_ORDER = (
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
)
FIVE = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
# коди CheXbert: 0 blank, 1 positive, 2 negative, 3 uncertain (No Finding: 0 blank, 1 positive)
BLANK, POS, NEG, UNC = 0, 1, 2, 3
METRICS = ("chexbert", "radgraph", "bertscore")
DEFAULT_BERTSCORE_MODEL = "distilroberta-base"


def _device_str(device) -> str:
    return str(device) if device is not None else ("cuda" if _cuda() else "cpu")


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


# ---------------------------------------------------------------- CheXbert
class CheXbertLabeler:
    """Пакетна розмітка CheXbert (ваги chexbert.pth, strict-завантаження). Повертає коди в порядку LABELS."""

    def __init__(self, device=None):
        import torch
        from f1chexbert.f1chexbert import bert_labeler
        from huggingface_hub import hf_hub_download
        from transformers import BertTokenizer

        self.device = torch.device(_device_str(device))
        ckpt = hf_hub_download(HF_REPO, "chexbert.pth")
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        self.model = bert_labeler(inference=True)
        # strict: f1chexbert вантажить strict=False, що мовчки губило б ключі при іншій версії transformers
        self.model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        self.model.to(self.device).eval()
        self.tok = BertTokenizer.from_pretrained("bert-base-uncased")
        self._order = [CHEXBERT_ORDER.index(k) for k in LABELS]

    def encode(self, text: str) -> list[int]:
        """Як CheXbert tokenize(): пробіли нормалізуються, [CLS] + токени + [SEP], максимум 512."""
        t = " ".join(str(text).split())
        toks = self.tok.tokenize(t)
        if not toks:
            return [self.tok.cls_token_id, self.tok.sep_token_id]
        ids = [self.tok.cls_token_id, *self.tok.convert_tokens_to_ids(toks), self.tok.sep_token_id]
        return [*ids[:511], self.tok.sep_token_id] if len(ids) > 512 else ids

    def codes(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        enc = [self.encode(t) for t in texts]
        out = np.zeros((len(texts), len(CHEXBERT_ORDER)), dtype=np.int8)
        order = np.argsort([len(e) for e in enc])  # сортування за довжиною — менше паддінгу
        with torch.no_grad():
            for i in range(0, len(order), batch_size):
                idx = order[i : i + batch_size]
                lens = [len(enc[j]) for j in idx]
                ids = torch.zeros((len(idx), max(lens)), dtype=torch.long)
                mask = torch.zeros((len(idx), max(lens)), dtype=torch.float)
                for r, j in enumerate(idx):
                    ids[r, : lens[r]] = torch.tensor(enc[j])
                    mask[r, : lens[r]] = 1
                heads = self.model(ids.to(self.device), mask.to(self.device))
                out[idx] = torch.stack([h.argmax(1) for h in heads], 1).cpu().numpy()
        return out[:, self._order]


def _text_key(texts: list[str]) -> str:
    return hashlib.md5("\x1e".join(map(str, texts)).encode("utf-8")).hexdigest()


def cached_codes(labeler: CheXbertLabeler, texts: list[str], cache_dir: Path | None) -> np.ndarray:
    if cache_dir is None:
        return labeler.codes(texts)
    f = Path(cache_dir) / f"chexbert_{_text_key(texts)}_{len(texts)}.npy"
    if f.exists():
        return np.load(f)
    c = labeler.codes(texts)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, c)
    return c


def binarize(codes: np.ndarray, uncertain: str = "positive") -> np.ndarray:
    """Коди CheXbert -> 0/1. uncertain: positive (як f1chexbert «rrg» / LLaVA-Rad) | negative. blank -> 0."""
    if uncertain not in ("positive", "negative"):
        raise ValueError("uncertain: positive | negative")
    pos = codes == POS
    if uncertain == "positive":
        pos |= codes == UNC
    return pos.astype(np.int8)


def chexbert_f1(hyp_codes: np.ndarray, ref_codes: np.ndarray) -> dict[str, Any]:
    """micro/macro F1 по 14 і по 5 класах для обох трактувань невизначеного + per-class F1 (14)."""
    from sklearn.metrics import f1_score

    five = [LABELS.index(k) for k in FIVE]
    out: dict[str, Any] = {"n": len(hyp_codes)}
    for unc in ("positive", "negative"):
        h, r = binarize(hyp_codes, unc), binarize(ref_codes, unc)
        res = {}
        for name, cols in (("14", list(range(len(LABELS)))), ("5", five)):
            for avg in ("micro", "macro"):
                res[f"{avg}_f1_{name}"] = round(
                    float(f1_score(r[:, cols], h[:, cols], average=avg, zero_division=0)), 4
                )
        res["per_class_f1"] = {
            k: round(float(f1_score(r[:, i], h[:, i], zero_division=0)), 4) for i, k in enumerate(LABELS)
        }
        res["ref_positive_rate"] = {k: round(float(r[:, i].mean()), 4) for i, k in enumerate(LABELS)}
        out[f"uncertain_{unc}"] = res
    return out


# ---------------------------------------------------------------- RadGraph
def radgraph_f1(
    refs: list[str], hyps: list[str], device=None, model_type: str = "radgraph", per_sample: dict | None = None
) -> dict[str, Any]:
    """Середній RadGraph F1 (simple, partial, complete). Порожній гіпотеза/референс -> 0 (як у пакеті).

    per_sample (dict): якщо передано, сюди пишуться поприкладні F1 radgraph_{simple,partial,complete} (для bootstrap).
    """
    from radgraph import F1RadGraph

    dev = _device_str(device)
    cuda = int(dev.split(":")[1]) if dev.startswith("cuda:") else (0 if dev == "cuda" else -1)
    scorer = F1RadGraph(reward_level="all", model_type=model_type, cuda=cuda)
    mean, per, _, _ = scorer(refs=list(map(str, refs)), hyps=list(map(str, hyps)))
    if per_sample is not None:
        for name, vals in zip(("simple", "partial", "complete"), per, strict=True):
            per_sample[f"radgraph_{name}"] = np.asarray(vals, dtype=np.float32)
    return {
        "model_type": model_type,
        "n": len(refs),
        "simple": round(float(mean[0]), 4),
        "partial": round(float(mean[1]), 4),
        "complete": round(float(mean[2]), 4),
    }


# ---------------------------------------------------------------- BERTScore
def bertscore(
    refs: list[str],
    hyps: list[str],
    device=None,
    model: str = DEFAULT_BERTSCORE_MODEL,
    batch_size: int = 64,
    per_sample: dict | None = None,
) -> dict[str, Any]:
    from bert_score import score

    p, r, f = score(
        list(map(str, hyps)),
        list(map(str, refs)),
        model_type=model,
        device=_device_str(device),
        batch_size=batch_size,
        verbose=False,
    )
    if per_sample is not None:
        per_sample["bertscore_f1"] = f.numpy().astype(np.float32)
    return {
        "model": model,
        "idf": False,
        "rescale_with_baseline": False,
        "precision": round(float(p.mean()), 4),
        "recall": round(float(r.mean()), 4),
        "f1": round(float(f.mean()), 4),
    }


# ---------------------------------------------------------------- разом
def parse_metrics(spec: str | None) -> tuple[str, ...]:
    """'all' | 'none' | 'chexbert,radgraph' -> кортеж метрик."""
    if spec is None or spec.strip().lower() == "all":
        return METRICS
    if spec.strip().lower() in ("", "none"):
        return ()
    ms = tuple(m.strip().lower() for m in spec.split(",") if m.strip())
    bad = [m for m in ms if m not in METRICS]
    if bad:
        raise ValueError(f"невідомі метрики {bad}; доступні {METRICS}, all, none")
    return ms


def literature_metrics(
    refs: list[str],
    hyps: list[str],
    device=None,
    metrics: tuple[str, ...] = METRICS,
    cache_dir: Path | None = None,
    bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    labeler: CheXbertLabeler | None = None,
    per_sample: dict | None = None,
) -> dict[str, Any]:
    """{chexbert, radgraph, bertscore} — кожна метрика або результат, або {"error": причина} (пакета/ваг немає).

    per_sample (dict, 03.11): якщо передано, сюди додаються поприкладні величини для парного bootstrap
    (`report_compare`): hyp_codes / ref_codes [N, 14] (коди CheXbert у порядку LABELS), radgraph_*, bertscore_f1.
    """
    import time

    out: dict[str, Any] = {}
    for m in metrics:
        t0 = time.perf_counter()
        try:
            if m == "chexbert":
                lab = labeler or CheXbertLabeler(device)
                hc, rc = lab.codes(hyps), cached_codes(lab, refs, cache_dir)
                out[m] = chexbert_f1(hc, rc)
                if per_sample is not None:
                    per_sample["hyp_codes"], per_sample["ref_codes"] = hc, rc
            elif m == "radgraph":
                out[m] = radgraph_f1(refs, hyps, device, per_sample=per_sample)
            elif m == "bertscore":
                out[m] = bertscore(refs, hyps, device, model=bertscore_model, per_sample=per_sample)
        except (ImportError, OSError, RuntimeError, AttributeError) as e:
            log.warning("%s недоступна: %s", m, e)
            out[m] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[m]["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def format_literature(res: dict[str, Any]) -> list[str]:
    lines = []
    c = res.get("chexbert")
    if c and "error" not in c:
        for unc in ("positive", "negative"):
            r = c[f"uncertain_{unc}"]
            lines.append(
                f"CheXbert F1 (невизначене = {'позитив' if unc == 'positive' else 'негатив'}): "
                f"micro-14 {r['micro_f1_14']:.4f} | macro-14 {r['macro_f1_14']:.4f} | "
                f"micro-5 {r['micro_f1_5']:.4f} | macro-5 {r['macro_f1_5']:.4f}"
            )
    elif c:
        lines.append(f"CheXbert: н/д ({c['error']})")
    g = res.get("radgraph")
    if g and "error" not in g:
        lines.append(
            f"RadGraph F1 ({g['model_type']}): simple {g['simple']:.4f} | partial {g['partial']:.4f} | "
            f"complete {g['complete']:.4f}"
        )
    elif g:
        lines.append(f"RadGraph: н/д ({g['error']})")
    b = res.get("bertscore")
    if b and "error" not in b:
        lines.append(f"BERTScore ({b['model']}): P {b['precision']:.4f} | R {b['recall']:.4f} | F1 {b['f1']:.4f}")
    elif b:
        lines.append(f"BERTScore: н/д ({b['error']})")
    return lines
