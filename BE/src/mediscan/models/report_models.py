"""Генератори звітів етапу 2 (02.11.2026) і спільне завантаження: `build_report_model(cfg, run_dir, device)`.

Усі варіанти мають той самий інтерфейс, що й CustomMedicalCaptioner:
- `generate(images, vocab, method, beam_size, max_len, sos_prefix, no_repeat_ngram) -> list[list[str]]` — слова
  (той самий `captioner.tokenize`, тож метрики й фільтри звіту однакові для всіх);
- `input_kind`: "tensor" (знімок після препроцесингу нашого енкодера, [B, 3, H, W]) або "rgb" (список сирих RGB
  numpy-масивів — VLM має власний препроцесинг);
- `param_counts() -> {total, frozen, trainable}`.

Варіанти (поле `decoder` у nlp_config.json):
- lstm / attn / transformer (B0, B1) — models/captioner.py, наш словник;
- llm (B2) — мала LLM (SmolLM2 / Qwen2.5) з «візуальним префіксом» у стилі LLaVA: проєктор (MLP) з 64 просторових
  токенів заморожених ConvNeXt-ознак + токен з sigmoid(14) класифікатора -> вбудовування LLM, далі текстовий
  промпт і звіт; навчаються проєктор і LoRA-адаптери LLM (peft);
- vlm-ft (B3) — загальна мала VLM (SmolVLM) з власним візуальним енкодером, донавчена LoRA на наших парах;
  НАШ CV-енкодер не використовується;
- vlm-zs (B4) — готова VLM без донавчання (MedGemma тощо), опційно в 4 бітах (bitsandbytes).

Ваги LLM / VLM беруться з Hugging Face (лише локальний інференс; знімки нікуди не надсилаються).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from mediscan.models.captioner import tokenize
from mediscan.utils.logging import get_logger

log = get_logger(__name__)

TEXT_DECODERS = ("lstm", "attn", "transformer")
LM_DECODERS = ("llm", "vlm-ft", "vlm-zs")
SECTION_PROMPTS = {
    "findings": "Write the FINDINGS section of the radiology report for this chest X-ray.",
    "impression": "Write the IMPRESSION section of the radiology report for this chest X-ray.",
    "both": "Write the radiology report (findings and impression) for this chest X-ray.",
}
LLM_DEFAULT_DECODING = {"method": "greedy", "beam_size": 3, "max_len": 160, "no_repeat_ngram": 6}
DEFAULT_LORA = {"r": 16, "alpha": 32, "dropout": 0.05}


def _counts(module: nn.Module) -> dict[str, int]:
    tot = sum(p.numel() for p in module.parameters())
    tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": tot, "frozen": tot - tr, "trainable": tr}


_HEADER = r"(?:^|\s)[#*\s]*(findings|impression)\s*[*:]+[*\s]*"


def extract_section(text: str, section: str) -> str:
    """Готові VLM (03.11, MedGemma) ігнорують «лише FINDINGS» і пишуть «**Findings:** … **Impression:** …».

    findings: текст після заголовка FINDINGS (якщо є) до заголовка IMPRESSION; impression: після IMPRESSION;
    both: прибираються лише заголовки й markdown. Текст без заголовків повертається як є (без markdown)."""
    import re

    parts = re.split(_HEADER, str(text), flags=re.IGNORECASE)
    # parts: [преамбула, назва1, текст1, назва2, текст2, ...]
    named = {parts[i].lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    if section == "both" or not named:
        out = " ".join(x for i, x in enumerate(parts) if i % 2 == 0 or i == 0)
    elif section in named:
        out = named[section]
    elif section == "findings":
        out = parts[0]  # заголовок лише IMPRESSION: findings — те, що до нього
    else:
        out = ""
    return re.sub(r"[*#]+", " ", out).strip()


def _max_new_tokens(max_len_words: int) -> int:
    """max_len у словах нашого токенізатора -> субтокени LLM (~1.6 на слово з пунктуацією)."""
    return int(max_len_words * 1.6) + 8


# ---------------------------------------------------------------- B2: LLM з візуальним префіксом
class LLMReportModel(nn.Module):
    """Заморожений ConvNeXt (ознаки) -> проєктор -> префікс [cls(sigmoid14), 64 візуальні токени, промпт] -> LLM.

    Тренування — з кешованих ознак (`loss(g, spatial, ...)`, енкодер не потрібен); інференс — зі знімка
    (`generate(images)` рахує ознаки тим самим енкодером, що й кеш).
    """

    input_kind = "tensor"

    def __init__(
        self,
        base_id: str,
        encoder_arch: str = "convnext_small",
        encoder_weights: str | None = None,
        with_encoder: bool = True,
        lora: dict | None = None,
        adapter_dir: str | Path | None = None,
        section: str = "findings",
        prompt: str | None = None,
        feat_dim: int = 768,
        n_visual: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = False,
        merge: bool = False,
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_id, self.section = base_id, section
        self.prompt = prompt or SECTION_PROMPTS[section]
        self.tok = AutoTokenizer.from_pretrained(base_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        llm = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
        if gradient_checkpointing:
            llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            llm.config.use_cache = False
        for p in llm.parameters():
            p.requires_grad = False
        if adapter_dir is not None:
            from peft import PeftModel

            llm = PeftModel.from_pretrained(llm, str(adapter_dir), is_trainable=False)
            if merge:
                llm = llm.merge_and_unload()
        elif lora is not None:
            from peft import LoraConfig, get_peft_model

            lc = {**DEFAULT_LORA, **lora}
            llm = get_peft_model(
                llm,
                LoraConfig(
                    r=lc["r"],
                    lora_alpha=lc["alpha"],
                    lora_dropout=lc["dropout"],
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    task_type="CAUSAL_LM",
                ),
            )
        self.llm = llm
        hid = int(llm.config.hidden_size)
        self.proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hid), nn.GELU(), nn.Linear(hid, hid))
        self.cls = nn.Sequential(nn.Linear(14, hid), nn.GELU(), nn.Linear(hid, hid))
        self.vpos = nn.Parameter(torch.randn(1, n_visual, hid) * 0.02)
        ids = self.tok("\n" + self.prompt + "\n", add_special_tokens=False)["input_ids"]
        self.register_buffer("prompt_ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        self.encoder = None
        if with_encoder:
            from mediscan.models.classifier import MIMICModel

            self.encoder = MIMICModel(model_name=encoder_arch, num_classes=14, pretrained=False)
            if encoder_weights is not None:
                self.encoder.load_state_dict(
                    torch.load(encoder_weights, map_location="cpu", weights_only=True), strict=True
                )
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    # ------------------------------------------------------------ префікс і лос
    @property
    def llm_dtype(self) -> torch.dtype:
        return self.llm.get_input_embeddings().weight.dtype

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(ids)

    def prefix(self, g: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        b = g.shape[0]
        v = self.proj(spatial.float())
        if v.shape[1] == self.vpos.shape[1]:
            v = v + self.vpos
        c = self.cls(g[:, -14:].float()).unsqueeze(1)
        p = self._embed(self.prompt_ids.unsqueeze(0).expand(b, -1))
        return torch.cat((c.to(p.dtype), v.to(p.dtype), p), dim=1)

    def loss(self, g, spatial, tgt_ids: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        pre = self.prefix(g, spatial)
        x = torch.cat((pre, self._embed(tgt_ids)), dim=1)
        b, pl = pre.shape[:2]
        attn = torch.cat((torch.ones(b, pl, dtype=tgt_mask.dtype, device=x.device), tgt_mask), dim=1)
        labels = torch.cat(
            (torch.full((b, pl), -100, dtype=torch.long, device=x.device), tgt_ids.masked_fill(tgt_mask == 0, -100)),
            dim=1,
        )
        return self.llm(inputs_embeds=x, attention_mask=attn, labels=labels).loss

    def encode_targets(self, texts: list[str], max_tokens: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        eos = self.tok.eos_token_id
        seqs = [
            [*self.tok(" " + t.strip(), add_special_tokens=False)["input_ids"][: max_tokens - 1], eos] for t in texts
        ]
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(device), mask.to(device)

    # ------------------------------------------------------------ інференс
    def spatial_and_global(self, images):
        """Як CustomMedicalCaptioner.spatial_and_global: g = [pooled ‖ sigmoid(logits)], карта [B, L, D]."""
        bb = self.encoder.backbone
        f = bb.forward_features(images)
        pooled = bb.forward_head(f)
        g = torch.cat((pooled, torch.sigmoid(self.encoder.classifier(pooled))), dim=1)
        return g, f.flatten(2).transpose(1, 2)

    @torch.no_grad()
    def generate_from_features(self, g, spatial, method="greedy", beam_size=3, max_len=160, no_repeat_ngram=6):
        pre = self.prefix(g, spatial)
        attn = torch.ones(pre.shape[:2], dtype=torch.long, device=pre.device)
        out = self.llm.generate(
            inputs_embeds=pre,
            attention_mask=attn,
            max_new_tokens=_max_new_tokens(max_len),
            do_sample=False,
            num_beams=beam_size if method == "beam" else 1,
            no_repeat_ngram_size=int(no_repeat_ngram or 0),
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id,
        )
        return [tokenize(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    @torch.no_grad()
    def generate(
        self, images, vocab=None, method="greedy", beam_size=3, max_len=160, sos_prefix=1, no_repeat_ngram=6, **_
    ):
        if self.encoder is None:
            raise RuntimeError("LLMReportModel без енкодера: генерація лише з ознак (generate_from_features)")
        g, sp = self.spatial_and_global(images)
        return self.generate_from_features(g, sp, method, beam_size, max_len, no_repeat_ngram)

    # ------------------------------------------------------------ збереження
    def prefix_state(self) -> dict[str, torch.Tensor]:
        return {
            **{f"proj.{k}": v for k, v in self.proj.state_dict().items()},
            **{f"cls.{k}": v for k, v in self.cls.state_dict().items()},
            "vpos": self.vpos.detach(),
        }

    def load_prefix_state(self, sd: dict[str, torch.Tensor]) -> None:
        self.proj.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("proj.")}, strict=True)
        self.cls.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("cls.")}, strict=True)
        with torch.no_grad():
            self.vpos.copy_(sd["vpos"])

    def save(self, run_dir: Path) -> None:
        self.llm.save_pretrained(str(Path(run_dir) / "lora"))
        torch.save(self.prefix_state(), Path(run_dir) / "prefix.pth")

    def param_counts(self) -> dict[str, int]:
        c = _counts(self)
        if self.encoder is not None:
            c["encoder"] = sum(p.numel() for p in self.encoder.parameters())
        return c


# ---------------------------------------------------------------- B3 / B4: VLM з власним візуальним енкодером
def to_pil(rgb, longest: int | None = None):
    """numpy RGB (або PIL) -> PIL RGB, довша сторона <= longest (LANCZOS-зменшення)."""
    from PIL import Image

    im = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb))
    im = im.convert("RGB")
    if longest and max(im.size) > longest:
        s = longest / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return im


def load_image(path: str | Path, longest: int | None = 512):
    """JPEG з диска -> PIL RGB; великі оригінали MIMIC (до 3056 px) декодуються зі зменшенням (draft)."""
    from PIL import Image

    im = Image.open(path)
    if longest:
        im.draft("RGB", (longest, longest))
    return to_pil(im, longest)


class VLMReportModel(nn.Module):
    """HF image-text-to-text модель (SmolVLM, MedGemma, ...) з чат-шаблоном: [зображення + промпт] -> звіт."""

    input_kind = "rgb"

    def __init__(
        self,
        base_id: str,
        section: str = "findings",
        prompt: str | None = None,
        system_prompt: str | None = None,
        lora: dict | None = None,
        adapter_dir: str | Path | None = None,
        quant4bit: bool = False,
        image_longest: int | None = 512,
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = False,
        merge: bool = False,
        device_map=None,
    ):
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.base_id, self.section = base_id, section
        self.prompt = prompt or SECTION_PROMPTS[section]
        self.system_prompt = system_prompt
        self.image_longest = image_longest
        self.processor = AutoProcessor.from_pretrained(base_id)
        ip = getattr(self.processor, "image_processor", None)
        if ip is not None and hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False  # SmolVLM: один тайл 512 px (64 візуальні токени), без розбиття
        kw: dict[str, Any] = {"dtype": dtype}
        if quant4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
            kw["device_map"] = device_map or {"": 0}
        elif device_map is not None:
            kw["device_map"] = device_map
        model = AutoModelForImageTextToText.from_pretrained(base_id, **kw)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        for p in model.parameters():
            p.requires_grad = False
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
            if merge:
                model = model.merge_and_unload()
        elif lora is not None:
            from peft import LoraConfig, get_peft_model

            lc = {**DEFAULT_LORA, **lora}
            model = get_peft_model(
                model,
                LoraConfig(
                    r=lc["r"],
                    lora_alpha=lc["alpha"],
                    lora_dropout=lc["dropout"],
                    # лише мовна частина (крос-модальний конектор і візуальний енкодер заморожені)
                    target_modules=r".*(text_model|language_model).*\.(q_proj|k_proj|v_proj|o_proj)",
                    task_type="CAUSAL_LM",
                ),
            )
        self.model = model
        self.quant4bit = quant4bit

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _messages(self, answer: str | None = None) -> list[dict]:
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]})
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return msgs

    def _proc(self, texts, images, padding_side):
        self.processor.tokenizer.padding_side = padding_side
        return self.processor(text=texts, images=[[im] for im in images], return_tensors="pt", padding=True)

    def loss(self, images, targets: list[str], max_tokens: int = 256) -> torch.Tensor:
        """images — PIL RGB; лос лише по токенах відповіді (промпт і зображення маскуються)."""
        tok = self.processor.tokenizer
        targets = [tok.decode(tok(t.strip(), add_special_tokens=False)["input_ids"][:max_tokens]) for t in targets]
        prompt_txt = self.processor.apply_chat_template(self._messages(), add_generation_prompt=True)
        full = [self.processor.apply_chat_template(self._messages(t), add_generation_prompt=False) for t in targets]
        batch = self._proc(full, images, "right").to(self.device)
        plen = self._proc([prompt_txt], images[:1], "right")["input_ids"].shape[1]
        labels = batch["input_ids"].clone()
        labels[:, :plen] = -100
        labels[batch["attention_mask"] == 0] = -100
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.model.dtype)
        return self.model(**batch, labels=labels).loss

    @torch.no_grad()
    def generate(
        self, images, vocab=None, method="greedy", beam_size=3, max_len=160, sos_prefix=1, no_repeat_ngram=6, **_
    ):
        ims = [to_pil(im, self.image_longest) for im in images]
        prompt_txt = self.processor.apply_chat_template(self._messages(), add_generation_prompt=True)
        batch = self._proc([prompt_txt] * len(ims), ims, "left").to(self.device)
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.model.dtype)
        out = self.model.generate(
            **batch,
            max_new_tokens=_max_new_tokens(max_len),
            do_sample=False,
            num_beams=beam_size if method == "beam" else 1,
            no_repeat_ngram_size=int(no_repeat_ngram or 0),
        )
        new = out[:, batch["input_ids"].shape[1] :]
        texts = self.processor.batch_decode(new, skip_special_tokens=True)
        return [tokenize(extract_section(t, self.section)) for t in texts]

    def save(self, run_dir: Path) -> None:
        self.model.save_pretrained(str(Path(run_dir) / "lora"))

    def param_counts(self) -> dict[str, int]:
        c = _counts(self.model)
        if self.quant4bit:  # 4-бітні ваги bnb пакуються по 2 в байт: numel() показує половину
            c["note"] = "4-бітне квантування: numel() враховує упаковані ваги"
        return c


# ---------------------------------------------------------------- спільне завантаження
def build_report_model(cfg: dict, run_dir: Path, device) -> tuple[nn.Module, Any]:
    """nlp_config.json (+ файли теки run_dir) -> (модель на device в eval, словник або None)."""
    from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary
    from mediscan.paths import get_paths

    dec = cfg.get("decoder", "lstm")
    run_dir = Path(run_dir)
    if dec in TEXT_DECODERS:
        vocab = Vocabulary.load(run_dir / cfg.get("vocab_file", "vocab.json"))
        if cfg.get("vocab_size") and len(vocab) != cfg["vocab_size"]:
            raise RuntimeError(f"vocab.json: {len(vocab)} токенів, а NLP-ваги — {cfg['vocab_size']}")
        model = CustomMedicalCaptioner(
            cfg["embed_size"],
            cfg["hidden_size"],
            len(vocab),
            None,
            model_name=cfg["encoder_arch"],
            decoder=dec,
            transformer_cfg=cfg.get("transformer"),
        )
        w = run_dir / "nlp.pth"
        if not w.exists() and cfg.get("weights"):
            w = get_paths().root / cfg["weights"]
        model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
        return model.to(device).eval(), vocab
    if dec == "llm":
        model = LLMReportModel(
            cfg["base_model"],
            cfg["encoder_arch"],
            cfg["encoder_weights"],
            with_encoder=True,
            adapter_dir=run_dir / "lora",
            section=cfg.get("section", "findings"),
            prompt=cfg.get("prompt"),
            merge=True,
        )
        model.load_prefix_state(torch.load(run_dir / "prefix.pth", map_location="cpu", weights_only=True))
        return model.to(device).eval(), None
    if dec in ("vlm-ft", "vlm-zs"):
        q = cfg.get("quant") == "4bit"
        model = VLMReportModel(
            cfg["base_model"],
            section=cfg.get("section", "findings"),
            prompt=cfg.get("prompt"),
            system_prompt=cfg.get("system_prompt"),
            adapter_dir=run_dir / "lora" if dec == "vlm-ft" else None,
            quant4bit=q,
            image_longest=cfg.get("image_longest", 512),
            merge=True,
            device_map={"": torch.device(device).index or 0} if q else None,
        )
        if not q:
            model = model.to(device)
        return model.eval(), None
    raise ValueError(f"decoder {dec!r} невідомий")


def write_config(run_dir: Path, cfg: dict) -> Path:
    p = Path(run_dir) / "nlp_config.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
