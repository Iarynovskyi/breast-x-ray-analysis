"""Тренування LLM- і VLM-декодерів звітів (етап 2, 02.11.2026): `mediscan train-nlp --decoder llm|vlm-ft`.

- llm (B2): ознаки замороженого ConvNeXt з кешу (data/interim/nlp_features, ті самі, що в attn/transformer) ->
  проєктор + LoRA на малій LLM (models/report_models.LLMReportModel);
- vlm-ft (B3): сирі знімки (PIL, довша сторона image_longest) -> загальна VLM з LoRA (VLMReportModel);
  наш CV-енкодер НЕ використовується.

Спільне: bf16 autocast, накопичення градієнта, warmup + косинус, val loss щоепохи, early stopping, найкращий
чекпоінт (lora/ + prefix.pth для llm). У nlp_config.json — швидкість (зразків/с, с/епоху) і пік VRAM, щоб
планувати нічну чергу. `max_steps` — обмеження кроків оптимізатора на епоху (заміри швидкості, smoke).
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mediscan.paths import ProjectPaths, get_paths
from mediscan.utils.device import get_device
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
LM_KINDS = ("llm", "vlm-ft")


class FeatTextDataset(Dataset):
    def __init__(self, g: np.ndarray, spatial: np.ndarray, texts: list[str]):
        self.g, self.sp, self.texts = torch.from_numpy(g), torch.from_numpy(spatial), texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.g[i], self.sp[i], self.texts[i]


def _feat_collate(batch):
    return torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch]), [b[2] for b in batch]


class ImageTextDataset(Dataset):
    """(PIL RGB, текст). cache_root: зменшені копії (JPEG q95, довша сторона longest) — перша епоха їх пише,
    наступні читають (оригінали MIMIC до 3056 px декодуються повільно: ~6 зразків/с для SmolVLM замість GPU-межі)."""

    def __init__(
        self, paths: list[str], texts: list[str], root: Path, longest: int | None, cache_root: Path | None = None
    ):
        self.paths, self.texts, self.root, self.longest = paths, texts, Path(root), longest
        self.cache_root = Path(cache_root) if cache_root else None

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        from mediscan.models.report_models import load_image

        if self.cache_root is None:
            return load_image(self.root / self.paths[i], self.longest), self.texts[i]
        c = self.cache_root / self.paths[i]
        if c.exists():
            try:
                return load_image(c, self.longest), self.texts[i]
            except OSError:
                pass  # битий (недописаний) файл кешу — перезаписуємо
        im = load_image(self.root / self.paths[i], self.longest)
        c.parent.mkdir(parents=True, exist_ok=True)
        tmp = c.with_suffix(f".tmp{i}")
        im.save(tmp, "JPEG", quality=95)
        tmp.replace(c)
        return im, self.texts[i]


def _img_collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def _llm_features(splits: dict, encoder_run: str | None, paths: ProjectPaths, dev, num_workers: int):
    """(arch, weights, run_name, {split: (g, spatial)}) — кеш ознак як у train-nlp --cache-features (attn)."""
    from mediscan.models.captioner import CustomMedicalCaptioner
    from mediscan.training.nlp_trainer import cached_features, resolve_encoder
    from mediscan.utils.hashing import file_md5

    run_name, arch, weights = resolve_encoder(encoder_run)
    md5 = file_md5(weights)
    fe = CustomMedicalCaptioner(256, 512, 4, weights, model_name=arch, decoder="attn").to(dev)
    out = {
        s: cached_features(fe, df, s, md5, paths, dev, False, 64, num_workers, spatial=True) for s, df in splits.items()
    }
    del fe
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return arch, weights, run_name, out


def load_lm_init(model, kind: str, base_model: str, lora: dict, section: str, prev: Path, encoder_run=None) -> dict:
    """Ініціалізація з попереднього рану того самого варіанта (warm restart): LoRA і для llm — префікс.

    Перевіряє, що збігаються decoder, base_model, ранг LoRA, секція і енкодер; інакше ValueError.
    Повертає метадані для nlp_config.json (init_from)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.loads((prev / "nlp_config.json").read_text(encoding="utf-8"))
    want = {"decoder": kind, "base_model": base_model, "section": section}
    got = {k: cfg.get(k) for k in want}
    if kind == "llm":
        want["encoder_run"], got["encoder_run"] = encoder_run, cfg.get("encoder_run")
    if got != want or (cfg.get("lora") or {}).get("r") != lora["r"]:
        raise ValueError(f"init_from {prev.name} несумісний: {got} / r={(cfg.get('lora') or {}).get('r')} проти {want}")
    res = set_peft_model_state_dict(model.llm, load_file(str(prev / "lora" / "adapter_model.safetensors")))
    missing = [k for k in res.missing_keys if "lora_" in k]
    if missing or res.unexpected_keys:
        raise ValueError(f"LoRA з {prev.name}: бракує {missing[:3]}, зайві {list(res.unexpected_keys)[:3]}")
    if kind == "llm":
        model.load_prefix_state(torch.load(prev / "prefix.pth", map_location="cpu", weights_only=True))
    return {
        "run": prev.name,
        "epochs_run": cfg.get("epochs_run"),
        "best_val_loss": cfg.get("best_val_loss"),
        "val_limit": cfg.get("val_limit"),
    }


def train_lm_decoder(
    kind: str,
    base_model: str,
    run_dir: Path,
    section: str = "findings",
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    limit: int | None = None,
    val_limit: int | None = None,
    patience: int | None = 2,
    device: str = "auto",
    num_workers: int = 2,
    encoder_run: str | None = None,
    max_target_tokens: int = 256,
    image_longest: int | None = 512,
    gradient_checkpointing: bool = True,
    max_steps: int | None = None,
    seed: int = 42,
    log_every: int = 50,
    paths: ProjectPaths | None = None,
    init_from: str | Path | None = None,
) -> Path:
    from mediscan.models.report_models import LLM_DEFAULT_DECODING, LLMReportModel, VLMReportModel, write_config
    from mediscan.training.nlp_trainer import limit_split, patient_splits, select_section

    if kind not in LM_KINDS:
        raise ValueError(f"kind: {LM_KINDS}")
    paths = paths or get_paths()
    dev = get_device(device)
    torch.manual_seed(seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "lora").exists():
        raise FileExistsError(run_dir / "lora")
    splits = {k: select_section(v, section) for k, v in patient_splits(paths).items() if k in ("train", "val")}
    if limit:
        splits = {k: limit_split(v, limit, seed) for k, v in splits.items()}
    if val_limit:
        splits["val"] = limit_split(splits["val"], val_limit, seed)
    texts = {k: v["target"].astype(str).tolist() for k, v in splits.items()}
    lora = {"r": lora_r, "alpha": lora_alpha, "dropout": 0.05}
    extra: dict[str, Any] = {}

    if kind == "llm":
        arch, weights, enc_run, feats = _llm_features(splits, encoder_run, paths, dev, num_workers)
        model = LLMReportModel(
            base_model,
            arch,
            weights,
            with_encoder=False,
            lora=lora,
            section=section,
            gradient_checkpointing=gradient_checkpointing,
        )
        ds = {s: FeatTextDataset(feats[s][0], feats[s][1], texts[s]) for s in splits}
        collate = _feat_collate
        extra = {"encoder_run": enc_run, "encoder_arch": arch, "encoder_weights": str(weights)}
    else:
        model = VLMReportModel(
            base_model,
            section=section,
            lora=lora,
            image_longest=image_longest,
            gradient_checkpointing=gradient_checkpointing,
        )
        cache = paths.interim_root / f"img_{image_longest}" if image_longest else None  # похідні MIMIC: лише data/
        ds = {
            s: ImageTextDataset(
                splits[s]["jpg_path"].astype(str).tolist(), texts[s], paths.images_root, image_longest, cache
            )
            for s in splits
        }
        collate = _img_collate
        extra = {"image_longest": image_longest}
    init_meta = None
    if init_from is not None:  # продовження (03.11): ваги LoRA (+ префікс для llm) з попереднього рану
        init_meta = load_lm_init(model, kind, base_model, lora, section, Path(init_from), extra.get("encoder_run"))
    model.to(dev)
    counts = model.param_counts()
    log.info("%s %s: параметрів %s", kind, base_model, counts)

    def batch_loss(batch):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if kind == "llm":
                g, sp, tx = batch
                ids, mask = model.encode_targets(tx, max_target_tokens, dev)
                return model.loss(g.to(dev), sp.to(dev), ids, mask)
            ims, tx = batch
            return model.loss(ims, tx, max_target_tokens)

    loaders = {
        s: DataLoader(
            ds[s],
            batch_size=batch_size,
            shuffle=(s == "train"),
            num_workers=num_workers if kind == "vlm-ft" else 0,
            collate_fn=collate,
            persistent_workers=kind == "vlm-ft" and num_workers > 0,
        )
        for s in ds
    }
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(loaders["train"]) / grad_accum)
    if max_steps:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total = max(1, epochs * steps_per_epoch)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (
            (st + 1) / warm
            if st < warm
            else 0.5 * (1 + math.cos(math.pi * min(1.0, (st - warm) / max(1, total - warm))))
        ),
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history: dict[str, list] = {"train_loss": [], "val_loss": [], "epoch_seconds": [], "samples_per_s": []}
    best, best_epoch, bad, stopped = float("inf"), 0, 0, False
    start = datetime.now()
    for ep in range(epochs):
        model.train()
        if kind == "llm":
            model.llm.train()
        t0, seen, tot, nb, step = time.perf_counter(), 0, 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loaders["train"]):
            loss = batch_loss(batch)
            (loss / grad_accum).backward()
            tot += loss.item()
            nb += 1
            seen += len(batch[-1])
            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % log_every == 0:
                    el = time.perf_counter() - t0
                    log.info(
                        "епоха %d крок %d/%d | loss %.4f | %.1f зразків/с | VRAM пік %d МБ | ETA епохи %.0f хв",
                        ep + 1,
                        step,
                        steps_per_epoch,
                        tot / nb,
                        seen / el,
                        torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else 0,
                        el / step * (steps_per_epoch - step) / 60,
                    )
                if max_steps and step >= max_steps:
                    break
        el = time.perf_counter() - t0
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                vt += batch_loss(batch).item()
                vn += 1
        tl, vl = tot / max(nb, 1), vt / max(vn, 1)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["epoch_seconds"].append(round(el, 1))
        history["samples_per_s"].append(round(seen / el, 2))
        improved = vl < best
        log.info(
            "%s епоха %d/%d | train %.4f | val %.4f | %.0f с%s",
            kind,
            ep + 1,
            epochs,
            tl,
            vl,
            el,
            " | best" if improved else "",
        )
        if improved:
            best, best_epoch, bad = vl, ep + 1, 0
            model.save(run_dir)
        else:
            bad += 1
            if patience and bad >= patience:
                stopped = True
                break
    full_epoch_s = None
    if history["samples_per_s"]:
        full_epoch_s = round(len(ds["train"]) / history["samples_per_s"][-1])
    cfg = {
        "decoder": kind,
        "base_model": base_model,
        "section": section,
        "prompt": model.prompt,
        "lora": lora,
        **extra,
        "decoding": dict(LLM_DEFAULT_DECODING),
        "splits": {k: len(v) for k, v in splits.items()},
        "limit": limit,
        "val_limit": val_limit,
        "max_steps": max_steps,
        "hparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "lr": lr,
            "max_target_tokens": max_target_tokens,
            "gradient_checkpointing": gradient_checkpointing,
            "patience": patience,
            "seed": seed,
        },
        "params": counts,
        "init_from": init_meta,
        "history": history,
        "best_val_loss": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "stopped_early": stopped,
        "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else None,
        "est_full_epoch_seconds": full_epoch_s,
        "duration": str(datetime.now() - start),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_config(run_dir, cfg)
    return run_dir


def create_zeroshot_run(
    base_model: str,
    name: str,
    section: str = "findings",
    quant: str | None = "4bit",
    prompt: str | None = None,
    system_prompt: str | None = "You are an expert radiologist.",
    image_longest: int | None = None,
    paths: ProjectPaths | None = None,
) -> Path:
    """B4: тека runs/nlp_<дата>_zs_<name>/ з nlp_config.json (decoder vlm-zs) — без тренування, для eval-nlp."""
    from mediscan.models.report_models import LLM_DEFAULT_DECODING, SECTION_PROMPTS, write_config

    paths = paths or get_paths()
    run_dir = paths.runs_root / f"nlp_{datetime.now():%Y%m%d_%H%M%S}_zs_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_config(
        run_dir,
        {
            "decoder": "vlm-zs",
            "base_model": base_model,
            "section": section,
            "prompt": prompt or SECTION_PROMPTS[section],
            "system_prompt": system_prompt,
            "quant": quant,
            "image_longest": image_longest,
            "decoding": {**LLM_DEFAULT_DECODING, "no_repeat_ngram": 0},
            "note": (
                "готова VLM без донавчання; оцінювати лише на --subset official_test (бачила офіційний train MIMIC)"
            ),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    return run_dir


def read_cfg(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "nlp_config.json").read_text(encoding="utf-8"))
