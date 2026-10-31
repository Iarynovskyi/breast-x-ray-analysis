"""NLP-тренер (LSTM-декодер звітів) з виправленнями CLAUDE.md, розділ 8. CLI: `mediscan train-nlp`, `mediscan eval-nlp`.

Виправлено:
- 8.2 спліти по пацієнтах: train/val/test беруться зі strict_{train,val,test} (patient-disjoint), а не random_split;
  пари «знімок-звіт», яких немає в жодному спліті, не використовуються;
- 8.3 один <SOS>: лише Vocabulary.numericalize (nlp_config.sos_prefix = 1);
- 8.4 заморожений енкодер у eval(): drop_path і dropout енкодера вимкнені;
- 8.5 val/test без аугментацій;
- 8.6 vocab.json і nlp_config.json зберігаються поруч з вагами;
- 8.7 енкодер = CV-ран (дефолт — чемпіон; для ансамблю — найкращий одиночний член).

Додано 26.10: early stopping по val loss (`patience`), `limit` (smoke), кеш фіч замороженого енкодера
(`cache_features`: один прохід енкодера по train/val -> data/interim/nlp_features/; train тоді БЕЗ аугментацій
зображень, бо фічі пораховано один раз з eval-трансформами), промоушн у models/nlp/ з бекапом.

УВАГА: перенавчання NLP — лише з дозволу автора. Модуль не запускається автоматично.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from mediscan.constants import LABELS
from mediscan.data.transforms import get_transforms
from mediscan.models.captioner import CustomMedicalCaptioner, Vocabulary
from mediscan.paths import ProjectPaths, get_paths
from mediscan.utils.device import get_device
from mediscan.utils.logging import get_logger

log = get_logger(__name__)
# max_len 160: p95 довжини full_report = 147 токенів (train, 26.10); 60 обрізав 61% звітів
DEFAULT_DECODING = {"method": "greedy", "beam_size": 3, "max_len": 160, "no_repeat_ngram": 3}
DECODERS = ("lstm", "attn")


class ReportDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocabulary, transform, images_root: Path):
        self.df = df.reset_index(drop=True)
        self.vocab, self.transform, self.images_root = vocab, transform, Path(images_root)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.cvtColor(cv2.imread(str(self.images_root / row["jpg_path"])), cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        return img, torch.tensor(self.vocab.numericalize(str(row["full_report"])))  # один SOS


class ImageOnlyDataset(Dataset):
    """Лише зображення (eval-трансформи) — для кешу фіч і генерації в eval-nlp."""

    def __init__(self, df: pd.DataFrame, transform, images_root: Path):
        self.paths = df["jpg_path"].astype(str).tolist()
        self.transform, self.images_root = transform, Path(images_root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(str(self.images_root / self.paths[idx])), cv2.COLOR_BGR2RGB)
        return self.transform(image=img)["image"]


class CachedFeatureDataset(Dataset):
    """Кешовані фічі: g [N, D+14] і (для attn) просторова карта [N, L, D] у float16 (на GPU -> float32)."""

    def __init__(self, feats: np.ndarray, reports: list[str], vocab: Vocabulary, spatial: np.ndarray | None = None):
        self.feats, self.reports, self.vocab = torch.from_numpy(feats), reports, vocab
        self.spatial = None if spatial is None else torch.from_numpy(spatial)

    def __len__(self):
        return len(self.reports)

    def __getitem__(self, idx):
        cap = torch.tensor(self.vocab.numericalize(self.reports[idx]))
        if self.spatial is None:
            return self.feats[idx], cap
        return self.feats[idx], cap, self.spatial[idx]


class PadCollate:
    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        caps = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=self.pad_idx)
        if len(batch[0]) == 3:  # кеш attn: + просторова карта
            return imgs, caps, torch.stack([b[2] for b in batch])
        return imgs, caps


def patient_splits(paths: ProjectPaths, pairs_csv: Path | None = None) -> dict[str, pd.DataFrame]:
    """Пари зі звітом, розкладені за strict-сплітами (пацієнти не перетинаються)."""
    pairs = pd.read_csv(pairs_csv or paths.nlp("multimodal_dataset.csv"))
    out = {}
    for s in ("train", "val", "test"):
        ids = set(pd.read_csv(paths.split(f"strict_{s}.csv"), usecols=["jpg_path"])["jpg_path"])
        out[s] = pairs[pairs["jpg_path"].isin(ids)].copy()
    return out


def limit_split(df: pd.DataFrame, limit: int | None, seed: int = 42) -> pd.DataFrame:
    """Детермінована підвибірка (smoke). None -> без змін."""
    if not limit or len(df) <= limit:
        return df
    return df.sample(n=limit, random_state=seed).sort_index()


# ---------------------------------------------------------------- кеш фіч енкодера
def _cache_key(encoder_md5: str, split: str, df: pd.DataFrame) -> str:
    import hashlib

    h = hashlib.md5("\n".join(df["jpg_path"].astype(str)).encode("utf-8")).hexdigest()[:10]
    return f"{encoder_md5[:12]}_{split}_{len(df)}_{h}"


@torch.no_grad()
def compute_features(
    model: CustomMedicalCaptioner, df, paths, dev, is_xrv, batch_size, num_workers, spatial: bool = False
):
    """lstm: g [N, D+14]; spatial=True (attn): (g, карта [N, L, D] float16)."""
    model.encoder.eval()
    dl = DataLoader(
        ImageOnlyDataset(df, get_transforms(is_train=False, is_xrv=is_xrv), paths.images_root),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    gs, sps = [], []
    for x in dl:
        x = x.to(dev)
        if spatial:
            g, sp = model.spatial_and_global(x)
            sps.append(sp.half().cpu().numpy())
        else:
            g = model.encoder_features(x)
        gs.append(g.float().cpu().numpy())
    g_all = np.vstack(gs) if gs else np.zeros((0, 0), np.float32)
    return (g_all, np.concatenate(sps) if sps else None) if spatial else g_all


def spatial_cache_estimate_gb(model: CustomMedicalCaptioner, n: int, img_size: int, dev) -> tuple[float, tuple]:
    """Розмір кешу просторових карт (float16) для n знімків: один пробний прохід нулями."""
    with torch.no_grad():
        _, sp = model.spatial_and_global(torch.zeros(1, 3, img_size, img_size, device=dev))
    return n * sp.shape[1] * sp.shape[2] * 2 / 2**30, tuple(sp.shape[1:])


def cached_features(model, df, split, encoder_md5, paths, dev, is_xrv, batch_size, num_workers, spatial: bool = False):
    """Фічі енкодера для пар спліту: з кешу data/interim/nlp_features/ або один прохід енкодера.

    spatial=True (декодер attn) — окремий файл *_attn.npz з g і картою float16.
    Фічі — похідні знімків MIMIC (DUA): лишаються в data/ (не комітиться).
    """
    cache_dir = paths.interim_root / "nlp_features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{_cache_key(encoder_md5, split, df)}{'_attn' if spatial else ''}.npz"
    jp = df["jpg_path"].astype(str).tolist()
    if f.exists():
        with np.load(f, allow_pickle=False) as z:
            if list(z["jpg_path"]) == jp:
                log.info("Кеш фіч %s: %s", split, f.name)
                return (z["feats"], z["spatial"]) if spatial else z["feats"]
    if spatial:
        gb, shape = spatial_cache_estimate_gb(model, len(df), 256, dev)
        log.info("Кеш просторових карт %s: %d x %s float16 ≈ %.2f ГБ на диску й у RAM", split, len(df), shape, gb)
    log.info("Рахую фічі енкодера для %s (%d знімків) -> %s", split, len(df), f.name)
    res = compute_features(model, df, paths, dev, is_xrv, batch_size, num_workers, spatial=spatial)
    jpa = np.asarray(jp, dtype=np.str_)
    if spatial:
        np.savez(f, feats=res[0].astype(np.float32), spatial=res[1], jpg_path=jpa)
    else:
        np.savez(f, feats=res.astype(np.float32), jpg_path=jpa)
    return res


# ---------------------------------------------------------------- тренування
def train_nlp(
    encoder_arch: str,
    encoder_weights: str,
    run_dir: Path | None = None,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    embed_size: int = 256,
    hidden_size: int = 512,
    freq_threshold: int = 3,
    num_workers: int = 2,
    device: str = "auto",
    paths: ProjectPaths | None = None,
    pairs_csv: Path | None = None,
    patience: int | None = None,
    limit: int | None = None,
    cache_features: bool = False,
    encoder_run: str | None = None,
    seed: int = 42,
    decoder: str = "lstm",
) -> Path:
    from mediscan.utils.hashing import file_md5

    paths = paths or get_paths()
    dev = get_device(device)
    torch.manual_seed(seed)
    run_dir = Path(run_dir or paths.runs_root / f"nlp_{datetime.now():%Y%m%d_%H%M%S}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "nlp.pth").exists():
        raise FileExistsError(run_dir / "nlp.pth")

    splits = patient_splits(paths, pairs_csv)
    if limit:
        splits = {k: limit_split(v, limit, seed) for k, v in splits.items()}
    vocab = Vocabulary(freq_threshold)
    vocab.build_vocabulary(splits["train"]["full_report"].astype(str).tolist())  # словник лише з train
    vocab.save(run_dir / "vocab.json")
    is_xrv = encoder_arch == "xrv_densenet121"
    pad = vocab.stoi["<PAD>"]

    if decoder not in DECODERS:
        raise ValueError(f"decoder: {decoder!r}; доступні {DECODERS}")
    model = CustomMedicalCaptioner(
        embed_size, hidden_size, len(vocab), encoder_weights, model_name=encoder_arch, decoder=decoder
    )
    model.to(dev)
    attn = decoder == "attn"
    for p in model.encoder.parameters():
        p.requires_grad = False

    if cache_features:
        md5 = file_md5(encoder_weights)
        sets = {}
        for s in ("train", "val"):
            res = cached_features(
                model, splits[s], s, md5, paths, dev, is_xrv, max(batch_size, 32), num_workers, spatial=attn
            )
            g, sp = res if attn else (res, None)
            sets[s] = CachedFeatureDataset(g, splits[s]["full_report"].astype(str).tolist(), vocab, sp)
        train_dl = DataLoader(sets["train"], batch_size=batch_size, shuffle=True, collate_fn=PadCollate(pad))
        val_dl = DataLoader(sets["val"], batch_size=batch_size, shuffle=False, collate_fn=PadCollate(pad))
    else:

        def loader(df, train):
            ds = ReportDataset(df, vocab, get_transforms(is_train=train, is_xrv=is_xrv), paths.images_root)
            return DataLoader(
                ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, collate_fn=PadCollate(pad)
            )

        train_dl, val_dl = loader(splits["train"], True), loader(splits["val"], False)

    def step(x, caps, sp=None):
        if not cache_features:
            return model(x, caps)
        return model.forward_from_features(x, caps, None if sp is None else sp.to(dev).float())

    criterion = nn.CrossEntropyLoss(ignore_index=pad)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history: dict[str, list] = {"train_loss": [], "val_loss": []}
    best, best_epoch, bad = float("inf"), 0, 0
    stopped_early = False
    start = datetime.now()

    for epoch in range(epochs):
        model.train()
        model.encoder.eval()  # 8.4: заморожений енкодер без drop_path/dropout
        tot = 0.0
        for x, caps, *sp in train_dl:
            x, caps = x.to(dev), caps.to(dev)
            optimizer.zero_grad()
            out = step(x, caps, *sp)
            loss = criterion(out.reshape(-1, out.shape[2]), caps.reshape(-1))
            loss.backward()
            optimizer.step()
            tot += loss.item()
        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for x, caps, *sp in val_dl:
                x, caps = x.to(dev), caps.to(dev)
                out = step(x, caps, *sp)
                vtot += criterion(out.reshape(-1, out.shape[2]), caps.reshape(-1)).item()
        tl, vl = tot / max(len(train_dl), 1), vtot / max(len(val_dl), 1)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        improved = vl < best
        log.info(
            "NLP епоха %d/%d | train %.4f | val %.4f%s", epoch + 1, epochs, tl, vl, " | ⭐ best" if improved else ""
        )
        if improved:
            best, best_epoch, bad = vl, epoch + 1, 0
            torch.save(model.state_dict(), run_dir / "nlp.pth")
        else:
            bad += 1
            if patience and bad >= patience:
                log.info("Early stopping: val loss не покращувався %d епох (best epoch %d)", bad, best_epoch)
                stopped_early = True
                break

    cfg = {
        "weights": (run_dir / "nlp.pth").relative_to(paths.root).as_posix()
        if run_dir.is_relative_to(paths.root)
        else str(run_dir / "nlp.pth"),
        "vocab_file": "vocab.json",
        "encoder_arch": encoder_arch,
        "decoder": decoder,
        "encoder_run": encoder_run,
        "encoder_weights": str(encoder_weights),
        "embed_size": embed_size,
        "hidden_size": hidden_size,
        "vocab_size": len(vocab),
        "vocab_freq_threshold": freq_threshold,
        "sos_prefix": 1,
        "decoding": dict(DEFAULT_DECODING),
        "splits": {k: len(v) for k, v in splits.items()},
        "limit": limit,
        "cache_features": cache_features,
        "train_augmentation": not cache_features,
        "hparams": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "patience": patience, "seed": seed},
        "history": history,
        "best_val_loss": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "stopped_early": stopped_early,
        "duration": str(datetime.now() - start),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "nlp_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------- енкодер, промоушн
def resolve_encoder(encoder_run: str | None) -> tuple[str, str, str]:
    """(run_name, arch, weights) енкодера: явний ран, інакше чемпіон; для ансамблю — найкращий одиночний член."""
    from mediscan.evaluation.predict import run_arch
    from mediscan.models import registry

    if encoder_run:
        d = Path(registry.find_run_dir(encoder_run))
    else:
        info = registry.load_champion()
        d = Path(registry._abs(info["run_dir"]))
        if registry.is_ensemble(info):
            from mediscan.evaluation.ensemble import load_members

            members = load_members(d)["members"]
            best = max(members, key=lambda m: m.get("val_macro_14") or 0)
            log.info("Чемпіон — ансамбль: енкодер NLP = найкращий член %s (val %s)", best["run"], best["val_macro_14"])
            d = Path(registry.find_run_dir(best["run"]))
    if (d / "members.json").exists():
        raise ValueError(f"{d.name} — ансамбль; для NLP потрібен одиночний ран (--encoder-run)")
    w = d / "best.pth"
    if not w.exists():
        raise FileNotFoundError(f"Немає ваг енкодера {w}")
    return d.name, run_arch(d), str(w)


def promote_nlp(run_dir: Path, paths: ProjectPaths | None = None) -> Path:
    """nlp_<...>/ -> models/nlp/{nlp.pth, vocab.json, nlp_config.json}; старі файли -> *.bak_<дата>."""
    paths = paths or get_paths()
    cfg = json.loads((run_dir / "nlp_config.json").read_text(encoding="utf-8"))
    if cfg.get("limit"):
        raise ValueError("smoke-ран (--limit) не промоутиться в models/nlp/")
    dst = paths.models_root / "nlp"
    dst.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    for name in ("nlp.pth", "vocab.json", "nlp_config.json"):
        p = dst / name
        if p.exists():
            bak = dst / f"{name}.bak_{stamp}"
            if bak.exists():
                bak = dst / f"{name}.bak_{datetime.now():%Y%m%d_%H%M%S}"
            shutil.copy2(p, bak)  # копія, а не переміщення: оригінал лишається до успішного запису нового
            log.info("Бекап %s -> %s", p.name, bak.name)
    shutil.copy2(run_dir / "nlp.pth", dst / "nlp.pth")
    shutil.copy2(run_dir / "vocab.json", dst / "vocab.json")
    new_cfg = {k: v for k, v in cfg.items() if k not in ("history",)}
    new_cfg.update(
        weights=(dst / "nlp.pth").relative_to(paths.root).as_posix() if dst.is_relative_to(paths.root) else str(dst),
        vocab_file="vocab.json",
        source_run=run_dir.name,
        promoted_at=datetime.now().isoformat(timespec="seconds"),
    )
    (dst / "nlp_config.json").write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst


# ---------------------------------------------------------------- оцінка
def load_nlp_run(run_dir: Path, device) -> tuple[CustomMedicalCaptioner, Vocabulary, dict]:
    cfg = json.loads((run_dir / "nlp_config.json").read_text(encoding="utf-8"))
    vocab = Vocabulary.load(run_dir / cfg.get("vocab_file", "vocab.json"))
    model = CustomMedicalCaptioner(
        cfg["embed_size"],
        cfg["hidden_size"],
        len(vocab),
        None,
        model_name=cfg["encoder_arch"],
        decoder=cfg.get("decoder", "lstm"),
    )
    model.load_state_dict(torch.load(run_dir / "nlp.pth", map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), vocab, cfg


def evaluate_nlp(
    run_dir: Path,
    split: str = "val",
    final: bool = False,
    limit: int | None = None,
    method: str = "greedy",
    beam_size: int | None = None,
    max_len: int | None = None,
    batch_size: int = 32,
    num_workers: int = 2,
    device: str = "auto",
    paths: ProjectPaths | None = None,
    pairs_csv: Path | None = None,
    n_examples: int = 5,
    out_path: Path | None = None,
    consistency_run: str | Path | None = None,
    active_method: str = "f1",
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Генерація звітів на спліті + BLEU-1..4, ROUGE-L, METEOR, клінічна узгодженість -> nlp_metrics[_test].json.

    Повертає (метрики, приклади [(референс, згенероване)]). Тексти в json НЕ пишуться (DUA).
    consistency_run: CV-ран (тека) — тоді ще й метрики з фільтрами звіту API (порівняння / узгодженість з рівнями
    цього класифікатора, evaluation/report_filter.py) -> res["filters"]; рівні з кешу predictions_<split>.npz.
    """
    from mediscan.evaluation.text_metrics import clinical_consistency, label_report, text_report_metrics

    if split not in ("val", "test"):
        raise ValueError("split: val | test")
    if split == "test" and not final:
        raise PermissionError("Оцінка NLP на test лише з --final (правило 7)")
    paths = paths or get_paths()
    dev = get_device(device)
    model, vocab, cfg = load_nlp_run(run_dir, dev)
    df = limit_split(patient_splits(paths, pairs_csv)[split], limit)
    is_xrv = cfg["encoder_arch"] == "xrv_densenet121"
    dl = DataLoader(
        ImageOnlyDataset(df, get_transforms(is_train=False, is_xrv=is_xrv), paths.images_root),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    dec = {**DEFAULT_DECODING, **(cfg.get("decoding") or {}), "method": method}
    if beam_size:
        dec["beam_size"] = beam_size
    # max_len: явний аргумент > дефолт 160 (старі nlp_config.json мали 60, що обрізало 61% звітів)
    dec["max_len"] = max_len or max(int(dec.get("max_len", 0)), DEFAULT_DECODING["max_len"])
    hyps: list[str] = []
    word_lists: list[list[str]] = []
    for x in dl:
        words = model.generate(
            x.to(dev),
            vocab,
            method=dec["method"],
            beam_size=dec["beam_size"],
            max_len=dec["max_len"],
            sos_prefix=int(cfg.get("sos_prefix", 1)),
            no_repeat_ngram=dec["no_repeat_ngram"],
        )
        hyps += [" ".join(w) for w in words]
        word_lists += [list(w) for w in words]
    refs = df["full_report"].astype(str).tolist()
    res: dict[str, Any] = {
        "run": run_dir.name,
        "split": split,
        "n": len(refs),
        "limit": limit,
        "decoding": dec,
        "text": text_report_metrics(refs, hyps),
    }
    if set(LABELS) <= set(df.columns):  # мітки CheXpert з CSV (NaN -> 0, -1 маскується)
        res["clinical_vs_chexpert_labels"] = clinical_consistency(hyps, df[list(LABELS)].fillna(0).to_numpy())
    ref_lab = np.array([[label_report(r)[k] for k in LABELS] for r in refs])
    res["clinical_vs_reference_text"] = clinical_consistency(hyps, ref_lab)
    if consistency_run is not None:
        from mediscan.evaluation.report_filter import evaluate_filters, split_levels
        from mediscan.models.captioner import detokenize

        levels = split_levels(consistency_run, df["jpg_path"].tolist(), split=split, active=active_method)
        texts = [detokenize(w) if w else "" for w in word_lists]  # як в API: речення з крапкою й великої літери
        chex = df[list(LABELS)].fillna(0).to_numpy() if set(LABELS) <= set(df.columns) else None
        res["filters"] = evaluate_filters(texts, refs, levels, chex)
        res["filters_meta"] = {"cv_run": Path(consistency_run).name, "active_thresholds": active_method}
    res["generated_at"] = datetime.now().isoformat(timespec="seconds")
    suffix = ("" if dec["method"] == "greedy" else f"_{dec['method']}{dec['beam_size']}") + (
        "" if split == "val" else f"_{split}"
    )
    out = Path(out_path) if out_path else run_dir / f"nlp_metrics{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res["saved_to"] = str(out)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res, list(zip(refs, hyps, strict=True))[:n_examples]
