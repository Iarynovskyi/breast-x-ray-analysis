"""Швидкодія `mediscan benchmark` (02.11.2026): параметри, розмір ваг, GFLOPs, затримка, пропускна здатність, VRAM.

Що міряється:
- класифікатор (чемпіон або будь-який ран) і ансамбль (усі члени послідовно, як в API: середнє логітів):
  параметри (усього / що навчались — повне донавчання, тож усі), розмір файлів ваг, GMACs і GFLOPs на знімок
  (torch.utils.flop_counter рахує FLOPs = 2 x MAC для згорток і матмножень; GMACs = GFLOPs / 2. У статтях
  ConvNeXt / timm «FLOPs» — це насправді MACs: ConvNeXt-S 8.7 «GFLOPs» @224 = наші ~17.4 GFLOPs = 8.7 GMACs;
  @256 x (256/224)^2 -> 22.7 GFLOPs = 11.3 GMACs), затримка batch=1 (медіана і p95 по n_runs після warm-up) на GPU
  fp32 / fp16 (autocast) і CPU fp32, пропускна здатність на GPU для batch 16/32, пікова VRAM
  (torch.cuda.max_memory_allocated);
- NLP (models/nlp): параметри енкодера (заморожений) і декодера (навчався), розмір ваг, час генерації одного звіту
  (greedy, max_len і no_repeat_ngram з nlp_config.json), токенів/с — на справжніх знімках val (лише локально);
- API: повний час POST /api/analyze (класифікація + NLP + фільтри звіту + захист входу) через TestClient на сервісі
  чемпіона з налаштуваннями configs/api.yaml, і окремо analyze + /api/heatmap (Grad-CAM для top-класу); плюс
  один і той самий знімок у 256 px, 2048 px і в оригіналі (звіт той самий, тож різниця — ціна декодування й
  ресайзу). Знімки val для API — перші файли strict_val; серед них є повні оригінали (до 3056 px), розміри в json;
- опційно ONNX (onnxruntime, CPUExecutionProvider): експорт класифікатора й затримка на CPU, max |Δ логітів|.

Числа залежать від заліза й навантаження: тому в json є hardware (GPU, драйвер, CPU, RAM, torch, CUDA) і
`gpu_busy_at_start` (утилізація / пам'ять з nvidia-smi перед стартом).
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mediscan.utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------- залізо
def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2**30, 1)
        import os

        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (OSError, ValueError, AttributeError):
        return None


def gpu_status() -> dict[str, Any] | None:
    """Утилізація й зайнята пам'ять з nvidia-smi (None — nvidia-smi немає)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    name, drv, util, used, total = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"name": name, "driver": drv, "util_pct": int(util), "mem_used_mb": int(used), "mem_total_mb": int(total)}


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cpu": _cpu_name(),
        "cpu_threads_torch": torch.get_num_threads(),
        "ram_gb": _ram_gb(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": p.name,
            "vram_gb": round(p.total_memory / 2**30, 1),
            "capability": f"sm_{p.major}{p.minor}",
        }
        st = gpu_status()
        if st:
            info["gpu"]["driver"] = st["driver"]
    return info


# ---------------------------------------------------------------- примітиви
def count_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def file_mb(path: Path) -> float:
    return round(Path(path).stat().st_size / 2**20, 1)


def gflops(model: torch.nn.Module, x: torch.Tensor) -> float:
    """GFLOPs одного прямого проходу (FLOPs = 2 x MAC, як рахує torch.utils.flop_counter)."""
    from torch.utils.flop_counter import FlopCounterMode

    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        model(x)
    return round(fc.get_total_flops() / x.shape[0] / 1e9, 3)


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn: Callable[[], Any], device, n_runs: int, warmup: int) -> dict[str, float]:
    """Медіана / p95 / середнє (мс) по n_runs викликів після warmup."""
    for _ in range(warmup):
        fn()
    _sync(device)
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        ts.append((time.perf_counter() - t0) * 1000)
    return {
        "median_ms": round(statistics.median(ts), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "mean_ms": round(statistics.fmean(ts), 2),
        "n": n_runs,
    }


def _forward(models, xs, amp: bool):
    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return [m(x) for m, x in zip(models, xs, strict=True)]

    return run


# ---------------------------------------------------------------- класифікатор / ансамбль
def bench_classifier(
    target: str,
    devices: tuple[str, ...] = ("cuda", "cpu"),
    n_runs: int = 100,
    warmup: int = 20,
    batches: tuple[int, ...] = (16, 32),
    cpu_runs: int | None = None,
) -> dict[str, Any]:
    from mediscan.evaluation.targets import resolve_target
    from mediscan.models.registry import build_model

    t = resolve_target(target)
    res: dict[str, Any] = {
        "target": t.name,
        "kind": t.kind,
        "members": [
            {"run": m.run, "arch": m.arch, "img_size": m.spec.img_size, "weights_mb": file_mb(m.weights)}
            for m in t.members
        ],
    }
    cpu_models = [build_model(m.arch, str(m.weights), "cpu") for m in t.members]
    sizes = [m.spec.img_size for m in t.members]
    res["params_total"] = sum(count_params(m) for m in cpu_models)
    res["params_trainable"] = res["params_total"]  # повне донавчання (після 2 епох linear probing)
    res["weights_mb"] = round(sum(m["weights_mb"] for m in res["members"]), 1)
    res["gflops"] = round(sum(gflops(m, torch.randn(1, 3, s, s)) for m, s in zip(cpu_models, sizes, strict=True)), 3)
    res["gmacs"] = round(res["gflops"] / 2, 3)  # FlopCounterMode: FLOPs = 2 x MAC
    res["latency_batch1"] = {}
    res["throughput"] = {}
    res["peak_vram_mb"] = {}
    for dev in devices:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        models = cpu_models if dev == "cpu" else [m.to(dev) for m in cpu_models]
        xs = [torch.randn(1, 3, s, s, device=dev) for s in sizes]
        modes = (("fp32", False), ("fp16_amp", True)) if dev == "cuda" else (("fp32", False),)
        for name, amp in modes:
            key = f"{dev}_{name}"
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            runs = n_runs if dev == "cuda" else (cpu_runs or n_runs)
            res["latency_batch1"][key] = time_fn(_forward(models, xs, amp), dev, runs, warmup if dev == "cuda" else 5)
            if dev == "cuda":
                res["peak_vram_mb"][f"{key}_b1"] = round(torch.cuda.max_memory_allocated() / 2**20)
                for b in batches:
                    xb = [torch.randn(b, 3, s, s, device=dev) for s in sizes]
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        tm = time_fn(_forward(models, xb, amp), dev, max(10, n_runs // 5), 3)
                    except torch.OutOfMemoryError:
                        res["throughput"][f"{key}_b{b}"] = None
                        torch.cuda.empty_cache()
                        continue
                    res["throughput"][f"{key}_b{b}"] = round(b / (tm["median_ms"] / 1000), 1)
                    res["peak_vram_mb"][f"{key}_b{b}"] = round(torch.cuda.max_memory_allocated() / 2**20)
        if dev == "cuda":
            for m in cpu_models:
                m.to("cpu")
            torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- ONNX
def bench_onnx(target: str, out_dir: Path, n_runs: int = 100) -> dict[str, Any]:
    """Експорт одиночного класифікатора в ONNX + затримка onnxruntime на CPU. Ансамбль не експортується."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        return {"error": f"onnxruntime немає: {e}"}
    from mediscan.evaluation.targets import resolve_target
    from mediscan.models.registry import build_model

    t = resolve_target(target)
    if t.kind != "single":
        return {"error": "ONNX — лише для одиночного рану"}
    m = t.members[0]
    model = build_model(m.arch, str(m.weights), "cpu")
    x = torch.randn(1, 3, m.spec.img_size, m.spec.img_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{m.run}.onnx"
    t0 = time.perf_counter()
    exporter = "torchscript"
    try:
        torch.onnx.export(
            model, (x,), str(path), input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False
        )
    except Exception as e:
        log.warning("ONNX (dynamo=False) не вдався: %s — пробую dynamo=True", e)
        exporter = "dynamo"
        torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["logits"], dynamo=True)
    export_s = round(time.perf_counter() - t0, 1)
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    xn = x.numpy()
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {sess.get_inputs()[0].name: xn})[0]
    lat = time_fn(lambda: sess.run(None, {sess.get_inputs()[0].name: xn}), "cpu", n_runs, 5)
    return {
        "run": m.run,
        "exporter": exporter,
        "export_s": export_s,
        "onnx_mb": file_mb(path),
        "path": str(path),
        "max_abs_logit_diff": float(np.abs(ref - got).max()),
        "onnxruntime": ort.__version__,
        "cpu_fp32": lat,
    }


# ---------------------------------------------------------------- NLP і API
def _val_images(n: int) -> list[bytes]:
    """Перші n знімків strict_val (шляхи з CSV, тека з фото не ліститься). Лише локально, нікуди не надсилаються."""
    import pandas as pd

    from mediscan.paths import get_paths

    paths = get_paths()
    rel = pd.read_csv(paths.split("strict_val.csv"), usecols=["jpg_path"], nrows=n * 2)["jpg_path"]
    out = []
    for r in rel:
        p = paths.image_path(r)
        if p.exists():
            out.append(p.read_bytes())
        if len(out) == n:
            break
    if not out:
        raise FileNotFoundError("немає знімків strict_val на диску")
    return out


def _resized(jpeg: bytes, side: int) -> bytes:
    """Той самий знімок з довшою стороною side px (JPEG q95)."""
    import cv2

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = side / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def _hw(jpeg: bytes) -> str:
    import cv2

    h, w = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).shape[:2]
    return f"{h}x{w}"


def _stats(ts: list[float]) -> dict[str, float]:
    return {
        "median_ms": round(statistics.median(ts), 1),
        "p95_ms": round(float(np.percentile(ts, 95)), 1),
        "mean_ms": round(statistics.fmean(ts), 1),
        "n": len(ts),
    }


def bench_nlp_api(device: str, n_images: int = 20, warmup: int = 3) -> dict[str, Any]:
    """NLP-генерація і повний API на сервісі чемпіона (налаштування configs/api.yaml)."""
    from fastapi.testclient import TestClient

    from mediscan.api.app import create_app, load_settings
    from mediscan.api.service import MediScanService
    from mediscan.models.registry import nlp_config_path

    dev = torch.device(device)
    settings = load_settings()
    svc = MediScanService.from_champion(
        dev,
        use_nlp=True,
        threshold_method=settings["threshold_method"],
        strip_comparisons=bool(settings.get("strip_comparisons")),
        report_consistency=bool(settings.get("report_consistency")),
    )
    images = _val_images(n_images + warmup)
    res: dict[str, Any] = {
        "device": device,
        "n_images": n_images,
        "settings": {k: settings.get(k) for k in ("threshold_method", "strip_comparisons", "report_consistency")},
    }
    # --- NLP окремо
    nlp = svc.nlp
    if nlp is not None:
        cfg_path = Path(nlp_config_path())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cap = nlp.model
        pc = cap.param_counts() if hasattr(cap, "param_counts") else {"total": count_params(cap)}
        enc_mod = getattr(cap, "encoder", None)
        res["nlp"] = {
            "decoder": cfg.get("decoder", "lstm"),
            "encoder_arch": cfg.get("encoder_arch"),
            "params_total": pc["total"],
            "params_encoder_frozen": pc.get("frozen", 0),
            "params_trainable": pc.get("trainable", pc["total"]),
            "weights_mb": nlp_weights_mb(cfg_path.parent, cfg),
            "decoding": nlp.decoding,
            "encoder_gflops": gflops(enc_mod, torch.randn(1, 3, 256, 256, device=dev)) if enc_mod is not None else None,
        }
        ts, toks = [], 0
        for i, b in enumerate(images):
            x = svc.preprocess_nlp(b)
            _sync(dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                words = cap.generate(
                    x,
                    nlp.vocab,
                    method=nlp.decoding.get("method", "greedy"),
                    beam_size=nlp.decoding.get("beam_size", 3),
                    max_len=nlp.decoding.get("max_len", 160),
                    sos_prefix=nlp.sos_prefix,
                    no_repeat_ngram=nlp.decoding.get("no_repeat_ngram", 3),
                )
            _sync(dev)
            if i >= warmup:
                ts.append((time.perf_counter() - t0) * 1000)
                toks += len(words[0])
        res["nlp"]["generate"] = _stats(ts)
        res["nlp"]["tokens_per_report_mean"] = round(toks / len(ts), 1)
        res["nlp"]["tokens_per_s"] = round(toks / (sum(ts) / 1000), 1)
    # --- API
    app = create_app(service=svc, settings=settings)
    with TestClient(app) as c:

        def post(path, b, **data):
            r = c.post(path, files={"file": ("x.jpg", b, "image/jpeg")}, data=data or None)
            if r.status_code != 200:
                raise RuntimeError(f"{path}: {r.status_code} {r.text[:200]}")
            return r

        an, hm, both = [], [], []
        for i, b in enumerate(images):
            _sync(dev)
            t0 = time.perf_counter()
            j = post("/api/analyze", b).json()
            t1 = time.perf_counter()
            top = max(j["predictions"], key=lambda p: p["probability"])["id"]
            post("/api/heatmap", b, disease_id=str(top))
            t2 = time.perf_counter()
            if i >= warmup:
                an.append((t1 - t0) * 1000)
                hm.append((t2 - t1) * 1000)
                both.append((t2 - t0) * 1000)
        # той самий знімок у трьох розмірах: 256 px (як збережено MIMIC-256 / CheXpert-256), 2048 px і оригінал
        # (у MIMIC val частина файлів — повні оригінали до 3056 px). Звіт однаковий, різниця — декодування й ресайз.
        same, sizes = {}, {}
        for key, b in (("256", _resized(images[0], 256)), ("2048", _resized(images[0], 2048)), ("original", images[0])):
            sizes[key] = {"hw": _hw(b), "kb": round(len(b) / 1024)}
            for _ in range(warmup):
                post("/api/analyze", b)
            ts = []
            for _ in range(max(5, n_images // 2)):
                t0 = time.perf_counter()
                post("/api/analyze", b)
                ts.append((time.perf_counter() - t0) * 1000)
            same[key] = ts
    res["api"] = {
        "analyze": _stats(an),
        "heatmap": _stats(hm),
        "analyze_plus_heatmap": _stats(both),
        "same_image": {k: {**sizes[k], **_stats(v)} for k, v in same.items()},
        "val_images_hw": sorted({_hw(b) for b in images[warmup:]}),
        "note": (
            "TestClient (без мережі); analyze = CV + NLP + фільтри звіту + захист входу; heatmap = Grad-CAM top-класу"
        ),
    }
    return res


def nlp_weights_mb(run_dir: Path, cfg: dict) -> float | None:
    """Розмір власних файлів NLP-рану (nlp.pth / lora + prefix.pth); базова LLM/VLM з HF сюди не входить."""
    run_dir = Path(run_dir)
    files = [run_dir / "nlp.pth", run_dir / "prefix.pth", *(run_dir / "lora").glob("*")]
    files = [f for f in files if f.is_file()]
    if not files and cfg.get("weights"):
        from mediscan.paths import get_paths

        w = get_paths().root / cfg["weights"]
        files = [w] if w.exists() else []
    return round(sum(f.stat().st_size for f in files) / 2**20, 1) if files else None


def bench_nlp_run(run: str, device: str = "cuda", n_images: int = 20, warmup: int = 3) -> dict[str, Any]:
    """Один NLP-ран (будь-який декодер): параметри, розмір файлів, час одного звіту (batch 1), токени/с, пік VRAM.

    Знімки — перші файли strict_val (локально); препроцесинг — як у eval-nlp (тензор енкодера або сирий RGB).
    """
    import cv2

    from mediscan.data.transforms import get_transforms
    from mediscan.models.registry import find_run_dir
    from mediscan.training.nlp_trainer import load_nlp_run

    run_dir = Path(run) if Path(run).is_dir() else Path(find_run_dir(run))
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model, vocab, cfg = load_nlp_run(run_dir, dev)
    load_vram = torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else None
    rgb = getattr(model, "input_kind", "tensor") == "rgb"
    tf = None if rgb else get_transforms(is_train=False)
    dec = cfg.get("decoding") or {}
    ts, toks = [], 0
    for i, b in enumerate(_val_images(n_images + warmup)):
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = [im] if rgb else tf(image=im)["image"].unsqueeze(0).to(dev)
        _sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            words = model.generate(
                x,
                vocab,
                method=dec.get("method", "greedy"),
                beam_size=dec.get("beam_size", 3),
                max_len=dec.get("max_len", 160),
                sos_prefix=int(cfg.get("sos_prefix", 1)),
                no_repeat_ngram=dec.get("no_repeat_ngram", 3),
            )
        _sync(dev)
        if i >= warmup:
            ts.append((time.perf_counter() - t0) * 1000)
            toks += len(words[0])
    pc = model.param_counts() if hasattr(model, "param_counts") else {"total": count_params(model)}
    if isinstance(cfg.get("params"), dict) and "trainable" in cfg["params"]:
        # LoRA після merge_and_unload «зливається» в базові ваги: що навчалось — з конфігу тренування
        pc = {**pc, "trainable": cfg["params"]["trainable"]}
    out = {
        "run": run_dir.name,
        "decoder": cfg.get("decoder", "lstm"),
        "base_model": cfg.get("base_model"),
        "quant": cfg.get("quant"),
        "device": str(dev),
        "params": {k: v for k, v in pc.items() if k != "note"},
        "own_weights_mb": nlp_weights_mb(run_dir, cfg),
        "generate_batch1": _stats(ts),
        "words_per_report_mean": round(toks / max(len(ts), 1), 1),
        "words_per_s": round(toks / (sum(ts) / 1000), 1) if ts else None,
        "vram_after_load_mb": load_vram,
        "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else None,
        "decoding": dec,
    }
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def format_nlp_runs(rows: list[dict]) -> str:
    lines = [
        "| NLP-ран | декодер | параметри всього / навчались, млн | власні файли, МБ | 1 звіт (batch 1), мс | слів/с "
        "| VRAM після завантаження / пік, МБ |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        p = r["params"]
        lines.append(
            f"| {r['run']} | {r['decoder']}{' ' + r['base_model'] if r.get('base_model') else ''}"
            f"{' (' + r['quant'] + ')' if r.get('quant') else ''} | {p['total'] / 1e6:.1f} / "
            f"{p.get('trainable', 0) / 1e6:.2f} | {r['own_weights_mb']} | {_ms(r['generate_batch1'])} | "
            f"{r['words_per_s']} | {r['vram_after_load_mb']} / {r['peak_vram_mb']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- разом
def run_benchmark(
    targets: tuple[str, ...],
    devices: tuple[str, ...] = ("cuda", "cpu"),
    n_runs: int = 100,
    cpu_runs: int = 100,
    api_images: int = 20,
    with_nlp_api: bool = True,
    with_onnx: bool = True,
    out: Path | None = None,
) -> tuple[Path, dict]:
    from mediscan.paths import get_paths

    paths = get_paths()
    res: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "gpu_busy_at_start": gpu_status(),
        "settings": {"n_runs": n_runs, "cpu_runs": cpu_runs, "devices": list(devices), "cudnn_benchmark": False},
        "classifiers": {},
    }
    torch.backends.cudnn.benchmark = False  # як в API
    for t in targets:
        log.info("benchmark: класифікатор %s", t)
        res["classifiers"][t] = bench_classifier(t, devices, n_runs=n_runs, cpu_runs=cpu_runs)
    if with_onnx and targets:
        log.info("benchmark: ONNX %s", targets[0])
        try:
            res["onnx"] = bench_onnx(targets[0], paths.runs_root / "_bench", n_runs=cpu_runs)
        except Exception as e:
            res["onnx"] = {"error": f"{type(e).__name__}: {e}"}
    if with_nlp_api:
        res["nlp_api"] = {}
        for d in devices:
            if d == "cuda" and not torch.cuda.is_available():
                continue
            log.info("benchmark: NLP + API на %s", d)
            res["nlp_api"][d] = bench_nlp_api(d, n_images=api_images if d == "cuda" else max(5, api_images // 2))
            if d == "cuda":
                torch.cuda.empty_cache()
    out = Path(out) if out else paths.root.parent / "docs" / "reports" / f"benchmark_{datetime.now():%Y-%m-%d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, res


def _ms(d: dict | None) -> str:
    return "н/д" if not d else f"{d['median_ms']:.1f} ({d['p95_ms']:.1f})"


def format_benchmark(res: dict) -> str:
    """Markdown-таблиці (консоль і docs/experiments.md)."""
    hw = res["hardware"]
    gpu = hw.get("gpu") or {}
    lines = [
        f"Залізо: GPU {gpu.get('name', 'немає')} ({gpu.get('vram_gb', '?')} GB, {gpu.get('capability', '')}, драйвер "
        f"{gpu.get('driver', '?')}); CPU {hw['cpu']} (torch threads {hw['cpu_threads_torch']}); RAM {hw['ram_gb']} GB; "
        f"torch {hw['torch']}, CUDA {hw['cuda']}, cuDNN {hw['cudnn']}; {hw['os']}",
        "",
        "| Модель | Параметри, млн | Ваги, МБ | GMACs / GFLOPs на знімок | GPU fp32, мс | GPU fp16, мс | CPU fp32, мс "
        "| GPU fp32 / fp16, зн/с (b32) | VRAM b1 / b32, МБ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in res["classifiers"].items():
        lat, thr, vr = r["latency_batch1"], r["throughput"], r["peak_vram_mb"]
        lines.append(
            f"| {name} ({r['kind']}, {len(r['members'])} x) | {r['params_total'] / 1e6:.1f} | {r['weights_mb']} | "
            f"{r.get('gmacs', r['gflops'] / 2):.1f} / {r['gflops']:.1f} | "
            f"{_ms(lat.get('cuda_fp32'))} | {_ms(lat.get('cuda_fp16_amp'))} | "
            f"{_ms(lat.get('cpu_fp32'))} | {thr.get('cuda_fp32_b32', 'н/д')} / {thr.get('cuda_fp16_amp_b32', 'н/д')} | "
            f"{vr.get('cuda_fp32_b1', 'н/д')} / {vr.get('cuda_fp32_b32', 'н/д')} |"
        )
    lines.append("Затримка: медіана (p95), batch = 1. GMACs = GFLOPs / 2; «FLOPs» у статтях ConvNeXt / timm — це MACs.")
    o = res.get("onnx")
    if o:
        lines.append(
            f"ONNX ({o.get('run', '')}): "
            + (
                o["error"]
                if "error" in o
                else f"CPU onnxruntime {_ms(o['cpu_fp32'])} мс, {o['onnx_mb']} МБ, "
                f"max |Δ логітів| {o['max_abs_logit_diff']:.2e}"
            )
        )
    na = res.get("nlp_api") or {}
    if na:
        lines += [
            "",
            "| Пристрій | NLP: звіт, мс | токенів/с | токенів у звіті | API analyze, мс | + heatmap, мс "
            "| 1 знімок 256 / 2048 px / оригінал, мс |",
            "|---|---|---|---|---|---|---|",
        ]
        for d, r in na.items():
            n = r.get("nlp") or {}
            a = r["api"]
            lines.append(
                f"| {d} | {_ms(n.get('generate'))} | {n.get('tokens_per_s', 'н/д')} | "
                f"{n.get('tokens_per_report_mean', 'н/д')} | {_ms(a['analyze'])} | {_ms(a['analyze_plus_heatmap'])} | "
                + " / ".join(_ms(a["same_image"].get(k)) for k in ("256", "2048", "original"))
                + " |"
            )
        a0 = next(iter(na.values()))["api"]
        hw = a0.get("val_images_hw") or []
        lines.append(
            "Знімки для API — оригінали MIMIC val ("
            + (", ".join(hw[:1] + hw[-1:]) if hw else "див. json")
            + "); стовпець «1 знімок» — той самий знімок "
            + " / ".join(
                f"{k}: {v['hw']}" + (f", {v['kb']} КБ" if v.get("kb") else "") for k, v in a0["same_image"].items()
            )
            + "."
        )
        n = next((r["nlp"] for r in na.values() if r.get("nlp")), None)
        if n:
            lines.append(
                f"NLP ({n['decoder']}, енкодер {n['encoder_arch']}): параметри {n['params_total'] / 1e6:.1f} млн "
                f"(заморожений енкодер {n['params_encoder_frozen'] / 1e6:.1f}, навчались "
                f"{n['params_trainable'] / 1e6:.1f}), ваги {n['weights_mb']} МБ, "
                f"енкодер {n['encoder_gflops'] / 2:.1f} GMACs / {n['encoder_gflops']:.1f} GFLOPs; "
                f"декодування {n['decoding']}"
            )
    return "\n".join(lines)
