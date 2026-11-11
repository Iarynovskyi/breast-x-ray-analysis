"""Нічна черга етапу 2 (02.11.2026): декодери звітів B0–B4 на FINDINGS. Лог — BE/logs/night_20261102.log.

Запуск (лише з дозволу автора, відокремленим процесом):
  python -X utf8 scripts/night/2026-11-02_stage2_queue.py [--steps b0,b1,...] [--force] [--allow-test]

Кроки (по черзі; кожен декодер одразу оцінюється, тож результат є навіть при збої пізніших кроків):
  b0      attn (baseline) перенавчання на --section findings, 20 епох, patience 3                 ~1 год
  b1      transformer, 25 епох, patience 4                                                          ~50 хв
  b2s     llm SmolLM2-360M + LoRA, 3 епохи (batch 8 x accum 4), val-limit 1000                      ~55 хв
  b3s     vlm-ft SmolVLM-256M + LoRA, 2 епохи (batch 8 x accum 2), кеш знімків 512 px, val-limit 500 ~1 год 45 хв
  b2q     llm Qwen2.5-0.5B + LoRA, 3 епохи (опційно, якщо лишився час)                              ~1 год 40 хв
  b4      MedGemma-4B 4-біт без донавчання: лише якщо є доступ на HF; eval на val ∩ official test (31 пара);
          test ∩ official test (65 пар) — лише з --allow-test (рішення автора, правило 7)           ~20–40 хв
  bench   mediscan benchmark --nlp-runs для всіх нових ранів (GPU, batch 1)                         ~15 хв
Оцінка кожного рану (eval): eval-nlp --section findings --consistency (повний val, 2 942 пари, CheXbert / RadGraph /
BERTScore, фільтри API) + --subset official_test (31 пара).                                     ~10–25 хв на ран

Відновлення (02.11, після BSOD 0x116 о 17:01): якщо в стані вже є тека рану кроку з nlp_config.json (тренування
завершене), повторного тренування немає; оцінки, чий json уже записано, пропускаються. Усі процеси черги — зі
стелею VRAM MEDISCAN_CUDA_MEM_FRACTION=0.85 (utils/device.py).

Нічого не промоутиться і не комітиться. Збій кроку не зупиняє чергу. Стан — logs/night_20261102_state.json; кроки
зі статусом ok при повторному запуску пропускаються (--force — перерахувати). Перед кожним кроком черга чекає, доки
на GPU не лишиться сторонніх процесів.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

BE = Path(__file__).resolve().parents[2]
MEDISCAN = r"D:\diploma\.venv\Scripts\mediscan.exe"
LOG = BE / "logs" / "night_20261102.log"
STATE = BE / "logs" / "night_20261102_state.json"
RUNS = BE / "runs"
SEC = ["--section", "findings"]

TRAIN = {
    "b0": ["train-nlp", "--decoder", "attn", "--cache-features", *SEC, "--epochs", "20", "--batch-size", "64",
           "--patience", "3"],
    "b1": ["train-nlp", "--decoder", "transformer", "--cache-features", *SEC, "--epochs", "25", "--batch-size", "32",
           "--lr", "3e-4", "--patience", "4"],
    "b2s": ["train-nlp", "--decoder", "llm", "--base-model", "HuggingFaceTB/SmolLM2-360M-Instruct", *SEC, "--epochs",
            "3", "--batch-size", "8", "--grad-accum", "4", "--lr", "2e-4", "--val-limit", "1000", "--patience", "1"],
    "b3s": ["train-nlp", "--decoder", "vlm-ft", "--base-model", "HuggingFaceTB/SmolVLM-256M-Instruct", *SEC,
            "--epochs", "2", "--batch-size", "8", "--grad-accum", "2", "--lr", "2e-4", "--val-limit", "500",
            "--num-workers", "4", "--patience", "1"],
    "b2q": ["train-nlp", "--decoder", "llm", "--base-model", "Qwen/Qwen2.5-0.5B-Instruct", *SEC, "--epochs", "3",
            "--batch-size", "8", "--grad-accum", "4", "--lr", "2e-4", "--val-limit", "1000", "--patience", "1"],
}
STEPS = ("b0", "b1", "b2s", "b3s", "b2q", "b4", "bench")
EVAL_BATCH = {"b0": "64", "b1": "32", "b2s": "16", "b3s": "8", "b2q": "16", "b4": "2"}


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [queue] {msg}\n")


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"steps": {}, "runs": {}}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def gpu_foreign() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=60
        ).stdout
    except Exception:
        return []
    return [x.strip() for x in out.splitlines() if x.strip()]


def wait_gpu() -> None:
    while True:
        pids = gpu_foreign()
        if not pids:
            return
        log(f"GPU зайнята процесами {pids} — чекаю 5 хв")
        time.sleep(300)


def run(args: list[str]) -> int:
    log("$ mediscan " + " ".join(args))
    with open(LOG, "a", encoding="utf-8") as f:
        env = {**__import__("os").environ, "PYTHONUTF8": "1", "MEDISCAN_CUDA_MEM_FRACTION": "0.85"}
        p = subprocess.run([MEDISCAN, *args], cwd=BE, stdout=f, stderr=subprocess.STDOUT, env=env)
    log(f"exit {p.returncode}")
    return p.returncode


def new_run(before: set[str]) -> str | None:
    after = {d.name for d in RUNS.glob("nlp_*") if d.is_dir()}
    new = sorted(after - before)
    return new[-1] if new else None


def eval_complete(path: Path) -> bool:
    """json оцінки є і жодна літературна метрика не впала (02.11 17:00: CUDA illegal memory access -> {"error"})."""
    if not path.exists():
        return False
    try:
        lit = json.loads(path.read_text(encoding="utf-8")).get("literature") or {}
    except json.JSONDecodeError:
        return False
    return bool(lit) and not any(isinstance(v, dict) and "error" in v for v in lit.values())


def evaluate(run_name: str, key: str) -> bool:
    bs = EVAL_BATCH.get(key, "16")
    ok = True
    for out, extra in (
        ("nlp_metrics_findings.json", ["--consistency"]),
        ("nlp_metrics_findings_official_test.json", ["--subset", "official_test"]),
    ):
        if eval_complete(RUNS / run_name / out):
            log(f"{run_name}/{out} уже є — пропускаю")
            continue
        ok &= run(["eval-nlp", "--run", run_name, *SEC, *extra, "--examples", "0", "--batch-size", bs,
                   "--lit-device", "cpu"]) == 0
    return ok


def medgemma_access() -> bool:
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download("google/medgemma-4b-it", "config.json")
        return True
    except Exception as e:
        log(f"MedGemma недоступна ({type(e).__name__}): прийми умови на HF / перевір токен — крок b4 пропущено")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-test", action="store_true", help="B4 ще й на test ∩ official test (--final)")
    a = ap.parse_args()
    st = load_state()
    log(f"старт: кроки {a.steps}")
    for step in [s.strip() for s in a.steps.split(",") if s.strip()]:
        if st["steps"].get(step) == "ok" and not a.force:
            log(f"{step}: уже ok — пропускаю")
            continue
        wait_gpu()
        t0 = time.time()
        try:
            if step in TRAIN:
                prev = st["runs"].get(step)
                if prev and (RUNS / prev / "nlp_config.json").exists():
                    log(f"{step}: тренування вже завершене ({prev}) — лише оцінка")
                    rc, name = 0, prev
                else:
                    before = {d.name for d in RUNS.glob("nlp_*") if d.is_dir()}
                    rc = run(TRAIN[step])
                    name = new_run(before)
                if name:
                    st["runs"][step] = name
                    save_state(st)
                ok = rc == 0 and name is not None and evaluate(name, step)
            elif step == "b4":
                ok = False
                if medgemma_access():
                    before = {d.name for d in RUNS.glob("nlp_*") if d.is_dir()}
                    run(["nlp-zeroshot", "--base-model", "google/medgemma-4b-it", "--name", "medgemma4b", *SEC])
                    name = new_run(before)
                    if name:
                        st["runs"][step] = name
                        save_state(st)
                        ok = run(["eval-nlp", "--run", name, *SEC, "--subset", "official_test", "--consistency",
                                  "--examples", "0", "--batch-size", "2", "--lit-device", "cpu"]) == 0
                        if a.allow_test:
                            ok &= run(["eval-nlp", "--run", name, "--split", "test", "--final", *SEC, "--subset",
                                       "official_test", "--examples", "0", "--batch-size", "2", "--lit-device", "cpu"]) == 0
            elif step == "bench":
                runs = ["nlp_20261029_163514_convnext_small_attn", *st["runs"].values()]
                ok = run(["benchmark", "--device", "cuda", "--api-images", "20", "--nlp-runs", ",".join(runs)]) == 0
            else:
                log(f"{step}: невідомий крок")
                continue
        except Exception:
            log(traceback.format_exc())
            ok = False
        st["steps"][step] = "ok" if ok else "failed"
        st.setdefault("minutes", {})[step] = round((time.time() - t0) / 60, 1)
        save_state(st)
        log(f"{step}: {'ok' if ok else 'FAILED'} за {st['minutes'][step]} хв")
    log("черга завершена")


if __name__ == "__main__":
    main()
