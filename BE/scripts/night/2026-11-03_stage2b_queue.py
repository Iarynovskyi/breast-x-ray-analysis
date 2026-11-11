"""Черга доробок етапу 2 (03.11.2026). Лог — BE/logs/queue_20261103.log, стан — logs/queue_20261103_state.json.

Запуск (відокремленим процесом, один GPU-процес за раз; метрики CheXbert / RadGraph / BERTScore — на CPU):
  python -X utf8 scripts/night/2026-11-03_stage2b_queue.py [--steps e0,e1,...] [--force]

Кроки:
  e0      повторна оцінка B0 (findings, повний val, --consistency) -> nlp_samples_findings.csv.gz      ~12 хв
  e1      те саме для B1                                                                              ~12 хв
  cmp01   compare-nlp B1 B0 (парний bootstrap по пацієнтах, CPU)                                       ~1 хв
  b4      MedGemma-4B-it 4-біт zero-shot: спершу 5 знімків strict_val ∩ official_test, потім усі 31     ~25 хв
          (перше завантаження ~8.6 ГБ). Test — ні (правило 7, рішення автора).
  b1both  B1 transformer --section both (FINDINGS + IMPRESSION), ті самі гіперпараметри, що в B1;
          оцінка both (--consistency), findings (--consistency) і findings official_test                ~60 хв
  e0old   оцінка B0 старого (F+I, зараз у models/nlp) у режимі both з --consistency                    ~15 хв
  cmpboth compare-nlp B1both B0old (both) і B1both B1 (findings)                                        ~2 хв
  b2q3    Qwen2.5-0.5B: ще 3 епохи з рану b2q (--init-from, LR 1e-4, новий цикл warmup + cosine)
          + оцінка як у b2q                                                                              ~60 хв
  bench   mediscan benchmark --nlp-runs для нових ранів                                                 ~5 хв

Нічого не промоутиться і не комітиться. Збій кроку не зупиняє чергу; повторний запуск пропускає кроки ok
(--force — перерахувати; завершене тренування не повторюється, якщо в стані є тека з nlp_config.json).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

BE = Path(__file__).resolve().parents[2]
MEDISCAN = r"D:\diploma\.venv\Scripts\mediscan.exe"
LOG = BE / "logs" / "queue_20261103.log"
STATE = BE / "logs" / "queue_20261103_state.json"
RUNS = BE / "runs"
F = ["--section", "findings"]
B = ["--section", "both"]
CPU_METRICS = ["--examples", "0", "--lit-device", "cpu"]

B0 = "nlp_20261102_160148_convnext_small_attn_findings"
B1 = "nlp_20261102_203733_convnext_small_transformer_findings"
B0OLD = "nlp_20261029_163514_convnext_small_attn"
QWEN = "nlp_20261103_043752_llm_qwen2.5-0.5b_findings"
MEDGEMMA = "google/medgemma-4b-it"
OUT_BENCH = BE.parent / "docs" / "reports" / "benchmark_nlp_2026-11-03b.json"  # не перезаписувати ранковий

TRAIN = {
    "b1both": ["train-nlp", "--decoder", "transformer", "--cache-features", *B, "--epochs", "25", "--batch-size",
               "32", "--lr", "3e-4", "--patience", "4"],
    "b2q3": ["train-nlp", "--decoder", "llm", "--base-model", "Qwen/Qwen2.5-0.5B-Instruct", *F, "--epochs", "3",
             "--batch-size", "8", "--grad-accum", "4", "--lr", "1e-4", "--val-limit", "1000", "--patience", "1",
             "--init-from", QWEN],
}
STEPS = ("e0", "e1", "cmp01", "b4", "b1both", "e0old", "cmpboth", "b2q3", "bench")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [queue] {msg}\n")


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"steps": {}, "runs": {}}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def wait_gpu() -> None:
    while True:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=60,
            ).stdout
        except Exception:
            return
        pids = [x.strip() for x in out.splitlines() if x.strip()]
        if not pids:
            return
        log(f"GPU зайнята процесами {pids} — чекаю 5 хв")
        time.sleep(300)


def run(args: list[str]) -> int:
    log("$ mediscan " + " ".join(args))
    env = {**os.environ, "PYTHONUTF8": "1", "MEDISCAN_CUDA_MEM_FRACTION": "0.85"}
    with open(LOG, "a", encoding="utf-8") as f:
        p = subprocess.run([MEDISCAN, *args], cwd=BE, stdout=f, stderr=subprocess.STDOUT, env=env)
    log(f"exit {p.returncode}")
    return p.returncode


def new_run(before: set[str]) -> str | None:
    new = sorted({d.name for d in RUNS.glob("nlp_*") if d.is_dir()} - before)
    return new[-1] if new else None


def has_samples(run_name: str, name: str) -> bool:
    return (RUNS / run_name / name).exists()


def ev(run_name: str, sec: list[str], extra: list[str], bs: str, samples: str, force: bool) -> bool:
    if not force and has_samples(run_name, samples):
        log(f"{run_name}/{samples} уже є — пропускаю")
        return True
    return run(["eval-nlp", "--run", run_name, *sec, *extra, "--batch-size", bs, *CPU_METRICS]) == 0


def medgemma_access() -> bool:
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(MEDGEMMA, "config.json")
        return True
    except Exception as e:
        log(f"MedGemma недоступна ({type(e).__name__}) — крок b4 пропущено")
        return False


def train_step(step: str, st: dict) -> str | None:
    prev = st["runs"].get(step)
    if prev and (RUNS / prev / "nlp_config.json").exists():
        log(f"{step}: тренування вже завершене ({prev}) — лише оцінка")
        return prev
    before = {d.name for d in RUNS.glob("nlp_*") if d.is_dir()}
    rc = run(TRAIN[step])
    name = new_run(before)
    if rc != 0 or not name or not (RUNS / name / "nlp_config.json").exists():
        return None
    st["runs"][step] = name
    save_state(st)
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true")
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
            if step == "e0":
                ok = ev(B0, F, ["--consistency"], "64", "nlp_samples_findings.csv.gz", a.force)
            elif step == "e1":
                ok = ev(B1, F, ["--consistency"], "32", "nlp_samples_findings.csv.gz", a.force)
            elif step == "cmp01":
                ok = run(["compare-nlp", B1, B0]) == 0
            elif step == "b4":
                ok = False
                if medgemma_access():
                    name = st["runs"].get("b4")
                    if not name or not (RUNS / name / "nlp_config.json").exists():
                        before = {d.name for d in RUNS.glob("nlp_*") if d.is_dir()}
                        run(["nlp-zeroshot", "--base-model", MEDGEMMA, "--name", "medgemma4b", *F])
                        name = new_run(before)
                    if name:
                        st["runs"]["b4"] = name
                        save_state(st)
                        smoke = RUNS / name / "nlp_metrics_findings_official_test_smoke5.json"
                        ok = run(["eval-nlp", "--run", name, *F, "--subset", "official_test", "--limit", "5",
                                  "--examples", "5", "--batch-size", "1", "--lit-metrics", "none",
                                  "--out", str(smoke)]) == 0
                        if ok:
                            ok = ev(name, F, ["--subset", "official_test", "--consistency"], "2",
                                    "nlp_samples_findings_official_test.csv.gz", a.force)
            elif step == "b1both":
                name = train_step("b1both", st)
                ok = name is not None
                if ok:
                    ok &= ev(name, B, ["--consistency"], "32", "nlp_samples.csv.gz", a.force)
                    ok &= ev(name, F, ["--consistency"], "32", "nlp_samples_findings.csv.gz", a.force)
                    ok &= ev(name, F, ["--subset", "official_test"], "32",
                             "nlp_samples_findings_official_test.csv.gz", a.force)
            elif step == "e0old":
                ok = ev(B0OLD, B, ["--consistency"], "64", "nlp_samples.csv.gz", a.force)
            elif step == "cmpboth":
                name = st["runs"].get("b1both")
                ok = bool(name)
                if ok:
                    ok &= run(["compare-nlp", name, B0OLD, "--samples", "nlp_samples.csv.gz"]) == 0
                    ok &= run(["compare-nlp", name, B1]) == 0
            elif step == "b2q3":
                name = train_step("b2q3", st)
                ok = name is not None
                if ok:
                    ok &= ev(name, F, ["--consistency"], "16", "nlp_samples_findings.csv.gz", a.force)
                    ok &= ev(name, F, ["--subset", "official_test"], "16",
                             "nlp_samples_findings_official_test.csv.gz", a.force)
            elif step == "bench":
                runs = [st["runs"][k] for k in ("b1both", "b2q3", "b4") if st["runs"].get(k)]
                ok = bool(runs) and run(["benchmark", "--device", "cuda", "--api-images", "20", "--out",
                                         str(OUT_BENCH), "--nlp-runs", ",".join(runs)]) == 0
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
