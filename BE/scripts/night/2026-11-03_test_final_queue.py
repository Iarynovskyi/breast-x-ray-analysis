"""Фінальна оцінка NLP на test (03.11.2026, дозвіл автора на ОДИН прогін, --final). Лог — logs/queue_20261103_test.log.

Запуск (один процес; GPU лише для генерації, CheXbert / RadGraph / BERTScore — на CPU):
  python -X utf8 scripts/night/2026-11-03_test_final_queue.py [--steps t_b0,...]

Кроки (strict_test, усі з --final):
  t_b0, t_b1, t_q3, t_b1bf   FINDINGS (--consistency): B0, B1, Qwen2.5-0.5B +3 еп., B1-both
  t_b1bb, t_b0ob             FINDINGS + IMPRESSION (--consistency): B1-both, B0 старий (модель API)
  t_off                      strict_test ∩ official_test, FINDINGS: MedGemma-4B zero-shot (4-біт), B0, B1, B1-both
  cmp                        compare-nlp (парний bootstrap по пацієнтах, CPU)

Повторний запуск пропускає кроки ok — щоб test не переоцінювався двічі. --force навмисно немає.
Нічого не промоутиться і не комітиться.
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
LOG = BE / "logs" / "queue_20261103_test.log"
STATE = BE / "logs" / "queue_20261103_test_state.json"
F = ["--section", "findings"]
B = ["--section", "both"]
TEST = ["--split", "test", "--final", "--examples", "0", "--lit-device", "cpu"]
OFF = ["--subset", "official_test"]

B0 = "nlp_20261102_160148_convnext_small_attn_findings"
B1 = "nlp_20261102_203733_convnext_small_transformer_findings"
Q3 = "nlp_20261103_132803_llm_qwen2.5-0.5b_findings"
B1BOTH = "nlp_20261103_113544_convnext_small_transformer"
B0OLD = "nlp_20261029_163514_convnext_small_attn"
MEDGEMMA = "nlp_20261103_112018_zs_medgemma4b"

SF = "nlp_samples_findings_test.csv.gz"
SB = "nlp_samples_test.csv.gz"
SO = "nlp_samples_findings_official_test_test.csv.gz"

EVALS = {
    "t_b0": [(B0, F, ["--consistency"], "64")],
    "t_b1": [(B1, F, ["--consistency"], "32")],
    "t_q3": [(Q3, F, ["--consistency"], "16")],
    "t_b1bf": [(B1BOTH, F, ["--consistency"], "32")],
    "t_b1bb": [(B1BOTH, B, ["--consistency"], "32")],
    "t_b0ob": [(B0OLD, B, ["--consistency"], "64")],
    "t_off": [(MEDGEMMA, F, OFF, "2"), (B0, F, OFF, "64"), (B1, F, OFF, "32"), (B1BOTH, F, OFF, "32")],
}
COMPARE = [
    (B1, B0, SF),
    (B1BOTH, B0OLD, SB),
    (B1BOTH, B1, SF),
    (Q3, B0, SF),
    (B1, MEDGEMMA, SO),
    (B1BOTH, MEDGEMMA, SO),
    (B0, MEDGEMMA, SO),
]
STEPS = (*EVALS, "cmp")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [queue] {msg}\n")


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"steps": {}}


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


def samples_name(sec: list[str], extra: list[str]) -> str:
    s = "nlp_samples" + ("" if sec == B else "_findings") + ("_official_test" if "--subset" in extra else "")
    return s + "_test.csv.gz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    a = ap.parse_args()
    st = load_state()
    log(f"старт: кроки {a.steps}")
    for step in [s.strip() for s in a.steps.split(",") if s.strip()]:
        if st["steps"].get(step) == "ok":
            log(f"{step}: уже ok — пропускаю (test не переоцінюємо)")
            continue
        wait_gpu()
        t0 = time.time()
        ok = True
        try:
            if step in EVALS:
                for run_name, sec, extra, bs in EVALS[step]:
                    if (BE / "runs" / run_name / samples_name(sec, extra)).exists():
                        log(f"{run_name}/{samples_name(sec, extra)} уже є — пропускаю")
                        continue
                    ok &= run(["eval-nlp", "--run", run_name, *sec, *extra, *TEST, "--batch-size", bs]) == 0
            elif step == "cmp":
                for ra, rb, smp in COMPARE:
                    ok &= run(["compare-nlp", ra, rb, "--samples", smp]) == 0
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
