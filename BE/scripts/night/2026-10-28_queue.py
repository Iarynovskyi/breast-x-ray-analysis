"""Нічна черга 28.10.2026 (запускається ВІДОКРЕМЛЕНИМ процесом, лог — BE/logs/night_20261028.log).

Кроки (усі тренування з runtime.num_workers=4 і --no-promote; нічого не промоутиться, крім run_055):
  promote055   mediscan promote run_055 — лише якщо чемпіон ще не run_055
  v2t_pre      chexpert_pretrain_convnextv2_tiny
  v2t_ft       mimic_finetune_convnextv2_tiny_from_chexpert, model.init_from = best.pth рану v2t_pre (знаходиться
               за фактом: нова тека run_NNN_* після кроку, номер не вгадується)
  mixed_ft054  mixed_mimic_chexpert з run_054, backbone ×0.15, 6 епох, warmup 1, тег mixed_ft054
  photoaug     cs_photoaug_ft055
  eval         eval-domains + robustness для run_055, ens_004 і кожного нового рану цієї ночі

Збій кроку не зупиняє чергу (наступні кроки йдуть далі; v2t_ft без v2t_pre пропускається). Стан —
logs/night_20261028_state.json. Повторний запуск лише окремих кроків:
  python -X utf8 scripts/night/2026-10-28_queue.py --steps v2t_ft,eval
(кроки зі статусом ok пропускаються, якщо не передати --force). Перед кожним кроком черга чекає, доки на GPU не
лишиться сторонніх процесів (nvidia-smi), тож паралельно з іншим тренуванням вона нічого не запустить.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

BE = Path(__file__).resolve().parents[2]
VENV = Path(r"D:\diploma\.venv\Scripts")
MEDISCAN = str(VENV / "mediscan.exe")
LOG = BE / "logs" / "night_20261028.log"
STATE = BE / "logs" / "night_20261028_state.json"
RUNS = BE / "runs"
W = "runtime.num_workers=4"

STEPS = ("promote055", "v2t_pre", "v2t_ft", "mixed_ft054", "photoaug", "eval")
TRAIN = {
    "v2t_pre": ["experiment=chexpert_pretrain_convnextv2_tiny", W],
    "mixed_ft054": [
        "experiment=mixed_mimic_chexpert",
        "model.init_from=runs/run_054_convnext_small_chexpert_pre8/best.pth",
        "model.backbone_lr_mult=0.15",
        "train.epochs=6",
        "train.warmup_epochs=1",
        "experiment.tag=mixed_ft054",
        W,
    ],
    "photoaug": ["experiment=cs_photoaug_ft055", W],
}
EVAL_BASE = ["run_055", "ens_004"]


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [queue] {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"steps": {}, "started_at": datetime.now().isoformat(timespec="seconds")}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def gpu_foreign_pids() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        ).stdout
    except Exception as e:  # nvidia-smi недоступний — не блокуємо чергу
        log(f"nvidia-smi: {e}")
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def wait_gpu_free() -> None:
    waited = 0
    while True:
        busy = gpu_foreign_pids()
        if not busy:
            if waited:
                log(f"GPU вільна після {waited // 60} хв очікування")
            return
        if waited % 600 == 0:
            log(f"GPU зайнята ({busy}) — чекаю")
        time.sleep(60)
        waited += 60


def run_cmd(args: list[str]) -> int:
    """mediscan ... з виводом у лог (рядки з часом)."""
    env = {**os.environ, "PYTHONUTF8": "1", "TQDM_MININTERVAL": "60", "PYTHONUNBUFFERED": "1"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    log("$ mediscan " + " ".join(args))
    with open(LOG, "a", encoding="utf-8") as f:
        p = subprocess.Popen(
            [MEDISCAN, *args], cwd=BE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        assert p.stdout is not None
        for line in p.stdout:
            for part in line.replace("\r", "\n").splitlines():
                if part.strip():
                    f.write(f"  {part}\n")
            f.flush()
        rc = p.wait()
    log(f"код виходу {rc}")
    return rc


def run_dirs() -> set[str]:
    return {d.name for d in RUNS.iterdir() if d.is_dir() and re.match(r"^run_\d{3}_", d.name)}


def new_run(before: set[str]) -> str | None:
    """Нова тека рану з best.pth (якщо кілька — з найбільшим номером)."""
    new = sorted(n for n in run_dirs() - before if (RUNS / n / "best.pth").exists())
    return new[-1] if new else None


def champion_run() -> str:
    try:
        return json.loads((BE / "models" / "champion.json").read_text(encoding="utf-8")).get("run", "")
    except Exception:
        return ""


def do_step(name: str, st: dict) -> None:
    rec = {"status": "running", "start": datetime.now().isoformat(timespec="seconds")}
    st["steps"][name] = rec
    save_state(st)
    if name == "promote055":
        cur = champion_run()
        if cur.startswith("run_055"):
            log(f"чемпіон уже {cur} — promote пропущено")
            rec["status"] = "ok"
            rec["note"] = "already champion"
        else:
            rec["rc"] = run_cmd(["promote", "run_055"])
            rec["status"] = "ok" if rec["rc"] == 0 else "failed"
    elif name in TRAIN or name == "v2t_ft":
        args = list(TRAIN.get(name, []))
        if name == "v2t_ft":
            pre = (st["steps"].get("v2t_pre") or {}).get("run")
            if not pre or (st["steps"]["v2t_pre"].get("status") != "ok"):
                log("v2t_ft пропущено: немає успішного претрейну v2t_pre")
                rec["status"] = "skipped"
                rec["end"] = datetime.now().isoformat(timespec="seconds")
                save_state(st)
                return
            args = [
                "experiment=mimic_finetune_convnextv2_tiny_from_chexpert",
                f"model.init_from=runs/{pre}/best.pth",
                W,
            ]
        wait_gpu_free()
        before = run_dirs()
        rc = run_cmd(["train", *args, "--no-promote"])
        rec["rc"] = rc
        rec["run"] = new_run(before)
        rec["status"] = "ok" if rc == 0 and rec["run"] else "failed"
        log(f"{name}: {rec['status']}, тека {rec['run']}")
    elif name == "eval":
        targets = list(EVAL_BASE)
        for s in ("v2t_pre", "v2t_ft", "mixed_ft054", "photoaug"):
            r = st["steps"].get(s) or {}
            if r.get("status") == "ok" and r.get("run"):
                targets.append(r["run"])
        rec["targets"] = {}
        for t in targets:
            for cmd in ("eval-domains", "robustness"):
                wait_gpu_free()
                rc = run_cmd([cmd, "--run", t, "--num-workers", "4"])
                rec["targets"][f"{t}:{cmd}"] = rc
                save_state(st)
        rec["status"] = "ok" if all(v == 0 for v in rec["targets"].values()) else "partial"
        run_cmd(["report", "leaderboard"])
    rec["end"] = datetime.now().isoformat(timespec="seconds")
    save_state(st)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="повторити й кроки зі статусом ok")
    a = ap.parse_args()
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        print(f"невідомі кроки {bad}; доступні {STEPS}", file=sys.stderr)
        return 2
    st = load_state()
    st["pid"] = os.getpid()
    save_state(st)
    log(f"=== старт черги (pid {os.getpid()}), кроки: {steps} ===")
    for s in steps:
        prev = st["steps"].get(s) or {}
        if prev.get("status") == "ok" and not a.force:
            log(f"{s}: уже ok — пропущено")
            continue
        log(f"--- крок {s} ---")
        try:
            do_step(s, st)
        except Exception:
            log(f"{s}: виняток у черзі\n{traceback.format_exc()}")
            st["steps"][s] = {**(st["steps"].get(s) or {}), "status": "failed", "error": "queue exception"}
            save_state(st)
    log("=== черга завершена ===")
    st["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save_state(st)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log("фатальна помилка черги\n" + traceback.format_exc())
        raise
