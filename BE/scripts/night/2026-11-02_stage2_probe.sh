#!/usr/bin/env bash
# Етап 2: короткі заміри швидкості / VRAM декодерів на повних FINDINGS (max-steps), 02.11.2026.
# Результати — runs/_smoke/nlp_*/nlp_config.json (peak_vram_mb, samples_per_s, est_full_epoch_seconds).
set -u
export PYTHONUTF8=1
M=/d/diploma/.venv/Scripts/mediscan.exe
run() { echo "=== $(date +%H:%M:%S) $*"; "$M" "$@"; echo "=== exit $? $(date +%H:%M:%S)"; }
run train-nlp --decoder transformer --section findings --cache-features --epochs 1 --batch-size 64 --lr 3e-4 --limit 999999
run train-nlp --decoder llm --base-model HuggingFaceTB/SmolLM2-360M-Instruct --section findings --batch-size 8 --grad-accum 4 --max-steps 40 --val-limit 128 --epochs 1
run train-nlp --decoder llm --base-model Qwen/Qwen2.5-0.5B-Instruct --section findings --batch-size 8 --grad-accum 4 --max-steps 40 --val-limit 128 --epochs 1
run train-nlp --decoder vlm-ft --base-model HuggingFaceTB/SmolVLM-256M-Instruct --section findings --batch-size 8 --grad-accum 2 --max-steps 40 --val-limit 64 --epochs 1 --num-workers 4
run train-nlp --decoder vlm-ft --base-model HuggingFaceTB/SmolVLM-500M-Instruct --section findings --batch-size 8 --grad-accum 2 --max-steps 40 --val-limit 64 --epochs 1 --num-workers 4
