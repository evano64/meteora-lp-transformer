#!/usr/bin/env bash
# Full BC 95 features sur 54k episodes (memmap), test 10 %. PAS DE PPO.
set -euo pipefail
ROOT="/home/legrandmonarqque/meteora-lp-transformer"
BARS="/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl"
INDEX="/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl"
OUT="$ROOT/runs/fidelity"
LOG="/tmp/opencode/fidelity_pipeline.log"
rm -rf "$OUT"
mkdir -p "$OUT"
: > "$LOG"
echo "[full-bc] start $(date)" | tee -a "$LOG"
echo "[full-bc] BC full 10 epochs, PAS DE PPO" | tee -a "$LOG"
"$HOME/mg2/bin/python" "$ROOT/scripts/train_bc_full.py" \
  --bars-file "$BARS" \
  --index-file "$INDEX" \
  --out "$OUT" \
  --epochs 10 \
  --batch 64 \
  --lr 3e-4 \
  --workers 12 \
  --backtest-per-pool 1 \
  --teacher-bins 8 \
  --seed 0 \
  >> "$LOG" 2>&1
echo "[full-bc] done $(date)" | tee -a "$LOG"
