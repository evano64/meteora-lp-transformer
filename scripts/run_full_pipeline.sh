#!/usr/bin/env bash
# Pipeline full : bars 5 min -> index -> PPO vectorise 8 h.
set -euo pipefail

ROOT="/home/legrandmonarqque/meteora-lp-transformer"
BARS_DIR="/home/legrandmonarqque/meteora-data/real_bars_full"
EVENTS="/home/legrandmonarqque/meteora-data/global_events"
OUT="$ROOT/runs/rl_v2_full"
LOG="/tmp/opencode/rl_v2_full_pipeline.log"
PROGRESS="$OUT/progress.json"
INDEX="$BARS_DIR/index.pkl"

mkdir -p "$BARS_DIR" "$OUT"
: > "$LOG"
echo "[pipeline] start $(date)" | tee -a "$LOG"

echo "[pipeline] build bars full" | tee -a "$LOG"
"$HOME/mg2/bin/python" "$ROOT/scripts/build_real_bars_v2.py" \
  --max-pools 3454 \
  --epochs synced \
  --events-root "$EVENTS" \
  --out "$BARS_DIR" \
  --workers 10 \
  --progress-file "$PROGRESS" \
  >> "$LOG" 2>&1

echo "[pipeline] build index" | tee -a "$LOG"
"$HOME/mg2/bin/python" "$ROOT/scripts/build_real_bars_index.py" \
  --bars-file "$BARS_DIR/bars.jsonl" \
  --index-file "$INDEX" \
  >> "$LOG" 2>&1

echo "[pipeline] train PPO full" | tee -a "$LOG"
rm -f "$OUT/history.jsonl"
"$HOME/mg2/bin/python" "$ROOT/scripts/train_rl_v2_full.py" \
  --bars-file "$BARS_DIR/bars.jsonl" \
  --index-file "$INDEX" \
  --out "$OUT" \
  --max-seconds 28800 \
  --no-stop-after-epoch \
  --n-envs 128 \
  --n-workers 14 \
  --ppo-epochs 4 \
  --minibatch 256 \
  --lr 1e-4 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --clip 0.2 \
  --vf-coef 0.5 \
  --ent-coef 0.01 \
  --max-grad-norm 0.5 \
  --reward-scale 0.1 \
  --reward-mode capital_pct \
  --loss-penalty-coef 1.0 \
  --step-timeout 2 \
  --reset-timeout 5 \
  --save-every 10 \
  --val-every 20 \
  --val-episodes 128 \
  --eval-per-pool 5 \
  --eval-max-seconds 1800 \
  --seed 0 \
  >> "$LOG" 2>&1

echo "[pipeline] done $(date)" | tee -a "$LOG"
