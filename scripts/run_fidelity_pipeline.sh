#!/usr/bin/env bash
# Pipeline fidèle : BC 95 features sur 500 pools actifs, puis PPO 8 h.
set -euo pipefail

ROOT="/home/legrandmonarqque/meteora-lp-transformer"
BARS="/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl"
INDEX="/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl"
OUT="$ROOT/runs/fidelity"
LOG="/tmp/opencode/fidelity_pipeline.log"

rm -rf "$OUT"
mkdir -p "$OUT"
: > "$LOG"
echo "[fidelity] start $(date)" | tee -a "$LOG"

echo "[fidelity] BC 95 features, 500 pools x 8 epochs" | tee -a "$LOG"
"$HOME/mg2/bin/python" "$ROOT/scripts/train_bc_v2.py" \
  --bars-file "$BARS" \
  --index-file "$INDEX" \
  --out "$OUT" \
  --max-pools 500 \
  --max-epochs 8 \
  --epochs 10 \
  --batch 64 \
  --lr 3e-4 \
  --workers 12 \
  --backtest-per-pool 5 \
  >> "$LOG" 2>&1

echo "[fidelity] PPO 8 h, 95 features, TVL reelle + vrais swaps" | tee -a "$LOG"
rm -f "$OUT/history.jsonl"
"$HOME/mg2/bin/python" "$ROOT/scripts/train_rl_v2_full.py" \
  --bars-file "$BARS" \
  --index-file "$INDEX" \
  --bc-checkpoint "$OUT/model.pt" \
  --bc-results "$OUT/results.json" \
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
  --step-timeout 0.5 \
  --reset-timeout 2 \
  --save-every 10 \
  --val-every 20 \
  --val-episodes 128 \
  --eval-per-pool 5 \
  --eval-max-seconds 1800 \
  --seed 0 \
  >> "$LOG" 2>&1

echo "[fidelity] done $(date)" | tee -a "$LOG"
