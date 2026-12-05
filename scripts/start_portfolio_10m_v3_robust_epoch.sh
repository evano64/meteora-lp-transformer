#!/bin/bash
set -euo pipefail
cd /home/legrandmonarqque/meteora-lp-transformer
NEW=runs/portfolio_10m_v3_robust_epoch
INIT=runs/portfolio_10m_v3_robust_bc/bc.pt
RESUME_ARGS=()
INIT_ARGS=()
if [ -f "$NEW/latest.pt" ]; then
  RESUME_ARGS=(--resume "$NEW/latest.pt")
elif [ -f "$INIT" ]; then
  INIT_ARGS=(--init "$INIT")
fi
exec /home/legrandmonarqque/mg2/bin/python scripts/train_portfolio_ppo.py \
  --data /home/legrandmonarqque/meteora-data/synthetic_v3_500gb \
  --out "$NEW" \
  "${RESUME_ARGS[@]}" \
  "${INIT_ARGS[@]}" \
  --iterations 2246 \
  --batch 512 \
  --batched-env \
  --epoch-sampler \
  --env-workers 0 \
  --bc-panels 0 \
  --d-model 1408 \
  --fee-scale 1.0 \
  --reward-mode hedged_robust \
  --reward-scale 1.0 \
  --reward-clip 3 \
  --ret-clip 20 \
  --ppo-epochs 3 \
  --minibatch 8192 \
  --lr 5e-5 \
  --ent-coef 0.003 \
  --gamma 0.995 \
  --val-panels 512 \
  --train-eval-panels 256 \
  --val-every 50 \
  --save-every 5 \
  --select-metric robust \
  --no-real
