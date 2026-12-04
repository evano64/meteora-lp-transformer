#!/bin/bash
set -euo pipefail
cd /home/legrandmonarqque/meteora-lp-transformer
NEW=runs/portfolio_825k_v3_500gb_epoch
INIT=runs/portfolio_800k_5m_500gb_epoch/best.pt
RESUME_ARGS=()
INIT_ARGS=()
if [ -f "$NEW/latest.pt" ]; then
  RESUME_ARGS=(--resume "$NEW/latest.pt")
elif [ -f "$INIT" ]; then
  # Warm start sur le meilleur modele v2, puis fine-tune avec fee_lag=0.
  INIT_ARGS=(--init "$INIT")
fi
exec /home/legrandmonarqque/mg2/bin/python scripts/train_portfolio_ppo.py \
  --data /home/legrandmonarqque/meteora-data/synthetic_v3_500gb \
  --out "$NEW" \
  "${RESUME_ARGS[@]}" \
  "${INIT_ARGS[@]}" \
  --iterations 2896 \
  --batch 512 \
  --batched-env \
  --epoch-sampler \
  --env-workers 0 \
  --bc-panels 512 \
  --d-model 400 \
  --fee-scale 1.0 \
  --reward-mode hedged \
  --reward-scale 0.1 \
  --reward-clip 50 \
  --ret-clip 50 \
  --ppo-epochs 4 \
  --minibatch 8192 \
  --lr 1e-4 \
  --ent-coef 0.003 \
  --gamma 0.995 \
  --val-panels 128 \
  --train-eval-panels 128 \
  --val-every 25 \
  --save-every 5 \
  --select-metric net_t5 \
  --no-real
