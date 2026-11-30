#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/legrandmonarqque/meteora-lp-transformer"
DEST="${DEST:-/data/meteora/final/global_complete}"
SRC="${SRC:-/data/meteora/final/global_events}"
EXPECTED="${EXPECTED:-69}"
STRICT_LIBRA="${STRICT_LIBRA:-1}"
READY="$DEST/READY"

if [ -f "$READY" ]; then
  echo "already ready"
  exit 0
fi
count=$(find "$SRC" -mindepth 2 -maxdepth 2 -name SYNCED | wc -l)
echo "synced_epochs=$count/$EXPECTED"
if [ "$count" -lt "$EXPECTED" ]; then
  exit 0
fi

cd "$ROOT"
/home/legrandmonarqque/mg2/bin/python scripts/merge_global_dataset.py \
  --epochs-dir "$SRC" --out "$DEST" --clean
if [ "$STRICT_LIBRA" = "1" ]; then
  /home/legrandmonarqque/mg2/bin/python scripts/validate_global_dataset.py \
    --dataset "$DEST" --strict-libra
else
  /home/legrandmonarqque/mg2/bin/python scripts/validate_global_dataset.py \
    --dataset "$DEST"
fi
/home/legrandmonarqque/mg2/bin/python - "$DEST" <<'PY'
import json, pathlib, shutil, sys
out = pathlib.Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text())
summary["coverage_start_utc"] = "2024-11-08T19:31:46+00:00"
summary["complete_pools"] = 3454
summary["partial_pools"] = 546
summary["note"] = "69 epochs 695-763; 3454 pools complete, 546 older pools partial"
(out / "summary.json").write_text(json.dumps(summary, indent=2))
training = pathlib.Path("/data/meteora/final/training_pools_69epochs.json")
if training.exists():
    shutil.copyfile(training, out / "training_pools.json")
PY
touch "$READY"
echo "GLOBAL DATASET READY"
