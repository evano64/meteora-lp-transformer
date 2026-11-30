#!/usr/bin/env bash
set -euo pipefail
exec /home/legrandmonarqque/.local/bin/faithful-cli rpc \
  --listen=127.0.0.1:8899 \
  --max-cache=2048 \
  /data/meteora/indexes/epochs/*.yml
