#!/usr/bin/env bash
# Drain completed global epochs from the 12 VPS to the local HDD.
#
# Robust against the local PC being off:
#   - the VPS keep their epoch dirs until a verified copy exists locally;
#   - rsync resumes partial transfers (--partial-dir);
#   - a remote epoch is deleted only after size + errors verification and fsync;
#   - a failure on one VPS/epoch never aborts the others.
set -uo pipefail

DEST="${DEST:-/data/meteora/final/global_events}"
STATUS="${STATUS:-/data/meteora/final/global_status}"
SSH_OPTS="-o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/meteora_vps"
IPS=(
  46.224.5.23
  116.202.98.247
  116.202.103.253
  46.224.69.97
  46.224.77.41
  5.75.229.215
  5.75.243.68
  91.99.87.77
  91.99.80.211
  167.233.238.252
  2.28.30.117
  142.132.226.121
)
mkdir -p "$DEST" "$STATUS"

synced=0
failed=0

for ip in "${IPS[@]}"; do
  echo "=== $ip ==="
  dirs=$(ssh $SSH_OPTS "root@$ip" \
    "find /data/meteora/global/events -mindepth 1 -maxdepth 1 -type d -name 'epoch-*' -exec test -f '{}/summary.json' \\; ! -exec test -f '{}/COMPRESSING' \\; -print 2>/dev/null" 2>/dev/null || true)
  for remote in $dirs; do
    epoch=${remote##*/}
    local_dir="$DEST/$epoch"
    mkdir -p "$local_dir"

    if [ -f "$local_dir/SYNCED" ]; then
      # already safely copied locally; make sure the remote copy is gone
      ssh $SSH_OPTS "root@$ip" "rm -rf '$remote'" 2>/dev/null || true
      continue
    fi

    echo "  pull $epoch"
    if ! rsync -az --partial --partial-dir=.rsync-partial --timeout=180 \
        -e "ssh $SSH_OPTS" "root@$ip:$remote/" "$local_dir/"; then
      echo "  rsync FAILED $epoch (kept on VPS, retry next run)"
      failed=$((failed + 1))
      continue
    fi

    events_name=""
    for candidate in events.jsonl.gz events.jsonl; do
      if [ -f "$local_dir/$candidate" ]; then events_name="$candidate"; break; fi
    done
    if [ -z "$events_name" ]; then
      echo "  NO EVENTS $epoch (kept on VPS)"
      failed=$((failed + 1))
      continue
    fi
    local_size=$(stat -c %s "$local_dir/$events_name" 2>/dev/null || echo 0)
    remote_size=$(ssh $SSH_OPTS "root@$ip" "stat -c %s '$remote/$events_name'" 2>/dev/null || echo -1)
    if [ "$local_size" = "0" ] || [ "$local_size" != "$remote_size" ]; then
      echo "  SIZE MISMATCH $epoch ($events_name) local=$local_size remote=$remote_size (kept on VPS)"
      failed=$((failed + 1))
      continue
    fi

    errors=$(python3 -c "import json,sys;print(int(json.load(open(sys.argv[1])).get('errors') or 0))" \
      "$local_dir/summary.json" 2>/dev/null || echo 999)
    if [ "$errors" != "0" ]; then
      echo "  ERRORS=$errors $epoch (kept on VPS for retry)"
      failed=$((failed + 1))
      continue
    fi

    # flush the local copy to disk before deleting the only remote copy
    sync
    touch "$local_dir/SYNCED"
    if [ -f "$local_dir/events.jsonl.gz" ]; then rm -f "$local_dir/events.jsonl"; fi
    ssh $SSH_OPTS "root@$ip" "rm -rf '$remote'" 2>/dev/null || true
    echo "  SYNCED $epoch ($local_size bytes)"
    synced=$((synced + 1))
  done

  rsync -az --timeout=120 -e "ssh $SSH_OPTS" \
    "root@$ip:/data/meteora/global/status-*.json" "$STATUS/" 2>/dev/null || true
done

total=$(find "$DEST" -mindepth 2 -maxdepth 2 -name SYNCED | wc -l)
echo "DRAIN DONE synced_this_run=$synced failed=$failed total_synced=$total"
