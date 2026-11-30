#!/usr/bin/env bash
# Synchronise l'etat du worker Hetzner vers le HDD local.
#
# - snapshot SQLite coherent pris sur le VPS (sqlite3 backup)
# - signatures (petites, copie complete)
# - events uniquement pour les jours marques "complete" (fichiers immuables)
# - log du run et stats VPS
#
# Le script est idempotent et protege par flock : deux executions ne se
# chevauchent jamais.
set -euo pipefail

VPS="root@95.216.214.9"
KEY="/home/legrandmonarqque/.ssh/meteora_vps"
ROOT="/home/legrandmonarqque/meteora-lp-transformer"
DEST="/data/meteora/final/libra_continuous_vps"
DB="$ROOT/runs/data_2025/progress_vps.sqlite"
STATUS="$ROOT/runs/data_2025/sync_status.json"
VPS_STATS="$ROOT/runs/data_2025/vps_stats.json"
REMOTE_FINAL="/data/meteora/final/libra_continuous"
REMOTE_DB="/opt/meteora/runs/data_2025/progress.sqlite"
REMOTE_SNAP="/data/meteora/state/progress_snapshot.sqlite"
POOL="13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD"

SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$KEY" "$VPS")
RSYNC=(rsync -a --partial --timeout=180 -e "ssh -o BatchMode=yes -o ConnectTimeout=20 -i $KEY")

mkdir -p "$DEST/events" "$DEST/signatures" "$ROOT/runs/data_2025" /tmp/opencode
exec 9>/tmp/opencode/meteora-sync.lock
flock -n 9 || exit 0

started=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# 1. Snapshot coherent de la DB distante.
"${SSH[@]}" "python3 - <<'PY'
import pathlib
import sqlite3

src = sqlite3.connect('$REMOTE_DB', timeout=60)
dst = sqlite3.connect('$REMOTE_SNAP.tmp')
src.backup(dst)
dst.close()
src.close()
pathlib.Path('$REMOTE_SNAP.tmp').replace('$REMOTE_SNAP')
PY"

# 2. Copie du snapshot en local (fichier temporaire puis renommage atomique).
"${RSYNC[@]}" "$VPS:$REMOTE_SNAP" "$DB.tmp"
mv -f "$DB.tmp" "$DB"

# 3. Signatures (fichiers complets des l'ecriture, petite taille).
"${RSYNC[@]}" "$VPS:$REMOTE_FINAL/signatures/" "$DEST/signatures/"

# 4. Log et summary du run.
"${RSYNC[@]}" "$VPS:$REMOTE_FINAL/run.log" "$DEST/run.log" 2>/dev/null || true

# 5. Jours completes uniquement : evite de recopier un events.jsonl en cours.
mapfile -t complete_days < <(/usr/bin/python3 - "$DB" "$POOL" <<'PY'
import sqlite3
import sys

db, pool = sys.argv[1], sys.argv[2]
conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
for (day,) in conn.execute(
    "SELECT day FROM pool_days WHERE pool=? AND status='complete' ORDER BY day",
    (pool,),
):
    print(day)
conn.close()
PY
)

# Tailles et mtimes distants en un seul appel SSH. Un jour complet est
# immuable : (taille, mtime) identiques => fichier deja synchronise. Si le
# jour est rejoue sur le VPS, le mtime change et le fichier est recopie.
declare -A remote_size=()
declare -A remote_mtime=()
while IFS=' ' read -r day size mtime; do
    [ -n "${day:-}" ] || continue
    remote_size["$day"]="$size"
    remote_mtime["$day"]="${mtime%%.*}"
done < <("${SSH[@]}" "find '$REMOTE_FINAL/events' -mindepth 2 -maxdepth 2 -name events.jsonl -printf '%h %s %T@\n' 2>/dev/null | sed 's#.*/##' | awk '{print \$1, \$2, \$3}'" || true)

copied_days=0
for day in "${complete_days[@]}"; do
    size="${remote_size[$day]:-}"
    mtime="${remote_mtime[$day]:-}"
    [ -n "$size" ] || continue
    target="$DEST/events/$day/events.jsonl"
    if [ -f "$target" ] &&
       [ "$(stat -c %s "$target")" = "$size" ] &&
       [ "$(stat -c %Y "$target")" = "$mtime" ]; then
        continue
    fi
    mkdir -p "$DEST/events/$day"
    "${RSYNC[@]}" "$VPS:$REMOTE_FINAL/events/$day/events.jsonl" "$target.tmp"
    mv -f "$target.tmp" "$target"
    copied_days=$((copied_days + 1))
done

# 6. Statistiques VPS pour le dashboard (load, RAM, disque).
"${SSH[@]}" "python3 - <<'PY'
import json
import os
import pathlib
import time

mem = {}
for line in pathlib.Path('/proc/meminfo').read_text().splitlines():
    key, value = line.split(':', 1)
    mem[key] = int(value.strip().split()[0])
load1, load5, load15 = pathlib.Path('/proc/loadavg').read_text().split()[:3]


def cpu_times():
    stat = pathlib.Path('/proc/stat').read_text().splitlines()[0].split()
    values = [int(x) for x in stat[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values)


def rx_bytes():
    return int(pathlib.Path('/sys/class/net/eth0/statistics/rx_bytes').read_text())


idle1, total1 = cpu_times()
rx1 = rx_bytes()
time.sleep(5)
idle2, total2 = cpu_times()
rx2 = rx_bytes()
total_delta = max(1, total2 - total1)
cpu_pct = round((1 - (idle2 - idle1) / total_delta) * 100, 1)
rx_per_s = (rx2 - rx1) / 5
usage = os.statvfs('/')
mem_total = mem.get('MemTotal', 0)
mem_available = mem.get('MemAvailable', 0)
print(json.dumps({
    'collected_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'cpu_pct': cpu_pct,
    'load1': float(load1),
    'load5': float(load5),
    'load15': float(load15),
    'mem_total_kb': mem_total,
    'mem_available_kb': mem_available,
    'mem_used_kb': max(0, mem_total - mem_available),
    'swap_total_kb': mem.get('SwapTotal', 0),
    'swap_free_kb': mem.get('SwapFree', 0),
    'rx_bytes_per_s': int(rx_per_s),
    'rx_mb_per_s': round(rx_per_s / 1e6, 2),
    'rx_mbit_per_s': round(rx_per_s * 8 / 1e6, 1),
    'disk_total_bytes': usage.f_blocks * usage.f_frsize,
    'disk_used_bytes': (usage.f_blocks - usage.f_bfree) * usage.f_frsize,
    'disk_free_bytes': usage.f_bavail * usage.f_frsize,
}, indent=2))
PY" > "$VPS_STATS.tmp"
mv -f "$VPS_STATS.tmp" "$VPS_STATS"

# 7. Etat de la synchro pour le dashboard.
/usr/bin/python3 - "$STATUS" "$started" "$DB" "$DEST" "$copied_days" <<'PY'
import json
import pathlib
import sys

status_path, started, db, dest, copied = sys.argv[1:6]
db_path = pathlib.Path(db)
events = pathlib.Path(dest) / "events"
bytes_local = sum(p.stat().st_size for p in events.glob("*/events.jsonl"))
payload = {
    "started_at": started,
    "finished_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
    "db_bytes": db_path.stat().st_size if db_path.exists() else 0,
    "event_days_local": len(list(events.glob("*/events.jsonl"))),
    "event_bytes_local": bytes_local,
    "copied_days_last_run": int(copied),
}
pathlib.Path(status_path).write_text(json.dumps(payload, indent=2) + "\n")
PY
