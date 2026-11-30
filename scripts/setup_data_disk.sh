#!/usr/bin/env bash
# Format and mount the dedicated Meteora HDD.
#
# DESTRUCTIVE: erases the whole disk. Use only on the empty Toshiba 4 TB.
#
# Usage:
#   sudo bash scripts/setup_data_disk.sh /dev/sdb
#   sudo FORCE=1 bash scripts/setup_data_disk.sh /dev/sdb   # if partitions already exist
#
# Safety checks:
#   - device must exist and be a block device
#   - size must be >= 3.5 TB (refuses the 1.8 TB Seagate)
#   - refuses mounted/partitioned disks unless FORCE=1
#   - explicit YES confirmation unless YES=1

set -euo pipefail

DEV="${1:-}"
FORCE="${FORCE:-0}"
if [[ -z "$DEV" ]]; then
  echo "usage: sudo bash scripts/setup_data_disk.sh /dev/sdX" >&2
  exit 2
fi

if [[ ! -b "$DEV" ]]; then
  echo "ERREUR: $DEV n'est pas un block device" >&2
  exit 2
fi

SIZE_BYTES="$(lsblk -bndo SIZE "$DEV" | head -1 | tr -d ' ')"
if [[ -z "$SIZE_BYTES" ]]; then
  echo "ERREUR: taille illisible pour $DEV" >&2
  exit 2
fi
if (( SIZE_BYTES < 3500000000000 )); then
  echo "ERREUR: $DEV fait $((SIZE_BYTES / 1000000000000)) To, attendu >= 3.5 To" >&2
  echo "Le disque de 1.8 To (sda, donnees) ne doit pas etre formate." >&2
  exit 2
fi

echo "Disque candidat:"
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL,SERIAL "$DEV"
echo

MOUNTS="$(lsblk -lnpo MOUNTPOINT "$DEV" | awk 'NF')"
PARTS="$(lsblk -lnpo NAME "$DEV" | tail -n +2 || true)"
HAS_FS=0
if blkid "$DEV" >/dev/null 2>&1; then HAS_FS=1; fi

if [[ "$FORCE" != "1" ]]; then
  if [[ -n "$MOUNTS" || -n "$PARTS" || "$HAS_FS" == "1" ]]; then
    echo "ERREUR: $DEV contient deja des partitions, un montage ou un systeme de fichiers." >&2
    echo "Monte/partition actuelle:" >&2
    lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINT "$DEV" >&2
    echo >&2
    echo "Si tu es certain que c'est le bon disque et que tu veux tout effacer:" >&2
    echo "  sudo FORCE=1 bash scripts/setup_data_disk.sh $DEV" >&2
    exit 2
  fi
else
  echo "MODE FORCE: les partitions, montages et signatures seront effaces."
  if [[ -n "$MOUNTS" ]]; then
    echo "Montages a demonter:"
    echo "$MOUNTS"
  fi
fi

echo "Cette operation va EFFACER $DEV ($((SIZE_BYTES / 1000000000000)) To)."
if [[ "${YES:-0}" != "1" ]]; then
  read -r -p "Tape YES pour confirmer: " answer
  if [[ "$answer" != "YES" ]]; then
    echo "Annule."
    exit 1
  fi
fi

if [[ "$FORCE" == "1" ]]; then
  while IFS= read -r mp; do
    [[ -z "$mp" ]] && continue
    echo "umount $mp"
    umount "$mp"
  done < <(lsblk -lnpo MOUNTPOINT "$DEV" | awk 'NF')
  echo "wipefs $DEV"
  wipefs -a "$DEV" || true
fi

PART="${DEV}1"
echo "== partition GPT + ext4 =="
parted -s "$DEV" mklabel gpt
parted -s "$DEV" mkpart primary ext4 0% 100%
partprobe "$DEV" || true
sleep 1
if [[ ! -b "$PART" ]]; then
  partprobe "$DEV" || true
  sleep 2
fi
if [[ ! -b "$PART" ]]; then
  echo "ERREUR: partition $PART introuvable apres partprobe" >&2
  exit 2
fi

mkfs.ext4 -m 0 -L meteora "$PART"

echo "== montage /data/meteora =="
mkdir -p /data/meteora
mount "$PART" /data/meteora

UUID="$(blkid -s UUID -o value "$PART")"
if [[ -z "$UUID" ]]; then
  echo "ERREUR: UUID introuvable" >&2
  exit 2
fi
if ! grep -q "UUID=$UUID" /etc/fstab; then
  echo "UUID=$UUID /data/meteora ext4 defaults,noatime 0 2" >> /etc/fstab
fi

if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "$SUDO_USER:$SUDO_USER" /data/meteora
fi
mkdir -p /data/meteora/{indexes,state,final,manifest,logs,checksums,tmp}
if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "$SUDO_USER:$SUDO_USER" /data/meteora
fi

echo "== OK =="
df -hT /data/meteora
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINT,LABEL "$DEV"
echo "Monte sur /data/meteora, label meteora, fstab mis a jour."
