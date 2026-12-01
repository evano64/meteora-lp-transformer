#!/usr/bin/env python3
"""Affiche l'avancement des generations de dataset et des entrainements locaux."""
from __future__ import annotations

import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
DATA = pathlib.Path("/data/meteora")
BYTES_PER_EPISODE = 87_000


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
    except Exception:
        return ""


def scan_generation():
    print("== Generations dataset ==")
    for base in sorted(DATA.glob("synthetic_v2_*")):
        if not base.is_dir():
            continue
        plan = base / "plan.json"
        target_ep = 0
        if plan.exists():
            try:
                target_ep = int(json.loads(plan.read_text()).get("episodes_requested", 0))
            except Exception:
                target_ep = 0
        if not target_ep:
            # fallback: 2M for the current pilot, else 0
            if "pilot" in base.name:
                target_ep = 2_000_000
        size = sum(p.stat().st_size for p in base.glob("shard_*/bars.jsonl"))
        target = target_ep * BYTES_PER_EPISODE if target_ep else 0
        pct = 100.0 * size / target if target else 0.0
        shards = len(list(base.glob("shard_*")))
        running = "generate_synthetic_v2" in cmd_out(["pgrep", "-af", "generate_synthetic_v2"])
        print(f"  {base.name:24s} {human(size):>9s} / {human(target):>9s}  {pct:5.1f}%  shards={shards}  running={running}")


def scan_processes():
    print("== Processus ==")
    out = cmd_out(["ps", "-eo", "pid,etimes,pcpu,pmem,cmd", "--sort=-pcpu"])
    rows = []
    for line in out.splitlines()[1:]:
        if any(k in line for k in ("generate_synthetic_v2", "train_", "finetune", "evaluate_selected", "train_ppo")):
            parts = line.split(None, 4)
            if len(parts) == 5:
                pid, etimes, cpu, mem, cmd = parts
                rows.append((pid, int(etimes), cpu, mem, cmd[:120]))
    if not rows:
        print("  aucun processus de generation/training actif")
    for pid, etimes, cpu, mem, cmd in rows[:20]:
        h, rem = divmod(etimes, 3600); m, s = divmod(rem, 60)
        print(f"  pid={pid:>7s} {h:02d}:{m:02d}:{s:02d} cpu={cpu:>5s}% mem={mem:>4s}% {cmd}")


def scan_training():
    print("== Entrainements recents ==")
    now = time.time()
    items = []
    for p in ROOT.glob("runs/**/progress.json"):
        try:
            if now - p.stat().st_mtime > 12 * 3600:
                continue
            d = json.loads(p.read_text())
        except Exception:
            continue
        items.append((p.stat().st_mtime, p, d))
    if not items:
        print("  aucun progress.json recent")
    for _, p, d in sorted(items, reverse=True)[:10]:
        phase = d.get("phase")
        it = d.get("iteration")
        ep = d.get("epoch")
        eta = d.get("eta_s")
        elapsed = d.get("elapsed_s")
        print(f"  {p.parent.name:28s} phase={phase} iter={it} epoch={ep} elapsed={elapsed}s eta={eta}s")


def disk():
    print("== Disques ==")
    out = cmd_out(["df", "-h", "/data/meteora", "/home/legrandmonarqque"])
    for line in out.splitlines():
        print("  " + line)


def main():
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    scan_generation()
    scan_processes()
    scan_training()
    disk()


if __name__ == "__main__":
    main()
