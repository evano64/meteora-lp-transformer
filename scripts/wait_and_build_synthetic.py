"""Attend la fin du dataset reel puis lance le dataset synthetique 30 GB."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATUS = ROOT / "runs" / "selected_dataset" / "status.json"


def main() -> None:
    while True:
        if not STATUS.exists():
            time.sleep(30)
            continue
        try:
            status = json.loads(STATUS.read_text())
        except Exception:
            time.sleep(30)
            continue
        if not status.get("running"):
            print(f"dataset reel termine: {status.get('collected')} tokens", flush=True)
            break
        print(
            f"attente dataset reel: {status.get('collected')}/{status.get('target')}",
            flush=True,
        )
        time.sleep(30)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "build_synthetic_dataset.py"),
        "--source", str(ROOT / "runs" / "selected_dataset"),
        "--out", str(ROOT / "runs" / "synthetic_30gb"),
        "--target-gb", "30",
        "--days", "30",
        "--seed", "2026",
    ]
    print("lancement synthetique:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
