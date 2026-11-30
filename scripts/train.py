"""Entrainement PPO du transformer LP.

Exemple :
    python scripts/train.py --iterations 300 --n-envs 128 --out runs/lp_v1
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.env import EnvConfig  # noqa: E402
from meteora_lp.ppo import TrainConfig, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=14, help="processus de simulation (1 = en local)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-envs", type=int, default=16, help="episodes par mini-lot PPO")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01, help="bonus d entropie PPO")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--decisions", type=int, default=288, help="decisions par episode (5 min chacune)")
    parser.add_argument("--ctx", type=int, default=64, help="longueur de l'historique vu par le transformer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="runs/lp_v1")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--dashboard", action="store_true", help="lance le dashboard web en parallele")
    parser.add_argument("--dashboard-port", type=int, default=8000)
    args = parser.parse_args()

    if args.dashboard:
        dashboard = ROOT / "scripts" / "dashboard.py"
        log_path = pathlib.Path(args.out) / "dashboard.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a")
        subprocess.Popen(
            [sys.executable, str(dashboard), "--run", args.out, "--port", str(args.dashboard_port)],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(f"Dashboard: http://127.0.0.1:{args.dashboard_port} (log: {log_path})", flush=True)

    train_cfg = TrainConfig(
        iterations=args.iterations,
        n_envs=args.n_envs,
        n_workers=args.n_workers,
        epochs=args.epochs,
        minibatch_envs=args.minibatch_envs,
        lr=args.lr,
        ent_coef=args.ent_coef,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        out_dir=args.out,
    )
    env_cfg = EnvConfig(decisions=args.decisions, ctx=args.ctx)
    checkpoint = train(train_cfg, env_cfg)
    print(f"Checkpoint : {checkpoint}")


if __name__ == "__main__":
    main()
