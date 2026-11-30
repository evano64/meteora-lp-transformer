"""Fine-tuning du transformer v4 sur les tokens reels ou il perd.

Le dataset (runs/hard_tokens.json) contient les tokens perdants. L'environnement
genere des variantes synthetiques de leurs trajectoires, applique le masque
"chute uniquement" et credite les frais champ moyen. Les tokens holdout (MET,
HYPE par defaut) et GTA6/mihao ne sont jamais utilises pour le fine-tuning.

Usage :
    python scripts/finetune_hard.py \
        --checkpoint runs/lp_v4/latest.pt \
        --dataset runs/hard_tokens.json \
        --iterations 120 --n-envs 32 --n-workers 8 \
        --out runs/lp_v5_hard --dashboard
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
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-envs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--reward-clip", type=float, default=0.0)
    parser.add_argument("--per-token-limit", type=int, default=32)
    parser.add_argument("--out", type=str, default="runs/lp_v5_hard")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--dashboard", action="store_true")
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
        reward_clip=args.reward_clip,
        per_token_limit=args.per_token_limit,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        out_dir=args.out,
        env_kind="hard",
        dataset_path=str(args.dataset),
        init_checkpoint=str(args.checkpoint),
    )
    env_cfg = EnvConfig(
        decisions=288,
        ctx=64,
        capital_sol_fixed=max(100.0 / 71.9 - 0.2, 0.1),
        gas_sol=0.2,
        retail_rate_fixed=0.01,
        turnover_fixed=0.0,
        priority_micro_fixed=100_000,
    )
    checkpoint = train(train_cfg, env_cfg)
    print(f"Checkpoint fine-tune : {checkpoint}")


if __name__ == "__main__":
    main()
