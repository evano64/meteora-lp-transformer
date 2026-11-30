"""Pre-entrainement general sur le dataset multi-tokens (x10 modele, x20+ donnees).

Le dataset est un repertoire `runs/general_dataset` avec manifest.json et des
fichiers par token. L'environnement genere des variantes synthetiques, applique
le masque chute et les frais champ moyen, comme pour le fine-tuning.

Usage :
    python scripts/train_general.py --dataset runs/general_dataset \
        --iterations 1000 --n-envs 128 --n-workers 14 \
        --d-model 384 --n-layers 4 --n-heads 6 --ff-dim 1536 \
        --out runs/lp_v6_general --dashboard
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


def parse_int_list(text: str) -> tuple[int, ...]:
    """Parse ``1,3,12`` ou une plage inclusive ``-6:6`` en tuple d'entiers."""

    values: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            raise argparse.ArgumentTypeError(f"liste d'entiers invalide: {text!r}")
        if ":" in chunk:
            try:
                start_text, end_text = chunk.split(":", 1)
                start, end = int(start_text), int(end_text)
            except ValueError as error:
                raise argparse.ArgumentTypeError(f"plage invalide: {chunk!r}") from error
            step = 1 if end >= start else -1
            values.extend(range(start, end + step, step))
        else:
            try:
                values.append(int(chunk))
            except ValueError as error:
                raise argparse.ArgumentTypeError(f"entier invalide: {chunk!r}") from error
    if not values:
        raise argparse.ArgumentTypeError(f"liste vide: {text!r}")
    return tuple(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, default=ROOT / "runs" / "general_dataset")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-envs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--ff-dim", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=str, default="runs/lp_v6_general")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--max-fee-rate", type=float, default=0.03, help="filtre les pools a frais extremes")
    parser.add_argument("--min-tvl", type=float, default=15_000.0)
    parser.add_argument("--min-volume", type=float, default=500.0)
    parser.add_argument("--reward-clip", type=float, default=50.0)
    parser.add_argument("--per-token-limit", type=int, default=24)
    parser.add_argument("--reward-mode", choices=("hedged", "pnl", "breakeven"), default="hedged")
    parser.add_argument("--breakeven-basis", choices=("net", "pnl"), default="net")
    parser.add_argument("--negative-penalty", type=float, default=0.0, help="cout par point de profondeur negative")
    parser.add_argument("--drawdown-penalty", type=float, default=0.0, help="cout par point de nouveau drawdown")
    parser.add_argument("--terminal-penalty", type=float, default=0.0, help="cout par point sous zero en fin d'episode")
    parser.add_argument("--breakeven-bonus", type=float, default=0.0, help="bonus unique au retour au-dessus de zero")
    parser.add_argument("--breakeven-gate", action="store_true", help="stop-loss : bloque les ouvertures sous le seuil")
    parser.add_argument("--gate-threshold-pct", type=float, default=-5.0)
    parser.add_argument("--gate-action", choices=("withdraw", "keep"), default="withdraw")
    parser.add_argument("--features-v2", action="store_true", help="ajoute les 46 features de features_v2.py")
    parser.add_argument("--widths-v2", action="store_true", help="8 largeurs : 1 bin, 0.5 %%, 1 %%, 2 %%, 5 %%, 10 %%, 20 %%, 35 %%")
    parser.add_argument("--execution-model", action="store_true", help="priority fee, slippage, echecs et claim dans l'environnement")
    parser.add_argument("--execution-failure-probability", type=float, default=0.0)
    parser.add_argument("--execution-slippage-bps", type=float, default=10.0)
    parser.add_argument("--predictive-head", action="store_true", help="tete auxiliaire volume/volatilite/fee yield/crash")
    parser.add_argument("--predictive-coef", type=float, default=0.1, help="poids de la loss predictive dans la loss totale")
    parser.add_argument("--predictive-horizons", type=parse_int_list, default=(1, 3, 12), help="horizons volume/volatilite en decisions, ex. 1,3,12 = 5/15/60 min")
    parser.add_argument("--predictive-fee-horizon", type=int, default=12)
    parser.add_argument("--predictive-fee-offsets", type=parse_int_list, default=tuple(range(-6, 7)), help="grille de bins, ex. -6:6")
    parser.add_argument("--predictive-crash-horizon", type=int, default=12)
    parser.add_argument("--predictive-crash-drawdown", type=float, default=0.05)
    parser.add_argument("--predictive-hidden", type=int, default=128)
    parser.add_argument("--predictive-train-latent", action="store_true", help="laisse la loss predictive entrainer le transformer (latent non detache)")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="reprendre depuis un checkpoint existant")
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-port", type=int, default=8001)
    args = parser.parse_args()

    if args.reward_mode == "breakeven" and not args.breakeven_gate and not any(
        (args.negative_penalty, args.drawdown_penalty, args.terminal_penalty, args.breakeven_bonus)
    ):
        print(
            "Attention: reward_mode=breakeven sans penalite ni gate est equivalent au mode "
            f"{'hedged' if args.breakeven_basis == 'net' else 'pnl'} (net cumule).",
            flush=True,
        )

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
        env_kind="hard",
        dataset_path=str(args.dataset),
        init_checkpoint=args.init_checkpoint,
        max_fee_rate=args.max_fee_rate,
        min_tvl_usd=args.min_tvl,
        min_volume_24h=args.min_volume,
        reward_clip=args.reward_clip,
        per_token_limit=args.per_token_limit,
        predictive_head=args.predictive_head,
        predictive_coef=args.predictive_coef,
        predictive_horizons=tuple(args.predictive_horizons),
        predictive_fee_offsets=tuple(args.predictive_fee_offsets),
        predictive_fee_horizon=args.predictive_fee_horizon,
        predictive_crash_horizon=args.predictive_crash_horizon,
        predictive_crash_drawdown=args.predictive_crash_drawdown,
        predictive_hidden=args.predictive_hidden,
        predictive_detach_latent=not args.predictive_train_latent,
    )
    env_cfg = EnvConfig(
        decisions=288,
        ctx=64,
        capital_sol_fixed=max(100.0 / 71.9 - 0.2, 0.1),
        gas_sol=0.2,
        retail_rate_fixed=0.01,
        turnover_fixed=0.0,
        priority_micro_fixed=100_000,
        reward_mode=args.reward_mode,
        breakeven_basis=args.breakeven_basis,
        negative_penalty=args.negative_penalty,
        drawdown_penalty=args.drawdown_penalty,
        terminal_penalty=args.terminal_penalty,
        breakeven_bonus=args.breakeven_bonus,
        breakeven_gate=args.breakeven_gate,
        gate_threshold_pct=args.gate_threshold_pct,
        gate_action=args.gate_action,
        features_v2=args.features_v2,
        widths_v2=args.widths_v2,
        execution_model=args.execution_model,
        execution_failure_probability=args.execution_failure_probability,
        execution_slippage_bps=args.execution_slippage_bps,
        predictive_head=args.predictive_head,
    )
    checkpoint = train(train_cfg, env_cfg)
    print(f"Checkpoint general : {checkpoint}")


if __name__ == "__main__":
    main()
