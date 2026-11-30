#!/usr/bin/env python3
"""PPO 7 tetes sur le modele BC 95 features du run `fidelity`.

- initialise depuis `runs/fidelity/model.pt` (846 623 params, 95 features) ;
- 128 environnements repartis sur 14 workers (`RealBarsVecEnv`) ;
- meme reward que le PPO v2 : gain % par bougie - 1.0 x perte % par bougie ;
- un seul passage sur les pools train : 1 episode valide par pool ;
- les pools val/test du run `fidelity` restent held-out ;
- validation periodique et comparaison PPO / BC sur le test 312 pools.

Exemple :

    python scripts/train_ppo_fidelity.py \
        --bars-file /home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl \
        --index-file /home/legrandmonarqque/meteora-data/real_bars_full/index.pkl \
        --bc-checkpoint runs/fidelity/model.pt \
        --bc-results runs/fidelity/results.json \
        --out runs/ppo_fidelity_1pass \
        --one-per-pool --stop-after-epoch \
        --n-envs 128 --n-workers 14 --max-seconds 7200
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.ppo import advantages  # noqa: E402
from meteora_lp.real_bars import split_indices  # noqa: E402
from meteora_lp.real_bars_vec import RealBarsVecEnv  # noqa: E402
from train_bc_v2 import summarize  # noqa: E402
from train_rl_v2 import (  # noqa: E402
    config_dict,
    load_model,
    log_prob_and_entropy_v2,
    ppo_update_v2,
    sample_actions_v2,
)

BC_CHECKPOINT = ROOT / "runs" / "fidelity" / "model.pt"
BC_RESULTS = ROOT / "runs" / "fidelity" / "results.json"
OUT_DIR = ROOT / "runs" / "ppo_fidelity_1pass"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, required=True)
    parser.add_argument("--index-file", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--bc-checkpoint", type=pathlib.Path, default=BC_CHECKPOINT)
    parser.add_argument("--bc-results", type=pathlib.Path, default=BC_RESULTS)
    parser.add_argument(
        "--one-per-pool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="un episode valide par pool train (un seul passage sur les pools)",
    )
    parser.add_argument(
        "--masks-file",
        type=pathlib.Path,
        default=None,
        help="masks.npy du run BC (defaut: a cote de --bc-results)",
    )
    parser.add_argument("--max-seconds", type=float, default=7200.0)
    parser.add_argument("--stop-after-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=14)
    parser.add_argument("--decisions", type=int, default=24)
    parser.add_argument("--minutes-per-decision", type=int, default=60)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--reward-mode", default="capital_pct")
    parser.add_argument("--loss-penalty-coef", type=float, default=1.0)
    parser.add_argument("--step-timeout", type=float, default=2.0)
    parser.add_argument("--reset-timeout", type=float, default=5.0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=20)
    parser.add_argument("--val-episodes", type=int, default=128)
    parser.add_argument("--eval-per-pool", type=int, default=5)
    parser.add_argument("--eval-max-seconds", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--max-test-episodes", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def collect_rollout_vec(
    model,
    vec: RealBarsVecEnv,
    indices: list[int],
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    n_real = len(indices)
    if n_real <= 0:
        raise ValueError("rollout vide")
    n = vec.n_envs
    padded = list(indices)
    if len(padded) < n:
        padded.extend([indices[-1]] * (n - len(padded)))
    horizon = args.decisions
    windows = vec.reset(padded)
    feats = np.empty((n, horizon, vec.window, vec.n_features), dtype=np.float32)
    actions = np.empty((n, horizon, 7), dtype=np.int64)
    logps = np.empty((n, horizon), dtype=np.float32)
    values = np.empty((n, horizon), dtype=np.float32)
    rewards = np.empty((n, horizon), dtype=np.float32)
    capital = np.empty((n, horizon), dtype=np.float32)
    losses = np.empty((n, horizon), dtype=np.float32)
    final_net = np.zeros(n, dtype=np.float32)
    final_dd = np.zeros(n, dtype=np.float32)
    valid = np.ones(n, dtype=bool)
    if n_real < n:
        valid[n_real:] = False

    model.eval()
    with torch.no_grad():
        for t in range(horizon):
            feats[:, t] = windows
            x = torch.from_numpy(windows).to(device)
            logits, value = model(x)
            last_logits = [head[:, -1] for head in logits]
            acts = sample_actions_v2(last_logits)
            logp, _ = log_prob_and_entropy_v2(last_logits, acts)
            actions[:, t] = acts.cpu().numpy()
            logps[:, t] = logp.cpu().numpy()
            values[:, t] = value[:, -1].cpu().numpy()
            windows, step_rewards, infos = vec.step(acts.cpu().numpy())
            rewards[:, t] = step_rewards
            for i, info in enumerate(infos):
                capital[i, t] = float(info.get("reward_capital_pct", 0.0))
                losses[i, t] = float(info.get("loss_pct", 0.0))
                if info.get("timeout"):
                    valid[i] = False
                if t == horizon - 1 and valid[i]:
                    final_net[i] = float(info.get("cum_net_pct") or 0.0)
                    final_dd[i] = float(info.get("max_drawdown_pct") or 0.0)
        bootstrap = model(torch.from_numpy(windows).to(device))[1][:, -1].cpu().numpy()
    model.train()
    return {
        "feats": feats,
        "actions": actions,
        "logps": logps,
        "values": values,
        "rewards": rewards,
        "capital": capital,
        "losses": losses,
        "final_net": final_net,
        "final_dd": final_dd,
        "bootstrap": bootstrap,
        "valid": valid,
        "n_real": n_real,
    }


def flatten_vec_rollout(rollout: dict, args: argparse.Namespace):
    valid = rollout["valid"]
    if not valid.any():
        return None
    feats = rollout["feats"][valid].reshape(-1, rollout["feats"].shape[2], rollout["feats"].shape[3])
    actions = rollout["actions"][valid].reshape(-1, rollout["actions"].shape[2])
    logps = rollout["logps"][valid].reshape(-1)
    advs = []
    returns = []
    for i in np.nonzero(valid)[0]:
        values = np.concatenate([rollout["values"][i], [rollout["bootstrap"][i]]]).astype(np.float64)
        rewards = rollout["rewards"][i].astype(np.float64) * args.reward_scale
        adv, ret = advantages(rewards[None], values[None], args.gamma, args.gae_lambda)
        advs.append(adv[0])
        returns.append(ret[0])
    return (
        feats,
        actions,
        logps,
        np.concatenate(advs).astype(np.float32),
        np.concatenate(returns).astype(np.float32),
    )


def run_vec_eval(
    model,
    vec: RealBarsVecEnv,
    indices: list[int],
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    n = len(indices)
    if n == 0:
        return {"net": np.zeros(0), "dd": np.zeros(0), "capital": np.zeros((0, args.decisions)),
                "loss": np.zeros((0, args.decisions)), "reward": np.zeros((0, args.decisions)),
                "valid": np.zeros(0, dtype=bool)}
    repeats = math.ceil(vec.n_envs / n)
    padded = (list(indices) * repeats)[: vec.n_envs]
    windows = vec.reset(padded)
    capital = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    losses = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    rewards = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    nets = np.zeros(vec.n_envs, dtype=np.float32)
    dds = np.zeros(vec.n_envs, dtype=np.float32)
    valid = np.ones(vec.n_envs, dtype=bool)
    model.eval()
    with torch.no_grad():
        for t in range(args.decisions):
            x = torch.from_numpy(windows).to(device)
            logits, _ = model(x)
            heads = torch.stack([head[:, -1].argmax(dim=-1) for head in logits], dim=1)
            windows, step_rewards, infos = vec.step(heads.cpu().numpy())
            rewards[:, t] = step_rewards
            for i, info in enumerate(infos):
                capital[i, t] = float(info.get("reward_capital_pct", 0.0))
                losses[i, t] = float(info.get("loss_pct", 0.0))
                if info.get("timeout"):
                    valid[i] = False
                if t == args.decisions - 1 and valid[i]:
                    nets[i] = float(info.get("cum_net_pct") or 0.0)
                    dds[i] = float(info.get("max_drawdown_pct") or 0.0)
    model.train()
    return {
        "net": nets[:n],
        "dd": dds[:n],
        "capital": capital[:n],
        "loss": losses[:n],
        "reward": rewards[:n],
        "valid": valid[:n],
    }


def summarize_eval(result: dict) -> dict:
    valid = result["valid"]
    nets = result["net"][valid]
    dds = result["dd"][valid]
    capital = result["capital"][valid]
    losses = result["loss"][valid]
    rewards = result["reward"][valid]
    if len(nets) == 0:
        return {
            "episodes": 0, "skipped": int((~valid).sum()), "net": summarize([]),
            "drawdown": summarize([]), "mean_capital_pct_per_bar": 0.0,
            "mean_loss_pct_per_bar": 0.0, "mean_reward_per_bar": 0.0,
            "pct_positive_bars": 0.0, "total_bars": 0,
        }
    return {
        "episodes": int(len(nets)),
        "skipped": int((~valid).sum()),
        "net": summarize(nets.tolist()),
        "drawdown": summarize(dds.tolist()),
        "mean_capital_pct_per_bar": float(capital.mean()),
        "mean_loss_pct_per_bar": float(losses.mean()),
        "mean_reward_per_bar": float(rewards.mean()),
        "pct_positive_bars": float((capital > 0).mean()),
        "total_bars": int(capital.size),
    }


def load_valid_mask(masks_file: pathlib.Path) -> np.ndarray:
    masks = np.load(masks_file, mmap_mode="r")
    return np.asarray(masks.any(axis=(1, 2)))


def select_one_per_pool(
    episodes: list[dict],
    valid: np.ndarray,
    pools: set[str],
    rng: random.Random | None = None,
) -> list[int]:
    by_pool: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        if episode["pool"] in pools and bool(valid[index]):
            by_pool[episode["pool"]].append(index)
    selected: list[int] = []
    for pool in sorted(by_pool):
        candidates = by_pool[pool]
        if rng is not None:
            selected.append(int(rng.choice(candidates)))
        else:
            selected.append(
                min(
                    candidates,
                    key=lambda i: (episodes[i]["epoch"], episodes[i]["half"]),
                )
            )
    return selected


def select_test_subset(episodes: list[dict], test_indices: list[int], per_pool: int) -> list[int]:
    by_pool: dict[str, list[int]] = defaultdict(list)
    for index in test_indices:
        by_pool[episodes[index]["pool"]].append(index)
    selected: list[int] = []
    for pool in sorted(by_pool):
        selected.extend(by_pool[pool][:per_pool])
    return selected


def chunks(values: list[int], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.max_seconds = min(args.max_seconds, 120.0)
        args.n_envs = min(args.n_envs, 8)
        args.n_workers = min(args.n_workers, 2)
        args.max_train_episodes = args.max_train_episodes or 64
        args.val_episodes = min(args.val_episodes, 8)
        args.val_every = 2
        args.eval_per_pool = min(args.eval_per_pool, 1)
        args.eval_max_seconds = min(args.eval_max_seconds, 120.0)
        args.stop_after_epoch = False

    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    history_path = args.out / "history.jsonl"
    start = time.time()

    def write_progress(payload: dict) -> None:
        payload = {"updated_at": time.time(), **payload}
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        tmp.replace(progress_path)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = pickle.loads(args.index_file.read_bytes())
    episodes = payload["episodes"] if isinstance(payload, dict) else list(payload)
    if args.one_per_pool:
        reference = json.loads(args.bc_results.read_text())
        train_pools = set(reference["pools"]["train"])
        val_pools = set(reference["pools"]["val"])
        test_pools = set(reference["pools"]["test"])
        masks_file = args.masks_file or (args.bc_results.parent / "masks.npy")
        if not masks_file.exists():
            raise SystemExit(f"masks introuvable: {masks_file}")
        valid = load_valid_mask(masks_file)
        if len(valid) != len(episodes):
            raise SystemExit(
                f"masks {len(valid)} != episodes {len(episodes)}: {masks_file}"
            )
        train_indices = select_one_per_pool(
            episodes, valid, train_pools, rng=random.Random(args.seed)
        )
        val_indices = select_one_per_pool(episodes, valid, val_pools)
        test_indices = select_one_per_pool(episodes, valid, test_pools)
        train_pool_count = len(train_pools)
        val_pool_count = len(val_pools)
        test_pool_count = len(test_pools)
        print(
            f"one-per-pool: train pools={len(train_pools)} episodes={len(train_indices)} | "
            f"val pools={len(val_pools)} episodes={len(val_indices)} | "
            f"test pools={len(test_pools)} episodes={len(test_indices)}",
            flush=True,
        )
    else:
        split = split_indices(episodes, test_fraction=0.10, val_fraction=0.10)
        train_indices = split["train"]
        val_indices = split["val"]
        test_indices = split["test"]
        train_pool_count = len(split["train_pools"])
        val_pool_count = len(split["val_pools"])
        test_pool_count = len(split["test_pools"])
    if args.max_train_episodes:
        train_indices = train_indices[: args.max_train_episodes]
    if args.max_test_episodes:
        test_indices = test_indices[: args.max_test_episodes]
    print(
        f"episodes total={len(episodes)} train={len(train_indices)} val={len(val_indices)} test={len(test_indices)}",
        flush=True,
    )

    model, checkpoint = load_model(args.bc_checkpoint, device)
    n_features = int(checkpoint.get("n_features", 49))
    params = sum(parameter.numel() for parameter in model.parameters())
    bc_model, _ = load_model(args.bc_checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"modele init BC params={params} features={n_features} device={device}", flush=True)

    vec = RealBarsVecEnv(
        args.bars_file,
        args.index_file,
        n_envs=args.n_envs,
        n_workers=args.n_workers,
        env_kwargs={
            "reward_mode": args.reward_mode,
            "loss_penalty_coef": args.loss_penalty_coef,
            "decisions": args.decisions,
            "minutes_per_decision": args.minutes_per_decision,
            "features_v2": True,
        },
        step_timeout=args.step_timeout,
        reset_timeout=args.reset_timeout,
        n_features=n_features,
    )

    bc_summary = {}
    if args.bc_results.exists():
        try:
            ref = json.loads(args.bc_results.read_text())
            bc_summary = {
                "model_params": ref.get("model_params"),
                "test_loss": ref.get("test_loss"),
                "test_accuracy": ref.get("test_accuracy"),
                "backtest_15": ref.get("backtest"),
            }
        except ValueError:
            bc_summary = {}

    write_progress(
        {
            "phase": "ppo",
            "iteration": 0,
            "epoch": 1,
            "epochs_done": 0,
            "epoch_progress": 0.0,
            "episodes_seen": 0,
            "total_train_episodes": len(train_indices),
            "elapsed_s": 0.0,
            "max_seconds": args.max_seconds,
            "remaining_s": args.max_seconds,
            "eta_s": None,
            "n_envs": args.n_envs,
            "n_workers": args.n_workers,
            "steps": 0,
            "total_steps": 0,
            "params": params,
            "device": str(device),
            "lr": args.lr,
            "reward_mode": args.reward_mode,
            "loss_penalty_coef": args.loss_penalty_coef,
            "bc_reference": bc_summary,
        }
    )

    history: list[dict] = []
    best_val = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    total_steps = 0
    episodes_seen = 0
    iteration = 0
    last_iter_seconds = 0.0
    order = np.random.permutation(len(train_indices))
    cursor = 0

    while time.time() - start < args.max_seconds:
        if args.stop_after_epoch and episodes_seen >= len(train_indices):
            print("epoch complete : arret", flush=True)
            break
        if last_iter_seconds > 0 and time.time() - start + last_iter_seconds > args.max_seconds:
            print("budget temps atteint : arret avant une iteration trop longue", flush=True)
            break
        iteration_started = time.time()
        iteration += 1
        if cursor >= len(order):
            np.random.shuffle(order)
            cursor = 0
        batch_order = order[cursor:cursor + args.n_envs]
        cursor += len(batch_order)
        batch_indices = [train_indices[int(index)] for index in batch_order]
        n_batch = len(batch_indices)

        rollout = collect_rollout_vec(model, vec, batch_indices, device, args)
        valid_count = int(rollout["valid"].sum())
        if valid_count == 0:
            print(f"iter {iteration:04d}: aucun episode valide, skip", flush=True)
            continue
        flat = flatten_vec_rollout(rollout, args)
        if flat is None:
            continue
        feats, actions, logps, adv, returns = flat
        update = ppo_update_v2(
            model, optimizer, feats, actions, logps, adv, returns, args, device
        )
        total_steps += len(feats)
        episodes_seen += n_batch
        elapsed = time.time() - start
        remaining = max(0.0, args.max_seconds - elapsed)
        epochs_done = episodes_seen // max(1, len(train_indices))
        epoch_episodes = episodes_seen - epochs_done * len(train_indices)
        if epoch_episodes == 0 and episodes_seen > 0:
            epoch_episodes = len(train_indices)
            epochs_done = max(0, epochs_done - 1)
        epoch_progress = epoch_episodes / max(1, len(train_indices))
        eta_s = (len(train_indices) - epoch_episodes) * (elapsed / max(episodes_seen, 1))
        valid = rollout["valid"]
        rewards = rollout["rewards"][valid]
        capital = rollout["capital"][valid]
        losses = rollout["losses"][valid]
        nets = rollout["final_net"][valid]
        dds = rollout["final_dd"][valid]

        record = {
            "iteration": iteration,
            "epoch": epochs_done + 1,
            "epochs_done": epochs_done,
            "epoch_progress": epoch_progress,
            "epoch_episodes": epoch_episodes,
            "episodes_seen": episodes_seen,
            "total_train_episodes": len(train_indices),
            "eta_s": eta_s,
            "elapsed_s": round(elapsed, 1),
            "remaining_s": round(remaining, 1),
            "episodes": int(valid_count),
            "requested_episodes": int(n_batch),
            "timeout_episodes": int((~valid[:n_batch]).sum()),
            "steps": int(len(feats)),
            "total_steps": int(total_steps),
            "reward_mean": float(rewards.mean()),
            "capital_pct_mean": float(capital.mean()),
            "loss_pct_mean": float(losses.mean()),
            "pct_positive_bars": float((capital > 0).mean() * 100.0),
            "net_pct_mean": float(nets.mean()),
            "net_pct_median": float(np.median(nets)),
            "net_pct_profitable": float((nets > 0).mean() * 100.0),
            "drawdown_mean": float(dds.mean()),
            **{key: round(value, 6) for key, value in update.items()},
            "params": params,
            "device": str(device),
            "lr": args.lr,
            "n_envs": args.n_envs,
            "n_workers": args.n_workers,
            "reward_mode": args.reward_mode,
            "loss_penalty_coef": args.loss_penalty_coef,
        }
        history.append(record)
        with history_path.open("a") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        write_progress({"phase": "ppo", **record, "bc_reference": bc_summary, "history": history[-20:]})
        print(
            f"iter {iteration:04d} epoch {epochs_done + 1} {epoch_progress*100:5.1f}% "
            f"eps={valid_count:03d}/{n_batch} timeout={int((~valid[:n_batch]).sum()):02d} "
            f"reward/bar={record['reward_mean']:+.4f} gain/bar={record['capital_pct_mean']:+.4f}% "
            f"loss/bar={record['loss_pct_mean']:.4f}% net={record['net_pct_mean']:+.3f}% "
            f"dd={record['drawdown_mean']:.3f}% pi={record['policy_loss']:+.4f} "
            f"v={record['value_loss']:.4f} ent={record['entropy']:.3f} "
            f"t={elapsed/60:.1f}min eta_epoch={eta_s/60:.1f}min",
            flush=True,
        )

        if iteration % args.save_every == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "n_features": n_features,
                    "head_sizes": [4, 2, 8, 5, 3, 4, 4],
                    "iteration": iteration,
                    "epochs_done": epochs_done,
                    "episodes_seen": episodes_seen,
                    "elapsed_s": elapsed,
                    "config": config_dict(args),
                },
                args.out / "model.pt",
            )

        if args.val_every > 0 and iteration % args.val_every == 0 and val_indices:
            count = min(args.val_episodes, len(val_indices))
            val_batch = [val_indices[int(i)] for i in np.random.choice(len(val_indices), size=count, replace=False)]
            val_result = run_vec_eval(model, vec, val_batch, device, args)
            val_summary = summarize_eval(val_result)
            record["val_reward"] = val_summary["mean_reward_per_bar"]
            record["val_net"] = val_summary["net"]["mean"]
            record["val_episodes"] = val_summary["episodes"]
            record["val_skipped"] = val_summary["skipped"]
            if val_summary["episodes"] and val_summary["mean_reward_per_bar"] > best_val:
                best_val = val_summary["mean_reward_per_bar"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                torch.save(
                    {
                        "model": best_state,
                        "n_features": n_features,
                        "head_sizes": [4, 2, 8, 5, 3, 4, 4],
                        "iteration": iteration,
                        "epochs_done": epochs_done,
                        "val_reward": best_val,
                        "config": config_dict(args),
                    },
                    args.out / "model_best.pt",
                )
            print(
                f"  val eps={val_summary['episodes']} skip={val_summary['skipped']} "
                f"reward/bar={val_summary['mean_reward_per_bar']:+.4f} "
                f"net={val_summary['net']['mean']:+.3f}% best={best_val:+.4f}",
                flush=True,
            )
            write_progress({"phase": "ppo", **record, "bc_reference": bc_summary, "history": history[-20:]})

        last_iter_seconds = time.time() - iteration_started

    train_elapsed = time.time() - start
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "n_features": n_features,
            "head_sizes": [4, 2, 8, 5, 3, 4, 4],
            "iteration": iteration,
            "epochs_done": episodes_seen // max(1, len(train_indices)),
            "episodes_seen": episodes_seen,
            "elapsed_s": train_elapsed,
            "config": config_dict(args),
        },
        args.out / "model.pt",
    )
    if best_state is not None:
        model.load_state_dict(best_state)
        selection = "best_val"
    else:
        selection = "last"

    write_progress(
        {
            "phase": "eval",
            "done": 0,
            "total": len(test_indices),
            "model": selection,
            "elapsed_s": round(time.time() - start, 1),
            "max_seconds": args.max_seconds,
            "params": params,
            "device": str(device),
            "bc_reference": bc_summary,
            "history": history[-20:],
        }
    )

    test_subset = select_test_subset(episodes, test_indices, args.eval_per_pool)
    if args.max_test_episodes:
        test_subset = test_subset[: args.max_test_episodes]
    print(f"test subset={len(test_subset)} episodes ({args.eval_per_pool}/pool)", flush=True)

    eval_chunks: dict[str, list[tuple[list[int], dict]]] = {"ppo": [], "bc": []}
    evaluated_indices: list[int] = []
    eval_started = time.time()
    for chunk in chunks(test_subset, args.n_envs):
        if time.time() - eval_started > args.eval_max_seconds:
            print("budget eval atteint", flush=True)
            break
        for name, eval_model in (("ppo", model), ("bc", bc_model)):
            result = run_vec_eval(eval_model, vec, chunk, device, args)
            eval_chunks[name].append((list(chunk), result))
        evaluated_indices.extend(chunk)
        write_progress(
            {
                "phase": "eval",
                "done": len(evaluated_indices),
                "total": len(test_subset),
                "model": selection,
                "elapsed_s": round(time.time() - start, 1),
                "max_seconds": args.max_seconds,
                "params": params,
                "device": str(device),
                "bc_reference": bc_summary,
                "history": history[-20:],
            }
        )
        print(f"eval {len(evaluated_indices)}/{len(test_subset)}", flush=True)

    def combine_common(which: str) -> dict:
        nets = []
        dds = []
        capital = []
        losses = []
        rewards = []
        for (chunk_ppo, ppo_result), (chunk_bc, bc_result) in zip(
            eval_chunks["ppo"], eval_chunks["bc"]
        ):
            common = ppo_result["valid"] & bc_result["valid"]
            result = ppo_result if which == "ppo" else bc_result
            if common.any():
                nets.append(result["net"][common])
                dds.append(result["dd"][common])
                capital.append(result["capital"][common])
                losses.append(result["loss"][common])
                rewards.append(result["reward"][common])
        if not nets:
            return {
                "net": np.zeros(0), "dd": np.zeros(0),
                "capital": np.zeros((0, args.decisions)),
                "loss": np.zeros((0, args.decisions)),
                "reward": np.zeros((0, args.decisions)),
                "valid": np.zeros(0, dtype=bool),
            }
        return {
            "net": np.concatenate(nets),
            "dd": np.concatenate(dds),
            "capital": np.concatenate(capital),
            "loss": np.concatenate(losses),
            "reward": np.concatenate(rewards),
            "valid": np.ones(sum(len(item) for item in nets), dtype=bool),
        }

    ppo_eval = combine_common("ppo")
    bc_eval = combine_common("bc")
    ppo_summary = summarize_eval(ppo_eval)
    bc_summary_eval = summarize_eval(bc_eval)

    epochs_done_final = episodes_seen // max(1, len(train_indices))
    epoch_episodes_final = episodes_seen % max(1, len(train_indices))
    results = {
        "model_params": params,
        "device": str(device),
        "selection": selection,
        "config": config_dict(args),
        "train": {
            "pools": train_pool_count,
            "episodes": len(train_indices),
            "iterations": iteration,
            "steps": total_steps,
            "episodes_seen": episodes_seen,
            "epochs_done": epochs_done_final,
            "epoch_episodes": epoch_episodes_final,
            "total_train_episodes": len(train_indices),
            "elapsed_s": round(train_elapsed, 1),
            "eval_elapsed_s": round(time.time() - start - train_elapsed, 1),
            "timeout_episodes": int(sum(record.get("timeout_episodes", 0) for record in history)),
            "stopped_early": bool(epoch_episodes_final != 0),
            "last": history[-1] if history else None,
        },
        "test": {
            "pools": test_pool_count,
            "episodes": len(evaluated_indices),
            "common_episodes": min(ppo_summary["episodes"], bc_summary_eval["episodes"]),
            "ppo": ppo_summary,
            "bc": bc_summary_eval,
            "ppo_15": ppo_summary,
            "bc_15": bc_summary_eval,
        },
        "bc_reference": bc_summary,
        "history": history,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    write_progress(
        {
            "phase": "done",
            "results": results,
            "params": params,
            "device": str(device),
            "bc_reference": bc_summary,
            "history": history[-20:],
        }
    )
    print(json.dumps(results["test"], indent=1, default=str), flush=True)
    vec.close()
    print(f"resultats: {args.out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
