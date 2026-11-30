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

from meteora_lp.actions_v2 import ALLOCATION_FRACTIONS, SIDE_FRACTIONS, WIDTH_PCTS  # noqa: E402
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
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument("--stop-after-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=14)
    parser.add_argument("--decisions", type=int, default=24)
    parser.add_argument("--minutes-per-decision", type=int, default=60)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--reward-mode", default="capital_pct")
    parser.add_argument("--loss-penalty-coef", type=float, default=1.0)
    parser.add_argument(
        "--churn-penalty",
        type=float,
        default=0.0,
        help="penalite de reward par action executee (open/reposition/withdraw), en %% par bar",
    )
    parser.add_argument(
        "--max-bins",
        type=int,
        default=70,
        help="plafond de bins par position (70 on-chain, reduire pour accelerer)",
    )
    parser.add_argument(
        "--no-partial-withdraw",
        action="store_true",
        help="masque l'action withdraw_partial pendant l'entrainement et l'eval",
    )
    parser.add_argument(
        "--first-open-width",
        type=int,
        default=-1,
        help="force la largeur du premier open (-1 = desactive; 0..7)",
    )
    parser.add_argument(
        "--first-open-side",
        type=float,
        default=0.5,
        help="force le cote du premier open (0, 0.25, 0.5, 0.75, 1)",
    )
    parser.add_argument(
        "--first-open-shape",
        type=int,
        default=0,
        help="force la forme du premier open (0=spot, 1=curve, 2=bidask)",
    )
    parser.add_argument(
        "--first-open-allocation",
        type=float,
        default=1.0,
        help="force l'allocation du premier open (0.25, 0.5, 0.75, 1)",
    )
    parser.add_argument("--in-range-bonus", type=float, default=0.0,
                        help="bonus de reward par heure a 100%% in-range")
    parser.add_argument("--out-of-range-penalty", type=float, default=0.0,
                        help="penalite de reward par heure a 100%% hors range")
    parser.add_argument("--reposition-penalty", type=float, default=0.0,
                        help="penalite de reward par action executee")
    parser.add_argument("--flat-penalty", type=float, default=0.0,
                        help="penalite de reward par heure sans position")
    parser.add_argument("--wallet-drawdown-penalty", type=float, default=0.0,
                        help="penalite par nouveau point de drawdown wallet")
    parser.add_argument("--wallet-terminal-penalty", type=float, default=0.0,
                        help="penalite terminale par point de drawdown wallet")
    parser.add_argument("--auto-width", action="store_true",
                        help="largeur scalee a la volatilite (vol_fast) au lieu de la tete width")
    parser.add_argument("--auto-width-sigma", type=float, default=4.0,
                        help="largeur totale = sigma * vol_fast (fraction)")
    parser.add_argument("--auto-width-min", type=float, default=0.005)
    parser.add_argument("--auto-width-max", type=float, default=0.35)
    parser.add_argument("--eval-reposition-cost", type=float, default=0.0,
                        help="cout en %% du capital par reposition, deduit dans la validation/test")
    parser.add_argument(
        "--reward-clip-positive",
        type=float,
        default=5.0,
        help="plafond du reward par bar pour GAE (0 = desactive); reward env inchangee",
    )
    parser.add_argument(
        "--reward-clip-negative",
        type=float,
        default=0.0,
        help="plancher du reward par bar pour GAE (0 = desactive); garder 0 preserve la penalite de perte",
    )
    parser.add_argument(
        "--width-mask",
        type=int,
        default=7,
        help="index de largeur interdite (7=35%%, -1=aucune); contrainte d'action, reward inchangee",
    )
    parser.add_argument("--step-timeout", type=float, default=5.0)
    parser.add_argument("--reset-timeout", type=float, default=10.0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=20)
    parser.add_argument("--val-episodes", type=int, default=280)
    parser.add_argument("--eval-per-pool", type=int, default=1)
    parser.add_argument("--eval-max-seconds", type=float, default=1800.0)
    parser.add_argument("--skip-test-eval", action="store_true")
    parser.add_argument(
        "--fee-corrected",
        action="store_true",
        help="utilise le taux de fees observe par episode (fees reelles, protocol ~0)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--max-test-episodes", type=int, default=None)
    parser.add_argument(
        "--episodes-per-pool",
        type=int,
        default=1,
        help="nombre d'episodes train par pool (one-per-pool); 1 = un seul passage",
    )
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
            if args.no_partial_withdraw:
                kind = last_logits[0].clone()
                kind[:, 2] = -1e9
                last_logits[0] = kind
            acts = sample_actions_v2(last_logits)
            if t == 0 and args.first_open_width >= 0:
                acts = acts.clone()
                acts[:, 0] = 1  # open/reposition
                acts[:, 1] = 0  # slot
                acts[:, 2] = int(args.first_open_width)
                acts[:, 3] = SIDE_FRACTIONS.index(float(args.first_open_side))
                acts[:, 4] = int(args.first_open_shape)
                acts[:, 5] = ALLOCATION_FRACTIONS.index(float(args.first_open_allocation))
                acts[:, 6] = 0
            if args.auto_width:
                widx = torch.from_numpy(auto_width_indices(windows, args)).to(acts.device)
                acts = acts.clone()
                open_mask = acts[:, 0] == 1
                acts[open_mask, 2] = widx[open_mask]
            logp, _ = log_prob_and_entropy_v2(last_logits, acts)
            actions[:, t] = acts.cpu().numpy()
            logps[:, t] = logp.cpu().numpy()
            values[:, t] = value[:, -1].cpu().numpy()
            windows, step_rewards, infos = vec.step(acts.cpu().numpy())
            if args.churn_penalty > 0:
                for i, info in enumerate(infos):
                    if info.get("executed_v2"):
                        step_rewards[i] -= args.churn_penalty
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
        rewards = rollout["rewards"][i].astype(np.float64)
        if args.reward_clip_positive and args.reward_clip_positive > 0:
            rewards = np.minimum(rewards, args.reward_clip_positive)
        if args.reward_clip_negative and args.reward_clip_negative > 0:
            rewards = np.maximum(rewards, -args.reward_clip_negative)
        rewards = rewards * args.reward_scale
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
    uptime = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    position = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    wallet_dd = np.zeros((vec.n_envs, args.decisions), dtype=np.float32)
    repositions = np.zeros(vec.n_envs, dtype=np.float32)
    valid = np.ones(vec.n_envs, dtype=bool)
    model.eval()
    with torch.no_grad():
        for t in range(args.decisions):
            x = torch.from_numpy(windows).to(device)
            logits, _ = model(x)
            if args.no_partial_withdraw:
                kind = logits[0][:, -1].clone()
                kind[:, 2] = -1e9
                heads = torch.stack(
                    [kind.argmax(dim=-1)] + [head[:, -1].argmax(dim=-1) for head in logits[1:]],
                    dim=1,
                )
            else:
                heads = torch.stack([head[:, -1].argmax(dim=-1) for head in logits], dim=1)
            if t == 0 and args.first_open_width >= 0:
                heads = heads.clone()
                heads[:, 0] = 1
                heads[:, 1] = 0
                heads[:, 2] = int(args.first_open_width)
                heads[:, 3] = SIDE_FRACTIONS.index(float(args.first_open_side))
                heads[:, 4] = int(args.first_open_shape)
                heads[:, 5] = ALLOCATION_FRACTIONS.index(float(args.first_open_allocation))
                heads[:, 6] = 0
            if args.auto_width:
                widx = torch.from_numpy(auto_width_indices(windows, args)).to(heads.device)
                heads = heads.clone()
                open_mask = heads[:, 0] == 1
                heads[open_mask, 2] = widx[open_mask]
            windows, step_rewards, infos = vec.step(heads.cpu().numpy())
            rewards[:, t] = step_rewards
            for i, info in enumerate(infos):
                capital[i, t] = float(info.get("reward_capital_pct", 0.0))
                losses[i, t] = float(info.get("loss_pct", 0.0))
                uptime[i, t] = float(info.get("uptime_frac") or 0.0)
                position[i, t] = float(info.get("position_frac") or 0.0)
                wallet_dd[i, t] = float(info.get("wallet_dd_pct") or 0.0)
                if info.get("timeout"):
                    valid[i] = False
                if t == args.decisions - 1 and valid[i]:
                    nets[i] = float(info.get("cum_net_pct") or 0.0)
                    dds[i] = float(info.get("max_drawdown_pct") or 0.0)
                    repositions[i] = float(info.get("repositions") or 0.0)
    model.train()
    return {
        "net": nets[:n],
        "dd": dds[:n],
        "capital": capital[:n],
        "loss": losses[:n],
        "reward": rewards[:n],
        "uptime": uptime[:n],
        "position": position[:n],
        "wallet_dd": wallet_dd[:n],
        "repositions": repositions[:n],
        "valid": valid[:n],
    }


def summarize_eval(result: dict, reposition_cost: float = 0.0) -> dict:
    valid = result["valid"]
    nets = result["net"][valid]
    reps_raw = result.get("repositions")
    reps = np.zeros_like(nets) if reps_raw is None else reps_raw[valid]
    if reposition_cost > 0:
        nets = nets - float(reposition_cost) * reps
    dds = result["dd"][valid]
    capital = result["capital"][valid]
    losses = result["loss"][valid]
    rewards = result["reward"][valid]
    uptime_raw = result.get("uptime")
    uptime = np.zeros((len(valid), 1), dtype=np.float32) if uptime_raw is None else uptime_raw[valid]
    position_raw = result.get("position")
    position = np.zeros((len(valid), 1), dtype=np.float32) if position_raw is None else position_raw[valid]
    wallet_dd_raw = result.get("wallet_dd")
    wallet_dd = np.zeros((len(valid), 1), dtype=np.float32) if wallet_dd_raw is None else wallet_dd_raw[valid]
    if len(nets) == 0:
        return {
            "episodes": 0, "skipped": int((~valid).sum()), "net": summarize([]),
            "drawdown": summarize([]), "mean_capital_pct_per_bar": 0.0,
            "mean_loss_pct_per_bar": 0.0, "mean_reward_per_bar": 0.0,
            "pct_positive_bars": 0.0, "total_bars": 0, "mean_uptime_all": 0.0,
            "mean_position_frac": 0.0, "mean_wallet_dd": 0.0, "mean_repositions": 0.0,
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
        "mean_uptime_all": float(uptime.mean()) if uptime.size else 0.0,
        "mean_position_frac": float(position.mean()) if position.size else 0.0,
        "mean_wallet_dd": float(wallet_dd.mean()) if wallet_dd.size else 0.0,
        "mean_repositions": float(reps.mean()) if reps.size else 0.0,
    }


def load_valid_mask(masks_file: pathlib.Path) -> np.ndarray:
    masks = np.load(masks_file, mmap_mode="r")
    return np.asarray(masks.any(axis=(1, 2)))


def select_one_per_pool(
    episodes: list[dict],
    valid: np.ndarray,
    pools: set[str],
    rng: random.Random | None = None,
    per_pool: int = 1,
) -> list[int]:
    by_pool: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        if episode["pool"] in pools and bool(valid[index]):
            by_pool[episode["pool"]].append(index)
    selected: list[int] = []
    for pool in sorted(by_pool):
        candidates = by_pool[pool]
        if rng is not None:
            if per_pool >= len(candidates):
                selected.extend(int(i) for i in candidates)
            else:
                selected.extend(int(i) for i in rng.sample(candidates, per_pool))
        else:
            selected.append(
                min(
                    candidates,
                    key=lambda i: (episodes[i]["epoch"], episodes[i]["half"]),
                )
            )
    return selected


WIDTH_OPTIONS = tuple((i, pct) for i, pct in enumerate(WIDTH_PCTS) if pct is not None and i <= 6)
_WIDTH_PCTS = np.asarray([pct for _, pct in WIDTH_OPTIONS], dtype=np.float64)


def auto_width_indices(windows: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Choisit la largeur discrete la plus proche de sigma * vol_fast."""
    vol = windows[:, -1, 1].astype(np.float64)
    target = np.clip(args.auto_width_sigma * vol, args.auto_width_min, args.auto_width_max)
    nearest = np.argmin(np.abs(target[:, None] - _WIDTH_PCTS[None, :]), axis=1)
    return np.asarray([WIDTH_OPTIONS[int(i)][0] for i in nearest], dtype=np.int64)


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
    if args.width_mask is not None and args.width_mask < 0:
        args.width_mask = None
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
            episodes, valid, train_pools, rng=random.Random(args.seed),
            per_pool=max(1, int(args.episodes_per_pool)),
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
    model.width_mask = args.width_mask
    params = sum(parameter.numel() for parameter in model.parameters())
    bc_model, _ = load_model(args.bc_checkpoint, device)
    bc_model.width_mask = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(
        f"modele init BC params={params} features={n_features} device={device} "
        f"width_mask={model.width_mask} reward_clip_pos={args.reward_clip_positive} reward_clip_neg={args.reward_clip_negative}",
        flush=True,
    )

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
            "fee_corrected": bool(args.fee_corrected),
            "max_bins": int(args.max_bins),
            "in_range_bonus": float(args.in_range_bonus),
            "out_of_range_penalty": float(args.out_of_range_penalty),
            "reposition_penalty": float(args.reposition_penalty),
            "flat_penalty": float(args.flat_penalty),
            "wallet_drawdown_penalty": float(args.wallet_drawdown_penalty),
            "wallet_terminal_penalty": float(args.wallet_terminal_penalty),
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
            "churn_penalty": args.churn_penalty,
            "bc_reference": bc_summary,
        }
    )

    history: list[dict] = []
    best_val = float("-inf")
    best_uptime = float("-inf")
    best_balanced = float("-inf")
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
                    "width_mask": model.width_mask,
                    "reward_clip_positive": args.reward_clip_positive, "reward_clip_negative": args.reward_clip_negative,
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
            val_summary = summarize_eval(val_result, args.eval_reposition_cost)
            val_net = val_summary["net"]
            val_dd = val_summary["drawdown"]
            val_nets = val_result["net"][val_result["valid"]]
            val_mean_clip_100 = (
                float(np.clip(val_nets, -100.0, 100.0).mean()) if len(val_nets) else 0.0
            )
            val_uptime = float(val_summary.get("mean_uptime_all", 0.0))
            val_score = (
                val_mean_clip_100
                + 0.5 * val_net["median"]
                - 0.25 * abs(val_net["cvar_5"])
                - 0.5 * val_dd["mean"]
                + 0.2 * (val_net["pct_profitable"] - 50.0)
                + 0.5 * (val_uptime * 100.0 - 50.0)
                - 0.5 * float(val_summary.get("mean_wallet_dd", 0.0))
                - 3.0 * val_summary["skipped"]
            )
            record["val_reward"] = val_summary["mean_reward_per_bar"]
            record["val_net"] = val_net["mean"]
            record["val_mean_clip_100"] = val_mean_clip_100
            record["val_median"] = val_net["median"]
            record["val_cvar_5"] = val_net["cvar_5"]
            record["val_pct_profitable"] = val_net["pct_profitable"]
            record["val_dd"] = val_dd["mean"]
            record["val_episodes"] = val_summary["episodes"]
            record["val_skipped"] = val_summary["skipped"]
            record["val_uptime"] = val_uptime
            record["val_position"] = float(val_summary.get("mean_position_frac", 0.0))
            record["val_wallet_dd"] = float(val_summary.get("mean_wallet_dd", 0.0))
            val_balanced = (
                0.6 * val_net["median"]
                + 0.5 * (val_uptime * 100.0 - 50.0)
                - 0.2 * abs(val_net["cvar_5"])
                - 0.2 * val_dd["mean"]
                + 0.1 * (val_net["pct_profitable"] - 50.0)
            )
            record["val_balanced"] = val_balanced
            record["val_score"] = val_score
            if val_summary["episodes"] and val_summary["skipped"] == 0 and val_uptime > best_uptime:
                best_uptime = val_uptime
                torch.save(
                    {
                        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "n_features": n_features,
                        "head_sizes": [4, 2, 8, 5, 3, 4, 4],
                        "width_mask": model.width_mask,
                        "iteration": iteration,
                        "val_uptime": val_uptime,
                        "val_net": val_net,
                        "val_drawdown": val_dd,
                        "config": config_dict(args),
                    },
                    args.out / "model_best_uptime.pt",
                )
            if val_summary["episodes"] and val_summary["skipped"] == 0 and val_balanced > best_balanced:
                best_balanced = val_balanced
                torch.save(
                    {
                        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "n_features": n_features,
                        "head_sizes": [4, 2, 8, 5, 3, 4, 4],
                        "width_mask": model.width_mask,
                        "iteration": iteration,
                        "val_uptime": val_uptime,
                        "val_net": val_net,
                        "val_drawdown": val_dd,
                        "val_balanced": best_balanced,
                        "config": config_dict(args),
                    },
                    args.out / "model_best_balanced.pt",
                )
            if val_summary["episodes"] and val_score > best_val:
                best_val = val_score
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                torch.save(
                    {
                        "model": best_state,
                        "n_features": n_features,
                        "head_sizes": [4, 2, 8, 5, 3, 4, 4],
                        "width_mask": model.width_mask,
                        "iteration": iteration,
                        "epochs_done": epochs_done,
                        "val_reward": val_summary["mean_reward_per_bar"],
                        "val_score": best_val,
                        "val_mean_clip_100": val_mean_clip_100,
                        "val_net": val_net,
                        "val_drawdown": val_dd,
                        "reward_clip_positive": args.reward_clip_positive, "reward_clip_negative": args.reward_clip_negative,
                        "config": config_dict(args),
                    },
                    args.out / "model_best.pt",
                )
            print(
                f"  val eps={val_summary['episodes']} skip={val_summary['skipped']} "
                f"reward/bar={val_summary['mean_reward_per_bar']:+.4f} "
                f"net={val_net['mean']:+.3f}% clip100={val_mean_clip_100:+.3f}% "
                f"med={val_net['median']:+.4f}% cvar={val_net['cvar_5']:+.3f}% "
                f"dd={val_dd['mean']:.3f}% uptime={val_uptime*100:5.1f}% "
                f"pos={val_summary.get('mean_position_frac',0.0)*100:5.1f}% "
                f"wdd={val_summary.get('mean_wallet_dd',0.0):5.1f}% "
                f"score={val_score:+.3f} best={best_val:+.3f}",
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
            "width_mask": model.width_mask,
            "reward_clip_positive": args.reward_clip_positive, "reward_clip_negative": args.reward_clip_negative,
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

    if args.skip_test_eval:
        test_subset = []
        print("test eval skipped", flush=True)
    else:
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
    ppo_summary = summarize_eval(ppo_eval, args.eval_reposition_cost)
    bc_summary_eval = summarize_eval(bc_eval, args.eval_reposition_cost)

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
