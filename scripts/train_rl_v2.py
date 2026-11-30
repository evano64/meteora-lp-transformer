#!/usr/bin/env python3
"""PPO v2 (7 tetes) sur les bars reelles Meteora, run limite en temps.

Objectif : maximiser le rendement du capital par bougie, et penaliser la perte
par bougie avec le meme poids.

    r_t      = 100 * (equity_t / equity_{t-1} - 1)   # % du capital courant
    loss_t   = max(0, -r_t)
    reward_t = r_t - loss_penalty_coef * loss_t      # coef = 1.0

Le modele est initialise depuis le checkpoint BC 840 735 parametres
(`runs/bc_v2_full/model.pt`) et entraine en PPO classique sur les 24 pools
train. Les 3 pools test ne sont jamais vus a l'entrainement ; ils servent a
comparer le PPO au BC sur exactement les memes episodes.

Usage typique (1 h) :

    python scripts/train_rl_v2.py \
        --bars-file /data/meteora/final/real_bars_v2/bars.jsonl \
        --bc-checkpoint runs/bc_v2_full/model.pt \
        --bc-results runs/bc_v2_full/results.json \
        --out runs/rl_v2_1h \
        --max-seconds 3600 \
        --rollout-episodes 64

Le script ecrit `progress.json` (lu par le dashboard btop++) et `results.json`
(comparaison finale PPO / BC).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import signal
import sys
import time
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.actions_v2 import (  # noqa: E402
    FACTORIZED_HEAD_SIZES,
    action_from_heads,
)
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.ppo import advantages  # noqa: E402
from train_bc_v2 import load_episodes, make_env, summarize  # noqa: E402

BARS_FILE = pathlib.Path("/data/meteora/final/real_bars_v2/bars.jsonl")
BC_CHECKPOINT = ROOT / "runs" / "bc_v2_full" / "model.pt"
BC_RESULTS = ROOT / "runs" / "bc_v2_full" / "results.json"
OUT_DIR = ROOT / "runs" / "rl_v2_1h"

HEAD_NAMES = ("kind", "slot", "width", "side", "shape", "allocation", "fraction")


class EpisodeTimeout(Exception):
    """Episode trop long : on l'abandonne et le rollout continue."""


def _alarm_handler(signum, frame) -> None:  # noqa: ARG001
    raise EpisodeTimeout("episode timeout")


def stable_seed(*parts: object) -> int:
    """Seed stable entre processus (contrairement a hash())."""
    payload = ":".join(str(part) for part in parts).encode()
    return zlib.crc32(payload) % (2**31)


# ---------------------------------------------------------------------------
# Politique factorisee 7 tetes
# ---------------------------------------------------------------------------


def _slot_logits(logits: torch.Tensor) -> torch.Tensor:
    """Le slot 1 n'est pas encore materialise dans l'env v2 : seul slot 0 est legal."""
    masked = logits.clone()
    masked[:, 1:] = -1e9
    return masked


def sample_actions_v2(logits: list[torch.Tensor]) -> torch.Tensor:
    """Echantillonne les 7 tetes avec les dependances structurelles.

    Les tetes inactives sont mises a 0 pour que `action_from_heads` reste valide.
    """
    kind = Categorical(logits=logits[0]).sample()
    slot = Categorical(logits=_slot_logits(logits[1])).sample()
    width = Categorical(logits=logits[2]).sample()
    side = Categorical(logits=logits[3]).sample()
    shape = Categorical(logits=logits[4]).sample()
    allocation = Categorical(logits=logits[5]).sample()
    fraction = Categorical(logits=logits[6]).sample()

    actions = torch.stack(
        [kind, slot, width, side, shape, allocation, fraction], dim=1
    )
    is_open = kind == 1
    is_partial = kind == 2
    actions[:, 1] = torch.where(is_open | is_partial, actions[:, 1], torch.zeros_like(actions[:, 1]))
    for column in (2, 3, 4, 5):
        actions[:, column] = torch.where(
            is_open, actions[:, column], torch.zeros_like(actions[:, column])
        )
    actions[:, 6] = torch.where(
        is_partial, actions[:, 6], torch.zeros_like(actions[:, 6])
    )
    return actions


def log_prob_and_entropy_v2(
    logits: list[torch.Tensor], actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probabilite et entropie de la politique factorisee conditionnelle.

    Seules les tetes actives pour le `kind` tire sont comptees, exactement comme
    lors de l'echantillonnage. C'est ce qui rend PPO correct sur les 7 tetes.
    """
    kind = actions[:, 0]
    kind_dist = Categorical(logits=logits[0])
    logp = kind_dist.log_prob(kind)
    entropy = kind_dist.entropy()

    is_open = (kind == 1).float()
    is_partial = (kind == 2).float()
    has_slot = is_open + is_partial

    slot_dist = Categorical(logits=_slot_logits(logits[1]))
    logp = logp + has_slot * slot_dist.log_prob(actions[:, 1])
    entropy = entropy + has_slot * slot_dist.entropy()

    for column in (2, 3, 4, 5):
        dist = Categorical(logits=logits[column])
        logp = logp + is_open * dist.log_prob(actions[:, column])
        entropy = entropy + is_open * dist.entropy()

    fraction_dist = Categorical(logits=logits[6])
    logp = logp + is_partial * fraction_dist.log_prob(actions[:, 6])
    entropy = entropy + is_partial * fraction_dist.entropy()
    return logp, entropy


# ---------------------------------------------------------------------------
# Donnees / modeles
# ---------------------------------------------------------------------------


def load_tasks(bars_file: pathlib.Path, bc_results: pathlib.Path):
    tasks = load_episodes(bars_file, None, None)
    reference = json.loads(bc_results.read_text())
    pools = reference["pools"]
    train_pools = set(pools["train"])
    val_pools = set(pools["val"])
    test_pools = set(pools["test"])
    train = [task for task in tasks if task[0] in train_pools]
    val = [task for task in tasks if task[0] in val_pools]
    test = [task for task in tasks if task[0] in test_pools]
    return train, val, test, reference


def build_model(
    n_features: int, device: torch.device, width_mask: int | None = None
) -> LPTransformer:
    return LPTransformer(
        n_features=n_features,
        max_len=289,
        d_model=128,
        n_heads=4,
        n_layers=4,
        ff_dim=512,
        width_mask=width_mask,
    ).to(device)


def config_dict(args: argparse.Namespace) -> dict:
    """Config serialisable (les Path deviennent des str)."""
    return {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }


def load_model(checkpoint_path: pathlib.Path, device: torch.device) -> tuple[LPTransformer, dict]:
    # Checkpoints locaux produits par ce script / le BC : on autorise le pickle
    # complet (config, optimizer, etc.), pas seulement les tenseurs.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    n_features = int(checkpoint.get("n_features", 49))
    width_mask = checkpoint.get("width_mask")
    model = build_model(n_features, device, width_mask=width_mask)
    model.load_state_dict(state)
    return model, checkpoint


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


@dataclass
class RolloutEpisode:
    pool: str
    epoch: int
    half: int
    feats: np.ndarray
    actions: np.ndarray
    logps: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    capital_pct: np.ndarray
    loss_pct: np.ndarray
    bootstrap: float
    net_pct: float
    drawdown_pct: float
    steps: int

    @property
    def mean_capital_pct(self) -> float:
        return float(self.capital_pct.mean()) if self.steps else 0.0

    @property
    def mean_loss_pct(self) -> float:
        return float(self.loss_pct.mean()) if self.steps else 0.0

    @property
    def mean_reward(self) -> float:
        return float(self.rewards.mean()) if self.steps else 0.0

    @property
    def pct_positive_bars(self) -> float:
        return float((self.capital_pct > 0).mean()) if self.steps else 0.0


def collect_episode(
    model: LPTransformer,
    task: tuple,
    device: torch.device,
    seed: int,
    reward_mode: str,
    loss_penalty_coef: float,
) -> RolloutEpisode:
    pool, epoch, half, bars, meta = task
    env = make_env(
        bars,
        meta,
        seed=seed,
        reward_mode=reward_mode,
        loss_penalty_coef=loss_penalty_coef,
    )
    feats: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    logps: list[float] = []
    values: list[float] = []
    rewards: list[float] = []
    capital_pct: list[float] = []
    loss_pct: list[float] = []
    state = env.window()
    done = False
    info: dict = {}
    model.eval()
    with torch.no_grad():
        while not done:
            x = torch.from_numpy(state[None]).float().to(device)
            logits, value = model(x)
            last_logits = [head[:, -1] for head in logits]
            acts = sample_actions_v2(last_logits)
            logp, _ = log_prob_and_entropy_v2(last_logits, acts)
            feats.append(state.copy())
            actions.append(acts[0].cpu().numpy().astype(np.int64))
            logps.append(float(logp[0]))
            values.append(float(value[0, -1]))
            state, reward, done, info = env.step_v2(acts[0].cpu().numpy())
            rewards.append(float(reward))
            capital_pct.append(float(info.get("reward_capital_pct", 0.0)))
            loss_pct.append(float(info.get("loss_pct", 0.0)))
        final_state = env.window()
        _, final_value = model(torch.from_numpy(final_state[None]).float().to(device))
        bootstrap = float(final_value[0, -1])

    return RolloutEpisode(
        pool=pool,
        epoch=int(epoch),
        half=int(half),
        feats=np.stack(feats).astype(np.float32),
        actions=np.stack(actions).astype(np.int64),
        logps=np.asarray(logps, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        capital_pct=np.asarray(capital_pct, dtype=np.float32),
        loss_pct=np.asarray(loss_pct, dtype=np.float32),
        bootstrap=bootstrap,
        net_pct=float(info.get("cum_net_pct") or 0.0),
        drawdown_pct=float(info.get("max_drawdown_pct") or 0.0),
        steps=len(rewards),
    )


def collect_rollout(
    model: LPTransformer,
    tasks: list[tuple],
    device: torch.device,
    iteration: int,
    args: argparse.Namespace,
    bad_counts: dict[int, int],
    task_indices: list[int],
) -> tuple[list[RolloutEpisode], int]:
    episodes: list[RolloutEpisode] = []
    skipped = 0
    signal.signal(signal.SIGALRM, _alarm_handler)
    for index in task_indices:
        if bad_counts.get(index, 0) >= args.max_episode_failures:
            skipped += 1
            continue
        task = tasks[index]
        seed = stable_seed(task[0], task[1], task[2], "ppo", iteration)
        signal.alarm(max(1, int(args.episode_timeout)))
        try:
            episode = collect_episode(
                model,
                task,
                device,
                seed=seed,
                reward_mode=args.reward_mode,
                loss_penalty_coef=args.loss_penalty_coef,
            )
            episodes.append(episode)
        except EpisodeTimeout:
            bad_counts[index] = bad_counts.get(index, 0) + 1
            skipped += 1
        except Exception as exc:  # noqa: BLE001
            bad_counts[index] = bad_counts.get(index, 0) + 1
            skipped += 1
            print(f"rollout episode failed {task[0][:8]} {task[1]}/{task[2]}: {exc}", flush=True)
        finally:
            signal.alarm(0)
    return episodes, skipped


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------


def ppo_update_v2(
    model: LPTransformer,
    optimizer: torch.optim.Optimizer,
    feats: np.ndarray,
    actions: np.ndarray,
    old_logps: np.ndarray,
    adv: np.ndarray,
    returns: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    feats_t = torch.from_numpy(feats).to(device)
    actions_t = torch.from_numpy(actions).to(device)
    old_logp_t = torch.from_numpy(old_logps).to(device)
    adv_t = torch.from_numpy(adv).to(device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    returns_t = torch.from_numpy(returns).to(device)

    stats = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "clip_frac": 0.0,
        "approx_kl": 0.0,
    }
    batches = 0
    n = len(feats)
    for _ in range(args.ppo_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, args.minibatch):
            idx = perm[start:start + args.minibatch]
            logits, values = model(feats_t[idx])
            last_logits = [head[:, -1] for head in logits]
            logp, entropy = log_prob_and_entropy_v2(last_logits, actions_t[idx])
            ratio = torch.exp(torch.clamp(logp - old_logp_t[idx], -20.0, 20.0))
            unclipped = ratio * adv_t[idx]
            clipped = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_t[idx]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * (values[:, -1] - returns_t[idx]).pow(2).mean()
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                stats["policy_loss"] += float(policy_loss)
                stats["value_loss"] += float(value_loss)
                stats["entropy"] += float(entropy.mean())
                stats["clip_frac"] += float(((ratio - 1.0).abs() > args.clip).float().mean())
                stats["approx_kl"] += float((old_logp_t[idx] - logp).mean())
            batches += 1
    return {key: value / max(batches, 1) for key, value in stats.items()}


def flatten_rollout(
    episodes: list[RolloutEpisode], args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats = np.concatenate([episode.feats for episode in episodes], axis=0)
    actions = np.concatenate([episode.actions for episode in episodes], axis=0)
    logps = np.concatenate([episode.logps for episode in episodes], axis=0)
    advs = []
    returns = []
    for episode in episodes:
        values = np.concatenate([episode.values, [episode.bootstrap]]).astype(np.float64)
        rewards = episode.rewards.astype(np.float64) * args.reward_scale
        episode_adv, episode_returns = advantages(
            rewards[None], values[None], args.gamma, args.gae_lambda
        )
        advs.append(episode_adv[0])
        returns.append(episode_returns[0])
    return feats, actions, logps, np.concatenate(advs), np.concatenate(returns)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_one(
    model: LPTransformer,
    task: tuple,
    device: torch.device,
    seed: int,
    args: argparse.Namespace,
) -> dict:
    pool, epoch, half, bars, meta = task
    env = make_env(
        bars,
        meta,
        seed=seed,
        reward_mode=args.reward_mode,
        loss_penalty_coef=args.loss_penalty_coef,
    )
    capital_pct: list[float] = []
    loss_pct: list[float] = []
    rewards: list[float] = []
    done = False
    info: dict = {}
    model.eval()
    with torch.no_grad():
        while not done:
            state = env.window()
            x = torch.from_numpy(state[None]).float().to(device)
            logits, _ = model(x)
            heads = [int(head[0, -1, :].argmax().item()) for head in logits]
            _, reward, done, info = env.step_v2(action_from_heads(heads))
            rewards.append(float(reward))
            capital_pct.append(float(info.get("reward_capital_pct", 0.0)))
            loss_pct.append(float(info.get("loss_pct", 0.0)))
    return {
        "pool": pool,
        "epoch": int(epoch),
        "half": int(half),
        "steps": len(rewards),
        "net_pct": float(info.get("cum_net_pct") or 0.0),
        "drawdown_pct": float(info.get("max_drawdown_pct") or 0.0),
        "mean_capital_pct": float(np.mean(capital_pct)) if capital_pct else 0.0,
        "mean_loss_pct": float(np.mean(loss_pct)) if loss_pct else 0.0,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "pct_positive_bars": float(np.mean(np.asarray(capital_pct) > 0)) if capital_pct else 0.0,
    }


def evaluate_pair(
    models: dict[str, LPTransformer],
    tasks: list[tuple],
    device: torch.device,
    args: argparse.Namespace,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, list[dict]]:
    """Evalue PPO et BC sur les memes episodes, avec un budget global."""
    results: dict[str, list[dict]] = {name: [] for name in models}
    deadline = time.time() + args.eval_max_seconds
    signal.signal(signal.SIGALRM, _alarm_handler)
    for index, task in enumerate(tasks):
        if time.time() > deadline:
            for name in models:
                results[name].extend(
                    {"skipped": True, "reason": "eval budget"}
                    for _ in range(len(tasks) - index)
                )
            break
        for name, model in models.items():
            signal.alarm(max(1, int(args.eval_timeout)))
            try:
                results[name].append(
                    evaluate_one(
                        model,
                        task,
                        device,
                        seed=stable_seed(task[0], task[1], task[2], "eval"),
                        args=args,
                    )
                )
            except EpisodeTimeout:
                results[name].append({"skipped": True, "reason": "timeout"})
            except Exception as exc:  # noqa: BLE001
                results[name].append({"skipped": True, "reason": repr(exc)})
            finally:
                signal.alarm(0)
        if progress is not None:
            progress(index + 1, len(tasks), "ppo+bc")
    return results


def summarize_eval(episodes: list[dict]) -> dict:
    ok = [episode for episode in episodes if not episode.get("skipped")]
    nets = [episode["net_pct"] for episode in ok]
    dds = [episode["drawdown_pct"] for episode in ok]
    caps = [episode["mean_capital_pct"] for episode in ok]
    losses = [episode["mean_loss_pct"] for episode in ok]
    rewards = [episode["mean_reward"] for episode in ok]
    positives = [episode["pct_positive_bars"] for episode in ok]
    return {
        "episodes": len(ok),
        "skipped": len(episodes) - len(ok),
        "net": summarize(nets),
        "drawdown": summarize(dds),
        "mean_capital_pct_per_bar": float(np.mean(caps)) if caps else 0.0,
        "mean_loss_pct_per_bar": float(np.mean(losses)) if losses else 0.0,
        "mean_reward_per_bar": float(np.mean(rewards)) if rewards else 0.0,
        "pct_positive_bars": float(np.mean(positives)) if positives else 0.0,
        "total_bars": int(sum(episode["steps"] for episode in ok)),
    }


def select_stratified(tasks: list[tuple], per_pool: int, spread: bool = False) -> list[int]:
    """Selectionne `per_pool` episodes par pool, repartis sur les epochs si demande."""
    by_pool: dict[str, list[int]] = {}
    for index, task in enumerate(tasks):
        by_pool.setdefault(task[0], []).append(index)
    selected: list[int] = []
    for pool in sorted(by_pool):
        indices = sorted(by_pool[pool], key=lambda index: (tasks[index][1], tasks[index][2]))
        if spread and len(indices) > per_pool:
            step = max(1, len(indices) // per_pool)
            indices = indices[::step][:per_pool]
        selected.extend(indices[:per_pool])
    return selected


def select_subset(tasks: list[tuple], per_pool: int = 5) -> list[int]:
    """Memes 15 episodes que le backtest BC : 5 premiers par pool test."""
    return select_stratified(tasks, per_pool=per_pool, spread=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, default=BARS_FILE)
    parser.add_argument("--bc-checkpoint", type=pathlib.Path, default=BC_CHECKPOINT)
    parser.add_argument("--bc-results", type=pathlib.Path, default=BC_RESULTS)
    parser.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument("--rollout-episodes", type=int, default=64)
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
    parser.add_argument("--episode-timeout", type=float, default=5.0)
    parser.add_argument("--max-episode-failures", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--val-episodes", type=int, default=12)
    parser.add_argument("--eval-timeout", type=float, default=5.0)
    parser.add_argument("--eval-max-seconds", type=float, default=900.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--max-val-episodes", type=int, default=None)
    parser.add_argument("--max-test-episodes", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run court de validation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.max_seconds = min(args.max_seconds, 90.0)
        args.rollout_episodes = min(args.rollout_episodes, 8)
        args.val_every = 2
        args.val_episodes = min(args.val_episodes, 4)
        args.eval_max_seconds = min(args.eval_max_seconds, 120.0)
        args.max_test_episodes = args.max_test_episodes or 12
        args.max_train_episodes = args.max_train_episodes or 32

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

    train_tasks, val_tasks, test_tasks, bc_reference = load_tasks(
        args.bars_file, args.bc_results
    )
    if args.max_train_episodes:
        train_tasks = train_tasks[: args.max_train_episodes]
    if args.max_val_episodes:
        val_tasks = val_tasks[: args.max_val_episodes]
    if args.max_test_episodes:
        test_tasks = test_tasks[: args.max_test_episodes]
    if not train_tasks or not test_tasks:
        raise SystemExit("aucun episode train/test")

    print(
        f"tasks train/val/test={len(train_tasks)}/{len(val_tasks)}/{len(test_tasks)} "
        f"pools train/val/test={len({t[0] for t in train_tasks})}/"
        f"{len({t[0] for t in val_tasks})}/{len({t[0] for t in test_tasks})} device={device}",
        flush=True,
    )

    model, checkpoint = load_model(args.bc_checkpoint, device)
    n_features = int(checkpoint.get("n_features", 49))
    params = sum(parameter.numel() for parameter in model.parameters())
    print(f"modele init BC params={params} features={n_features}", flush=True)
    bc_model, _ = load_model(args.bc_checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    bc_summary = {
        "model_params": bc_reference.get("model_params"),
        "test_loss": bc_reference.get("test_loss"),
        "test_accuracy": bc_reference.get("test_accuracy"),
        "backtest_15": bc_reference.get("backtest"),
    }

    write_progress(
        {
            "phase": "ppo",
            "iteration": 0,
            "elapsed_s": 0.0,
            "max_seconds": args.max_seconds,
            "remaining_s": args.max_seconds,
            "rollout_episodes": 0,
            "steps": 0,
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
    bad_counts: dict[int, int] = {}
    total_steps = 0
    iteration = 0
    order = np.arange(len(train_tasks))
    np.random.shuffle(order)
    cursor = 0
    last_iter_seconds = 0.0

    while time.time() - start < args.max_seconds:
        if last_iter_seconds > 0 and time.time() - start + last_iter_seconds > args.max_seconds:
            print("budget temps atteint : stop avant une iteration trop longue", flush=True)
            break
        iteration_started = time.time()
        iteration += 1
        if cursor + args.rollout_episodes > len(order):
            np.random.shuffle(order)
            cursor = 0
        task_indices = [int(index) for index in order[cursor:cursor + args.rollout_episodes]]
        cursor += args.rollout_episodes

        episodes, skipped = collect_rollout(
            model,
            train_tasks,
            device,
            iteration,
            args,
            bad_counts,
            task_indices,
        )
        if not episodes:
            print(f"iter {iteration:03d}: aucun episode complet, skip", flush=True)
            continue

        feats, actions, logps, adv, returns = flatten_rollout(episodes, args)
        update = ppo_update_v2(
            model,
            optimizer,
            feats,
            actions,
            logps,
            adv,
            returns,
            args,
            device,
        )
        total_steps += len(feats)
        elapsed = time.time() - start
        remaining = max(0.0, args.max_seconds - elapsed)

        rewards = np.concatenate([episode.rewards for episode in episodes])
        capital = np.concatenate([episode.capital_pct for episode in episodes])
        losses = np.concatenate([episode.loss_pct for episode in episodes])
        nets = np.asarray([episode.net_pct for episode in episodes], dtype=np.float64)
        dds = np.asarray([episode.drawdown_pct for episode in episodes], dtype=np.float64)

        record = {
            "iteration": iteration,
            "elapsed_s": round(elapsed, 1),
            "remaining_s": round(remaining, 1),
            "episodes": len(episodes),
            "requested_episodes": args.rollout_episodes,
            "skipped": skipped,
            "bad_episodes": len(bad_counts),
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
            "reward_mode": args.reward_mode,
            "loss_penalty_coef": args.loss_penalty_coef,
        }
        history.append(record)
        with history_path.open("a") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        write_progress({"phase": "ppo", **record, "bc_reference": bc_summary, "history": history[-20:]})
        print(
            f"iter {iteration:03d} eps={len(episodes):02d}/{args.rollout_episodes} "
            f"skipped={skipped} steps={len(feats)} "
            f"reward/bar={record['reward_mean']:+.4f} "
            f"gain/bar={record['capital_pct_mean']:+.4f}% "
            f"loss/bar={record['loss_pct_mean']:.4f}% "
            f"net={record['net_pct_mean']:+.3f}% dd={record['drawdown_mean']:.3f}% "
            f"pi={record['policy_loss']:+.4f} v={record['value_loss']:.4f} "
            f"ent={record['entropy']:.3f} kl={record['approx_kl']:+.4f} "
            f"t={elapsed/60:.1f}min rem={remaining/60:.1f}min",
            flush=True,
        )

        if iteration % args.save_every == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "n_features": n_features,
                    "head_sizes": list(FACTORIZED_HEAD_SIZES),
                    "iteration": iteration,
                    "elapsed_s": elapsed,
                    "config": config_dict(args),
                },
                args.out / "model.pt",
            )

        if args.val_every > 0 and iteration % args.val_every == 0 and val_tasks:
            val_pools = sorted({task[0] for task in val_tasks})
            per_pool = max(1, args.val_episodes // max(1, len(val_pools)))
            val_subset = [
                val_tasks[index]
                for index in select_stratified(val_tasks, per_pool=per_pool, spread=True)
            ]
            val_results = []
            signal.signal(signal.SIGALRM, _alarm_handler)
            for task in val_subset:
                signal.alarm(max(1, int(args.eval_timeout)))
                try:
                    val_results.append(
                        evaluate_one(
                            model,
                            task,
                            device,
                            seed=stable_seed(task[0], task[1], task[2], "val"),
                            args=args,
                        )
                    )
                except EpisodeTimeout:
                    pass
                finally:
                    signal.alarm(0)
            if val_results:
                val_reward = float(np.mean([item["mean_reward"] for item in val_results]))
                val_net = float(np.mean([item["net_pct"] for item in val_results]))
                record["val_reward"] = val_reward
                record["val_net"] = val_net
                record["val_episodes"] = len(val_results)
                if val_reward > best_val:
                    best_val = val_reward
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    torch.save(
                        {
                            "model": best_state,
                            "n_features": n_features,
                            "head_sizes": list(FACTORIZED_HEAD_SIZES),
                            "iteration": iteration,
                            "val_reward": best_val,
                            "config": config_dict(args),
                        },
                        args.out / "model_best.pt",
                    )
                print(
                    f"  val eps={len(val_results)} reward/bar={val_reward:+.4f} "
                    f"net={val_net:+.3f}% best={best_val:+.4f}",
                    flush=True,
                )
                write_progress({"phase": "ppo", **record, "bc_reference": bc_summary, "history": history[-20:]})
        last_iter_seconds = time.time() - iteration_started

    # Modele final : dernier checkpoint, et best-val si disponible.
    final_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    torch.save(
        {
            "model": final_state,
            "n_features": n_features,
            "head_sizes": list(FACTORIZED_HEAD_SIZES),
            "iteration": iteration,
            "config": config_dict(args),
        },
        args.out / "model.pt",
    )
    if best_state is not None:
        model.load_state_dict(best_state)
        selection = "best_val"
    else:
        selection = "last"
    train_elapsed = time.time() - start

    write_progress(
        {
            "phase": "eval",
            "done": 0,
            "total": len(test_tasks),
            "model": selection,
            "elapsed_s": round(time.time() - start, 1),
            "max_seconds": args.max_seconds,
            "params": params,
            "device": str(device),
            "bc_reference": bc_summary,
            "history": history[-20:],
        }
    )

    def eval_progress(done: int, total: int, model_name: str) -> None:
        write_progress(
            {
                "phase": "eval",
                "done": done,
                "total": total,
                "model": selection,
                "eval_model": model_name,
                "elapsed_s": round(time.time() - start, 1),
                "max_seconds": args.max_seconds,
                "params": params,
                "device": str(device),
                "bc_reference": bc_summary,
                "history": history[-20:],
            }
        )

    evaluated = evaluate_pair(
        {"ppo": model, "bc": bc_model},
        test_tasks,
        device,
        args,
        progress=eval_progress,
    )
    common = [
        index
        for index in range(len(test_tasks))
        if not evaluated["ppo"][index].get("skipped")
        and not evaluated["bc"][index].get("skipped")
    ]
    common_set = set(common)
    subset = select_subset(test_tasks, per_pool=5)
    subset_common = [index for index in subset if index in common_set]

    ppo_all = summarize_eval([evaluated["ppo"][index] for index in common])
    bc_all = summarize_eval([evaluated["bc"][index] for index in common])
    ppo_15 = summarize_eval([evaluated["ppo"][index] for index in subset_common])
    bc_15 = summarize_eval([evaluated["bc"][index] for index in subset_common])

    results = {
        "model_params": params,
        "device": str(device),
        "selection": selection,
        "config": config_dict(args),
        "train": {
            "pools": len({task[0] for task in train_tasks}),
            "episodes": len(train_tasks),
            "iterations": iteration,
            "steps": total_steps,
            "elapsed_s": round(train_elapsed, 1),
            "eval_elapsed_s": round(time.time() - start - train_elapsed, 1),
            "bad_episodes": len(bad_counts),
            "last": history[-1] if history else None,
        },
        "test": {
            "pools": sorted({task[0] for task in test_tasks}),
            "episodes": len(test_tasks),
            "common_episodes": len(common),
            "ppo": ppo_all,
            "bc": bc_all,
            "ppo_15": ppo_15,
            "bc_15": bc_15,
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
    print(f"resultats: {args.out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
