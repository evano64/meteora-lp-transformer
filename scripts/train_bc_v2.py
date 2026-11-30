#!/usr/bin/env python3
"""Oracle heuristique + behavior cloning du modele 800k a 7 tetes.

Le dataset est construit depuis les bars 5 min reelles (global events). Chaque
episode fait 288 bars (24 h) et 24 decisions (1 h). Le teacher est une regle
causale (volatilite, tendance, drawdown, range) qui produit les 7 tetes v2.
Le student est un LPTransformer 128/4/4 (~840k parametres) entraine en BC.

Split : 10 % des pools pour le test, 10 % des pools train pour la validation.
Les pools de test ne sont jamais vus a l'entrainement. Le backtest compare
student / oracle heuristique / range fixe 5 % / keep.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import pickle
import signal
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.actions_v2 import (  # noqa: E402
    ALLOCATION_FRACTIONS,
    FACTORIZED_HEAD_SIZES,
    SHAPES,
    SIDE_FRACTIONS,
    WITHDRAW_FRACTIONS,
    action_from_heads,
    head_indices,
    keep,
    open_reposition,
    withdraw_partial,
    withdraw_total,
)
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv  # noqa: E402
from meteora_lp.market import MarketPath  # noqa: E402
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.real_bars import make_env as real_bars_make_env  # noqa: E402

BARS_FILE = pathlib.Path("/data/meteora/final/real_bars_v2/bars.jsonl")
OUT_DIR = ROOT / "runs" / "bc_v2_pilot"
CAPITAL_SOL = 10.0
TVL_SOL = 1000.0


def bars_to_path(bars: list[dict]) -> tuple[MarketPath, float, np.ndarray, np.ndarray, float]:
    p0 = float(bars[0]["open"])
    minutes = len(bars) * 5
    log_price = np.zeros(minutes + 1, dtype=np.float64)
    raw_volume = np.zeros(minutes, dtype=np.float64)
    hourly_volume = np.zeros(24, dtype=np.float64)
    hourly_swaps = np.zeros(24, dtype=np.float64)
    total_fees = 0.0
    for index, bar in enumerate(bars):
        open_, high, low, close = (float(bar[k]) for k in ("open", "high", "low", "close"))
        for offset, price in enumerate((open_, high, low, close, close)):
            log_price[index * 5 + offset + 1] = math.log(max(price, 1e-18) / p0)
        volume = float(bar["volume_sol"])
        raw_volume[index * 5:(index + 1) * 5] = volume / 5.0
        hour = index // 12
        if hour < 24:
            hourly_volume[hour] += volume
            hourly_swaps[hour] += float(bar["swaps"])
        total_fees += float(bar["fees_sol"])
    mean_volume = float(raw_volume.mean())
    activity = raw_volume / mean_volume if mean_volume > 0 else np.ones_like(raw_volume)
    # Les pics de volume reels peuvent produire des lambda de Poisson enormes :
    # on cape l'activite pour borner le nombre de swaps simules par pas.
    activity = np.clip(activity, 0.0, 5.0)
    path = MarketPath(
        log_price=log_price,
        activity=activity,
        sigma=np.zeros(minutes, dtype=np.float64),
        params={
            "daily_sd": 0.0,
            "vol_sd": 0.0,
            "jump_comp": 0.0,
            "mirrored": False,
            "mean_reverting": False,
            "generator": "global_events_real_bars",
        },
    )
    total_volume = float(np.sum(hourly_volume))
    fee_rate = total_fees / total_volume if total_volume > 0 else 0.003
    return path, p0, hourly_volume, hourly_swaps, fee_rate


def make_env(
    bars: list[dict],
    meta: dict,
    seed: int,
    *,
    reward_mode: str = "hedged",
    loss_penalty_coef: float = 0.0,
) -> LPEnv:
    """Env fidèle : TVL réelle, swaps/volumes réels, features_v2 (95 features)."""
    return real_bars_make_env(
        bars,
        meta,
        seed,
        reward_mode=reward_mode,
        loss_penalty_coef=loss_penalty_coef,
        features_v2=True,
    )


def oracle_action(env: LPEnv):
    info = env.last_info
    has = bool(info.get("has_position"))
    in_range = bool(info.get("in_range"))
    vol = float(info.get("vol_fast") or 0.0)
    trend = float(info.get("ext_dev") or 0.0)
    drawdown = float(info.get("drawdown_pct") or 0.0)
    if has and (drawdown > 15.0 or trend < -0.05):
        return withdraw_total()
    if has and drawdown > 5.0:
        return withdraw_partial(0, 0.5)
    if (not has) or (not in_range):
        width = 2 if vol < 0.003 else 4 if vol < 0.008 else 6
        side = 0.5 if abs(trend) < 0.01 else (0.0 if trend > 0 else 1.0)
        shape = "spot" if vol < 0.008 else "curve"
        allocation = 1.0 if vol < 0.008 else 0.5
        return open_reposition(0, width, side, shape, allocation)
    return keep()


def active_mask(kind: int) -> list[int]:
    if kind == 0:  # keep
        return [1, 0, 0, 0, 0, 0, 0]
    if kind == 1:  # open/reposition
        return [1, 1, 1, 1, 1, 1, 0]
    if kind == 2:  # withdraw partial
        return [1, 1, 0, 0, 0, 0, 1]
    return [1, 0, 0, 0, 0, 0, 0]  # withdraw total


class EpisodeTimeout(Exception):
    """Episode trop long : le worker est interrompu et le run continue."""


def _episode_alarm(signum, frame) -> None:  # noqa: ARG001
    raise EpisodeTimeout("episode timeout")


def build_episode(task: tuple) -> dict:
    signal.signal(signal.SIGALRM, _episode_alarm)
    signal.alarm(5)
    try:
        return _build_episode_inner(task)
    finally:
        signal.alarm(0)


def _build_episode_inner(task: tuple) -> dict:
    pool, epoch, half, bars, meta = task
    env = make_env(bars, meta, seed=abs(hash((pool, epoch, half))) % (2**31))
    states = np.zeros((24, env.window().shape[0], env.n_features), dtype=np.float32)
    labels = np.zeros((24, 7), dtype=np.int8)
    masks = np.zeros((24, 7), dtype=bool)
    actions = np.zeros((24, 7), dtype=np.int8)
    rewards = np.zeros(24, dtype=np.float32)
    done = False
    step = 0
    while not done and step < 24:
        state = env.window()
        action = oracle_action(env)
        heads = head_indices(action)
        states[step] = state
        labels[step] = heads
        masks[step] = active_mask(heads[0])
        actions[step] = heads
        _, reward, done, info = env.step_v2(action)
        rewards[step] = float(reward)
        step += 1
    info = env.last_info
    return {
        "pool": pool,
        "epoch": int(epoch),
        "half": int(half),
        "name": meta.get("name"),
        "states": states[:step],
        "labels": labels[:step],
        "masks": masks[:step],
        "actions": actions[:step],
        "rewards": rewards[:step],
        "oracle_net_pct": float(info.get("cum_net_pct") or 0.0),
        "oracle_dd_pct": float(info.get("max_drawdown_pct") or 0.0),
        "bars": bars,
        "meta": meta,
    }


def load_episodes(path: pathlib.Path, max_pools: int | None, max_epochs: int | None) -> list[tuple]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    pool_meta: dict[str, dict] = {}
    meta_path = path.parent / "meta.json"
    if meta_path.exists():
        try:
            meta_payload = json.loads(meta_path.read_text())
            if isinstance(meta_payload, dict):
                pool_meta = meta_payload.get("pools", {})
        except (OSError, ValueError):
            pool_meta = {}
    with path.open() as handle:
        for line in handle:
            item = json.loads(line)
            groups[(str(item["pool"]), int(item["epoch"]))].append(item)
    pools = sorted({pool for pool, _ in groups})
    if max_pools:
        pools = pools[:max_pools]
    epochs = sorted({epoch for _, epoch in groups})
    if max_epochs:
        epochs = epochs[:max_epochs]
    tasks: list[tuple] = []
    for (pool, epoch), bars in sorted(groups.items()):
        if pool not in pools or epoch not in epochs:
            continue
        bars.sort(key=lambda item: item["timestamp"])
        if len(bars) < 288:
            continue
        meta = {
            "name": bars[0].get("name"),
            "bin_step": int(bars[0]["bin_step"]),
            "decimals": int(bars[0].get("decimals", 6)),
            "tvl": float(pool_meta.get(pool, {}).get("tvl") or 0.0),
        }
        for half in range(min(2, len(bars) // 288)):
            tasks.append((pool, epoch, half, bars[half * 288:(half + 1) * 288], meta))
    return tasks


def load_episodes_index(
    index_file: pathlib.Path,
    bars_file: pathlib.Path,
    max_pools: int | None,
    max_epochs: int | None,
) -> list[tuple]:
    """Charge un sous-ensemble via l'index (evite de lire les 4,4 Go de bars)."""
    from meteora_lp.real_bars import RealBarsDataset

    dataset = RealBarsDataset(bars_file, index_file)
    # Prendre les pools actifs dans l'ordre de l'index (epoch-major), pas l'ordre alphabetique.
    pools: list[str] = []
    seen: set[str] = set()
    for episode in dataset.episodes:
        pool = str(episode["pool"])
        if pool not in seen:
            seen.add(pool)
            pools.append(pool)
        if max_pools and len(pools) >= max_pools:
            break
    if max_pools:
        pools = pools[:max_pools]
    pool_set = set(pools)
    epochs = sorted(
        {int(episode["epoch"]) for episode in dataset.episodes if str(episode["pool"]) in pool_set}
    )
    if max_epochs:
        epochs = epochs[:max_epochs]
    epoch_set = set(epochs)
    tasks: list[tuple] = []
    for index, episode in enumerate(dataset.episodes):
        if str(episode["pool"]) not in pool_set or int(episode["epoch"]) not in epoch_set:
            continue
        bars, meta = dataset.read_episode(index)
        tasks.append((str(episode["pool"]), int(episode["epoch"]), int(episode["half"]), bars, meta))
    dataset.close()
    return tasks


def split_pools(episodes: list[dict], test_fraction: float, val_fraction: float):
    pools = sorted({ep["pool"] for ep in episodes})
    n_test = max(1, int(round(len(pools) * test_fraction)))
    step = max(1, len(pools) // n_test)
    test_pools = set(pools[::step][:n_test])
    train_pools = [pool for pool in pools if pool not in test_pools]
    n_val = max(1, int(round(len(train_pools) * val_fraction)))
    vstep = max(1, len(train_pools) // n_val)
    val_pools = set(train_pools[::vstep][:n_val])
    return test_pools, val_pools, train_pools


def stack_arrays(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = np.concatenate([ep["states"] for ep in episodes], axis=0)
    labels = np.concatenate([ep["labels"] for ep in episodes], axis=0)
    masks = np.concatenate([ep["masks"] for ep in episodes], axis=0)
    return states.astype(np.float32), labels.astype(np.int64), masks.astype(bool)


def class_weights(labels: np.ndarray, masks: np.ndarray, n_classes: int, device: torch.device):
    selected = labels[masks]
    counts = np.bincount(selected, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = selected.size / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def masked_loss(logits, labels, masks, weights):
    total = logits[0].new_zeros(())
    denom = 0.0
    for head, weight in enumerate(weights):
        mask = masks[:, head]
        if not mask.any():
            continue
        ce = F.cross_entropy(logits[head], labels[:, head], weight=weight, reduction="none")
        total = total + (ce * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        denom += 1.0
    return total / max(denom, 1.0)


def evaluate(model, states, labels, masks, weights, device, batch=128):
    model.eval()
    total = 0.0
    batches = 0
    correct = np.zeros(7, dtype=np.int64)
    counts = np.zeros(7, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(states), batch):
            xb = torch.from_numpy(states[start:start + batch]).to(device)
            yb = torch.from_numpy(labels[start:start + batch]).to(device)
            mb = torch.from_numpy(masks[start:start + batch]).to(device)
            logits, _ = model(xb)
            logits = [item[:, -1, :] for item in logits]
            total += float(masked_loss(logits, yb, mb, weights).item())
            batches += 1
            for head in range(7):
                mask = mb[:, head]
                if mask.any():
                    pred = logits[head].argmax(dim=-1)
                    correct[head] += int((pred[mask] == yb[mask, head]).sum().item())
                    counts[head] += int(mask.sum().item())
    acc = {name: (correct[i] / counts[i] if counts[i] else float("nan")) for i, name in enumerate(("kind", "slot", "width", "side", "shape", "allocation", "fraction"))}
    return total / max(batches, 1), acc


def backtest_student(model, episodes: list[dict], device, batch=1):
    nets, dds = [], []
    model.eval()
    for ep in episodes:
        env = make_env(ep["bars"], ep["meta"], seed=abs(hash((ep["pool"], ep["epoch"], ep["half"], "student"))) % (2**31))
        done = False
        while not done:
            state = env.window()
            with torch.no_grad():
                xb = torch.from_numpy(state[None]).float().to(device)
                logits, _ = model(xb)
                heads = [int(item[0, -1, :].argmax().item()) for item in logits]
            action = action_from_heads(heads)
            _, _, done, info = env.step_v2(action)
        nets.append(float(info.get("cum_net_pct") or 0.0))
        dds.append(float(info.get("max_drawdown_pct") or 0.0))
    return nets, dds


def backtest_fixed(episodes: list[dict]):
    nets, dds = [], []
    for ep in episodes:
        env = make_env(ep["bars"], ep["meta"], seed=abs(hash((ep["pool"], ep["epoch"], ep["half"], "fixed"))) % (2**31))
        env.step_v2(open_reposition(0, 4, 0.5, "spot", 1.0))
        done = False
        while not done:
            _, _, done, info = env.step_v2(keep())
        nets.append(float(info.get("cum_net_pct") or 0.0))
        dds.append(float(info.get("max_drawdown_pct") or 0.0))
    return nets, dds


def summarize(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "median": 0.0, "pct_profitable": 0.0, "cvar_5": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    k = max(1, int(math.ceil(0.05 * len(arr))))
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "pct_profitable": float((arr > 0).mean() * 100.0),
        "cvar_5": float(np.sort(arr)[:k].mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, default=BARS_FILE)
    parser.add_argument("--index-file", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    parser.add_argument("--max-pools", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--backtest-per-pool", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"

    def write_progress(payload: dict) -> None:
        payload = {"updated_at": time.time(), **payload}
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        tmp.replace(progress_path)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.index_file is not None:
        tasks = load_episodes_index(args.index_file, args.bars_file, args.max_pools, args.max_epochs)
    else:
        tasks = load_episodes(args.bars_file, args.max_pools, args.max_epochs)
    if not tasks:
        raise SystemExit("aucun episode")
    print(f"episodes={len(tasks)} pools={len({t[0] for t in tasks})} epochs={len({t[1] for t in tasks})} device={device}", flush=True)

    oracle_path = args.out / "oracle_results.pkl"
    results: list[dict] = []
    if oracle_path.exists():
        try:
            results = pickle.loads(oracle_path.read_bytes())
            print(f"oracle resume={len(results)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"oracle resume failed: {exc}", flush=True)
            results = []
    done_keys = {(ep["pool"], ep["epoch"], ep["half"]) for ep in results}
    remaining = [task for task in tasks if (task[0], task[1], task[2]) not in done_keys]
    total = len(tasks)
    done = len(results)
    start_oracle = time.time()
    write_progress({"phase": "oracle", "done": done, "total": total,
                    "pools": len({t[0] for t in tasks}), "epochs": len({t[1] for t in tasks}),
                    "elapsed_s": 0.0})
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(build_episode, task) for task in remaining]
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                done += 1
                print(f"oracle task failed: {exc}", flush=True)
                write_progress({"phase": "oracle", "done": done, "total": total,
                                "pools": len({t[0] for t in tasks}),
                                "epochs": len({t[1] for t in tasks}),
                                "elapsed_s": round(max(time.time() - start_oracle, 1e-9), 1)})
                continue
            results.append(result)
            done += 1
            if done % 10 == 0 or done == total:
                elapsed = max(time.time() - start_oracle, 1e-9)
                write_progress({"phase": "oracle", "done": done, "total": total,
                                "pools": len({t[0] for t in tasks}),
                                "epochs": len({t[1] for t in tasks}),
                                "elapsed_s": round(elapsed, 1),
                                "episodes_per_s": round((done - len(done_keys)) / elapsed, 3)})
            if done % 50 == 0 or done == total:
                print(f"oracle {done}/{total}", flush=True)
            if done % 100 == 0 or done == total:
                tmp = oracle_path.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(results))
                tmp.replace(oracle_path)

    test_pools, val_pools, train_pools = split_pools(results, args.test_fraction, args.val_fraction)
    train_eps = [ep for ep in results if ep["pool"] in set(train_pools) - val_pools]
    val_eps = [ep for ep in results if ep["pool"] in val_pools]
    test_eps = [ep for ep in results if ep["pool"] in test_pools]
    print(f"pools train/val/test={len(set(train_pools)-val_pools)}/{len(val_pools)}/{len(test_pools)} episodes={len(train_eps)}/{len(val_eps)}/{len(test_eps)}", flush=True)
    write_progress({"phase": "split", "done": len(results), "total": len(tasks),
                    "pools": {"train": len(set(train_pools) - val_pools),
                              "val": len(val_pools), "test": len(test_pools)},
                    "episodes": {"train": len(train_eps), "val": len(val_eps), "test": len(test_eps)}})

    X_train, y_train, m_train = stack_arrays(train_eps)
    X_val, y_val, m_val = stack_arrays(val_eps)
    X_test, y_test, m_test = stack_arrays(test_eps)
    print(f"samples train/val/test={len(X_train)}/{len(X_val)}/{len(X_test)} features={X_train.shape[-1]}", flush=True)

    model = LPTransformer(
        n_features=X_train.shape[-1],
        max_len=289,
        d_model=128,
        n_heads=4,
        n_layers=4,
        ff_dim=512,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"model params={params}", flush=True)
    weights = [class_weights(y_train[:, head], m_train[:, head], size, device) for head, size in enumerate(FACTORIZED_HEAD_SIZES)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(X_train))
        total = 0.0
        batches = 0
        for start in range(0, len(perm), args.batch):
            idx = perm[start:start + args.batch]
            xb = torch.from_numpy(X_train[idx]).to(device)
            yb = torch.from_numpy(y_train[idx]).to(device)
            mb = torch.from_numpy(m_train[idx]).to(device)
            logits, _ = model(xb)
            logits = [item[:, -1, :] for item in logits]
            loss = masked_loss(logits, yb, mb, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
            batches += 1
        val_loss, val_acc = evaluate(model, X_val, y_val, m_val, weights, device)
        train_loss = total / max(batches, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f} acc_kind={val_acc['kind']:.3f} acc_width={val_acc['width']:.3f} acc_side={val_acc['side']:.3f}", flush=True)
        write_progress({"phase": "training", "epoch": epoch, "epochs": args.epochs,
                        "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "params": params, "device": str(device),
                        "done": len(results), "total": len(tasks)})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, X_test, y_test, m_test, weights, device)
    print(f"test loss={test_loss:.4f} acc={ {k: round(v,3) for k,v in test_acc.items()} }", flush=True)

    # Backtest sur un sous-ensemble des episodes test (10 par pool test).
    by_pool: dict[str, list[dict]] = defaultdict(list)
    for ep in test_eps:
        by_pool[ep["pool"]].append(ep)
    bt_eps = []
    for pool in sorted(by_pool):
        bt_eps.extend(sorted(by_pool[pool], key=lambda ep: (ep["epoch"], ep["half"]))[:args.backtest_per_pool])
    print(f"backtest episodes={len(bt_eps)}", flush=True)
    write_progress({"phase": "backtest", "done": 0, "total": len(bt_eps),
                    "test_loss": test_loss, "test_acc": test_acc,
                    "params": params, "device": str(device)})
    student_nets, student_dds = backtest_student(model, bt_eps, device)
    fixed_nets, fixed_dds = backtest_fixed(bt_eps)
    write_progress({"phase": "backtest", "done": len(bt_eps), "total": len(bt_eps),
                    "test_loss": test_loss, "test_acc": test_acc,
                    "params": params, "device": str(device)})
    oracle_nets = [ep["oracle_net_pct"] for ep in bt_eps]
    oracle_dds = [ep["oracle_dd_pct"] for ep in bt_eps]
    summary = {
        "model_params": params,
        "device": str(device),
        "pools": {"train": sorted(set(train_pools) - val_pools), "val": sorted(val_pools), "test": sorted(test_pools)},
        "episodes": {"train": len(train_eps), "val": len(val_eps), "test": len(test_eps), "backtest": len(bt_eps)},
        "samples": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
        "history": history,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "backtest": {
            "student": {"net": summarize(student_nets), "drawdown": summarize(student_dds)},
            "oracle_rule": {"net": summarize(oracle_nets), "drawdown": summarize(oracle_dds)},
            "fixed_5pct": {"net": summarize(fixed_nets), "drawdown": summarize(fixed_dds)},
            "keep": {"net": summarize([0.0] * len(bt_eps)), "drawdown": summarize([0.0] * len(bt_eps))},
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "n_features": X_train.shape[-1], "head_sizes": FACTORIZED_HEAD_SIZES}, args.out / "model.pt")
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    write_progress({"phase": "done", "results": summary, "params": params, "device": str(device)})
    print(json.dumps(summary["backtest"], indent=1), flush=True)
    print(f"saved {args.out / 'model.pt'} and {args.out / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
