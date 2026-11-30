#!/usr/bin/env python3
"""Full BC 95 features sur tout le dataset, avec states en memmap.

Les 54 332 episodes x 24 x 64 x 95 features font ~31,7 Go : impossible de tout
garder en RAM avec l'oracle_results.pkl. On ecrit les states dans un memmap
`states.npy`, puis on entraine par batches en lisant le memmap.

Le teacher est la regle causale `oracle_action` de `train_bc_v2.py`. On calcule
deux cibles de loss :
  - entropie marginale des labels teacher (baseline sans etat) ;
  - entropie conditionnelle estimee par bins des entrees de la regle
    (has_position, in_range, vol_fast, ext_dev, drawdown_pct).

Le dashboard affiche la val loss du modele vs la cible conditionnelle.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import pickle
import signal
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.actions_v2 import (  # noqa: E402
    FACTORIZED_HEAD_SIZES,
    action_from_heads,
    head_indices,
    keep,
    open_reposition,
)
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.real_bars import RealBarsDataset, make_env, stable_seed  # noqa: E402
from train_bc_v2 import (  # noqa: E402
    EpisodeTimeout,
    _episode_alarm,
    active_mask,
    class_weights,
    evaluate,
    make_env as bc_make_env,
    masked_loss,
    oracle_action,
    split_pools,
    summarize,
)

HEAD_NAMES = ("kind", "slot", "width", "side", "shape", "allocation", "fraction")
WINDOW = 64
N_FEATURES = 95
DECISIONS = 24


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, required=True)
    parser.add_argument("--index-file", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "fidelity")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--backtest-per-pool", type=int, default=5)
    parser.add_argument("--teacher-bins", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-backtest-episodes", type=int, default=None)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Worker oracle : states/labels/masks/context -> memmap
# ---------------------------------------------------------------------------

_DATASET: RealBarsDataset | None = None


def _init_worker(bars_file: str, index_file: str) -> None:
    global _DATASET
    _DATASET = RealBarsDataset(bars_file, index_file)


def build_episode_state(task: tuple) -> dict:
    signal.signal(signal.SIGALRM, _episode_alarm)
    signal.alarm(5)
    try:
        return _build_episode_state(task)
    finally:
        signal.alarm(0)


def _build_episode_state(task: tuple) -> dict:
    assert _DATASET is not None
    index, pool, epoch, half = task
    bars, meta = _DATASET.read_episode(index)
    env = make_env(
        bars,
        meta,
        seed=stable_seed(pool, epoch, half, "bc_full"),
        features_v2=True,
    )
    states = np.zeros((DECISIONS, WINDOW, N_FEATURES), dtype=np.float32)
    labels = np.zeros((DECISIONS, 7), dtype=np.int8)
    masks = np.zeros((DECISIONS, 7), dtype=bool)
    context = np.zeros((DECISIONS, 5), dtype=np.float32)
    rewards = np.zeros(DECISIONS, dtype=np.float32)
    done = False
    step = 0
    info = env.last_info
    while not done and step < DECISIONS:
        state = env.window()
        info = env.last_info
        action = oracle_action(env)
        heads = head_indices(action)
        states[step] = state
        labels[step] = heads
        masks[step] = active_mask(heads[0])
        context[step] = (
            float(info.get("has_position", 0)),
            float(info.get("in_range", 0)),
            float(info.get("vol_fast") or 0.0),
            float(info.get("ext_dev") or 0.0),
            float(info.get("drawdown_pct") or 0.0),
        )
        _, reward, done, info = env.step_v2(action)
        rewards[step] = float(reward)
        step += 1
    final = env.last_info
    return {
        "index": int(index),
        "pool": pool,
        "epoch": int(epoch),
        "half": int(half),
        "steps": step,
        "states": states[:step],
        "labels": labels[:step],
        "masks": masks[:step],
        "context": context[:step],
        "rewards": rewards[:step],
        "oracle_net_pct": float(final.get("cum_net_pct") or 0.0),
        "oracle_dd_pct": float(final.get("max_drawdown_pct") or 0.0),
    }


# ---------------------------------------------------------------------------
# Cibles teacher
# ---------------------------------------------------------------------------


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return float(-(p * np.log(p + 1e-12)).sum())


def timed_backtest_student(model, episodes: list[dict], device, timeout: float = 5.0):
    nets: list[float] = []
    dds: list[float] = []
    skipped = 0
    model.eval()
    for episode in episodes:
        signal.alarm(max(1, int(timeout)))
        try:
            env = bc_make_env(
                episode["bars"],
                episode["meta"],
                seed=abs(hash((episode["pool"], episode["epoch"], episode["half"], "student"))) % (2**31),
            )
            done = False
            while not done:
                state = env.window()
                with torch.no_grad():
                    xb = torch.from_numpy(state[None]).float().to(device)
                    logits, _ = model(xb)
                    heads = [int(item[0, -1, :].argmax().item()) for item in logits]
                _, _, done, info = env.step_v2(action_from_heads(heads))
            nets.append(float(info.get("cum_net_pct") or 0.0))
            dds.append(float(info.get("max_drawdown_pct") or 0.0))
        except EpisodeTimeout:
            skipped += 1
        finally:
            signal.alarm(0)
    return nets, dds, skipped


def timed_backtest_fixed(episodes: list[dict], timeout: float = 5.0):
    nets: list[float] = []
    dds: list[float] = []
    skipped = 0
    for episode in episodes:
        signal.alarm(max(1, int(timeout)))
        try:
            env = bc_make_env(
                episode["bars"],
                episode["meta"],
                seed=abs(hash((episode["pool"], episode["epoch"], episode["half"], "fixed"))) % (2**31),
            )
            env.step_v2(open_reposition(0, 4, 0.5, "spot", 1.0))
            done = False
            while not done:
                _, _, done, info = env.step_v2(keep())
            nets.append(float(info.get("cum_net_pct") or 0.0))
            dds.append(float(info.get("max_drawdown_pct") or 0.0))
        except EpisodeTimeout:
            skipped += 1
        finally:
            signal.alarm(0)
    return nets, dds, skipped


def teacher_targets(
    labels: np.ndarray,
    masks: np.ndarray,
    context: np.ndarray,
    weights: list[torch.Tensor],
    bins: int = 8,
) -> dict:
    """Entropie marginale + conditionnelle estimee par bins des entrees de la regle."""
    n = labels.shape[0]
    y = labels.reshape(-1, labels.shape[-1])
    m = masks.reshape(-1, masks.shape[-1])
    ctx = context.reshape(-1, context.shape[-1])
    edges = []
    for dim in (2, 3, 4):
        values = ctx[m.any(axis=1), dim]
        if len(values) > 1:
            edges.append(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
        else:
            edges.append(np.array([]))
    codes = np.zeros(len(ctx), dtype=np.int64)
    codes += (ctx[:, 0] > 0.5).astype(np.int64)
    codes += 2 * (ctx[:, 1] > 0.5).astype(np.int64)
    mult = 4
    for dim, edge in zip((2, 3, 4), edges):
        digit = np.digitize(ctx[:, dim], edge) if len(edge) else np.zeros(len(ctx), dtype=np.int64)
        codes += mult * digit
        mult *= len(edge) + 1
    _, inverse = np.unique(codes, return_inverse=True)

    marginal = {}
    conditional = {}
    for head in range(y.shape[1]):
        mask = m[:, head]
        if not mask.any():
            marginal[HEAD_NAMES[head]] = {"weighted": 0.0, "unweighted": 0.0}
            conditional[HEAD_NAMES[head]] = {"weighted": 0.0, "unweighted": 0.0}
            continue
        size = FACTORIZED_HEAD_SIZES[head]
        yh = y[mask, head].astype(np.int64)
        ch = inverse[mask]
        weight = weights[head].detach().cpu().numpy()
        counts = np.bincount(yh, minlength=size)
        p = counts / max(counts.sum(), 1)
        marginal[HEAD_NAMES[head]] = {
            "weighted": float(-(p * weight * np.log(p + 1e-12)).sum()),
            "unweighted": float(-(p * np.log(p + 1e-12)).sum()),
        }
        weighted = 0.0
        unweighted = 0.0
        total = 0
        for code in np.unique(ch):
            selected = ch == code
            yb = yh[selected]
            cb = np.bincount(yb, minlength=size)
            pb = cb / max(cb.sum(), 1)
            count = int(selected.sum())
            weighted += count * float(-(pb * weight * np.log(pb + 1e-12)).sum())
            unweighted += count * float(-(pb * np.log(pb + 1e-12)).sum())
            total += count
        conditional[HEAD_NAMES[head]] = {
            "weighted": weighted / max(total, 1),
            "unweighted": unweighted / max(total, 1),
        }
    return {
        "marginal": marginal,
        "conditional": conditional,
        "marginal_mean": float(np.mean([marginal[name]["weighted"] for name in HEAD_NAMES])),
        "conditional_mean": float(np.mean([conditional[name]["weighted"] for name in HEAD_NAMES])),
        "marginal_mean_unweighted": float(np.mean([marginal[name]["unweighted"] for name in HEAD_NAMES])),
        "conditional_mean_unweighted": float(np.mean([conditional[name]["unweighted"] for name in HEAD_NAMES])),
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.max_episodes = args.max_episodes or 200
        args.epochs = min(args.epochs, 1)
        args.workers = min(args.workers, 2)
        args.backtest_per_pool = min(args.backtest_per_pool, 1)
        args.max_backtest_episodes = args.max_backtest_episodes or 8

    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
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
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    total = len(episodes)
    print(f"episodes={total} device={device}", flush=True)

    states_path = args.out / "states.npy"
    labels_path = args.out / "labels.npy"
    masks_path = args.out / "masks.npy"
    context_path = args.out / "context.npy"
    rewards_path = args.out / "rewards.npy"
    states = np.lib.format.open_memmap(
        states_path, mode="w+", dtype=np.float32, shape=(total, DECISIONS, WINDOW, N_FEATURES)
    )
    labels = np.lib.format.open_memmap(
        labels_path, mode="w+", dtype=np.int8, shape=(total, DECISIONS, 7)
    )
    masks = np.lib.format.open_memmap(
        masks_path, mode="w+", dtype=bool, shape=(total, DECISIONS, 7)
    )
    context = np.lib.format.open_memmap(
        context_path, mode="w+", dtype=np.float32, shape=(total, DECISIONS, 5)
    )
    rewards = np.lib.format.open_memmap(
        rewards_path, mode="w+", dtype=np.float32, shape=(total, DECISIONS)
    )
    oracle_net = np.zeros(total, dtype=np.float32)
    oracle_dd = np.zeros(total, dtype=np.float32)
    meta = [
        {
            "index": index,
            "pool": str(episode["pool"]),
            "epoch": int(episode["epoch"]),
            "half": int(episode["half"]),
            "valid": False,
        }
        for index, episode in enumerate(episodes)
    ]

    tasks = [(index, str(ep["pool"]), int(ep["epoch"]), int(ep["half"])) for index, ep in enumerate(episodes)]
    done = 0
    failed = 0
    started_oracle = time.time()
    write_progress(
        {
            "phase": "oracle",
            "done": 0,
            "total": total,
            "pools": len({task[1] for task in tasks}),
            "epochs": len({task[2] for task in tasks}),
            "elapsed_s": 0.0,
            "failed": 0,
            "message": "construction des states BC dans le memmap",
        }
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(args.bars_file), str(args.index_file)),
    ) as pool:
        futures = {pool.submit(build_episode_state, task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            index = task[0]
            done += 1
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                failed += 1
                if failed <= 20 or failed % 50 == 0:
                    print(f"oracle fail {task[1][:8]} {task[2]}/{task[3]}: {exc}", flush=True)
                if done % 10 == 0 or done == total:
                    elapsed = max(time.time() - started_oracle, 1e-9)
                    write_progress(
                        {
                            "phase": "oracle",
                            "done": done,
                            "total": total,
                            "pools": len({item[1] for item in tasks}),
                            "epochs": len({item[2] for item in tasks}),
                            "elapsed_s": round(elapsed, 1),
                            "episodes_per_s": round(done / elapsed, 2),
                            "failed": failed,
                        }
                    )
                continue
            steps = int(result["steps"])
            states[index, :steps] = result["states"]
            labels[index, :steps] = result["labels"]
            masks[index, :steps] = result["masks"]
            context[index, :steps] = result["context"]
            rewards[index, :steps] = result["rewards"]
            oracle_net[index] = result["oracle_net_pct"]
            oracle_dd[index] = result["oracle_dd_pct"]
            meta[index]["valid"] = True
            if done % 10 == 0 or done == total:
                elapsed = max(time.time() - started_oracle, 1e-9)
                write_progress(
                    {
                        "phase": "oracle",
                        "done": done,
                        "total": total,
                        "pools": len({item[1] for item in tasks}),
                        "epochs": len({item[2] for item in tasks}),
                        "elapsed_s": round(elapsed, 1),
                        "episodes_per_s": round(done / elapsed, 2),
                        "failed": failed,
                    }
                )
            if done % 100 == 0 or done == total:
                states.flush()
                labels.flush()
                masks.flush()
                context.flush()
                rewards.flush()
    states.flush()
    labels.flush()
    masks.flush()
    context.flush()
    rewards.flush()

    valid_indices = [index for index, item in enumerate(meta) if item["valid"]]
    valid_episodes = [meta[index] for index in valid_indices]
    if not valid_episodes:
        raise SystemExit("aucun episode BC valide")
    test_pools, val_pools, train_pools = split_pools(
        valid_episodes, args.test_fraction, args.val_fraction
    )
    train_indices = [index for index in valid_indices if meta[index]["pool"] in set(train_pools) - val_pools]
    val_indices = [index for index in valid_indices if meta[index]["pool"] in val_pools]
    test_indices = [index for index in valid_indices if meta[index]["pool"] in test_pools]
    print(
        f"pools train/val/test={len(set(train_pools) - val_pools)}/{len(val_pools)}/{len(test_pools)} "
        f"episodes={len(train_indices)}/{len(val_indices)}/{len(test_indices)}",
        flush=True,
    )

    y_train = np.asarray(labels[train_indices]).reshape(-1, 7).astype(np.int64)
    m_train = np.asarray(masks[train_indices]).reshape(-1, 7)
    ctx_train = np.asarray(context[train_indices]).reshape(-1, 5)
    y_val = np.asarray(labels[val_indices]).reshape(-1, 7).astype(np.int64)
    m_val = np.asarray(masks[val_indices]).reshape(-1, 7)
    y_test = np.asarray(labels[test_indices]).reshape(-1, 7).astype(np.int64)
    m_test = np.asarray(masks[test_indices]).reshape(-1, 7)
    weights = [
        class_weights(y_train[:, head], m_train[:, head], size, device)
        for head, size in enumerate(FACTORIZED_HEAD_SIZES)
    ]
    teacher = teacher_targets(y_train, m_train, ctx_train, weights, bins=args.teacher_bins)
    print(
        f"teacher marginal={teacher['marginal_mean']:.4f} conditional={teacher['conditional_mean']:.4f}",
        flush=True,
    )

    model = LPTransformer(
        n_features=N_FEATURES,
        max_len=289,
        d_model=128,
        n_heads=4,
        n_layers=4,
        ff_dim=512,
    ).to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    print(f"model params={params} features={N_FEATURES} device={device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_val = float("inf")
    best_state = None
    history: list[dict] = []
    val_states = np.asarray(states[val_indices]).reshape(-1, WINDOW, N_FEATURES)
    test_states = np.asarray(states[test_indices]).reshape(-1, WINDOW, N_FEATURES)
    train_episodes = np.asarray(train_indices, dtype=np.int64)
    train_samples = len(train_indices) * DECISIONS

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(train_samples)
        total_loss = 0.0
        batches = 0
        epoch_started = time.time()
        for start_index in range(0, len(perm), args.batch):
            idx = perm[start_index:start_index + args.batch]
            episodes_idx = train_episodes[idx // DECISIONS]
            decisions_idx = idx % DECISIONS
            xb = torch.from_numpy(np.asarray(states[episodes_idx, decisions_idx])).to(device)
            yb = torch.from_numpy(y_train[idx]).to(device)
            mb = torch.from_numpy(m_train[idx]).to(device)
            logits, _ = model(xb)
            logits = [head[:, -1, :] for head in logits]
            loss = masked_loss(logits, yb, mb, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        train_loss = total_loss / max(batches, 1)
        val_loss, val_acc = evaluate(model, val_states, y_val, m_val, weights, device)
        gap = val_loss - teacher["conditional_mean"]
        record = {
            "epoch": epoch,
            "epochs": args.epochs,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "teacher_marginal": teacher["marginal_mean"],
            "teacher_conditional": teacher["conditional_mean"],
            "gap": gap,
            "val_acc": val_acc,
            "params": params,
            "device": str(device),
            "epoch_seconds": round(time.time() - epoch_started, 1),
        }
        history.append(record)
        print(
            f"epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f} "
            f"teacher={teacher['conditional_mean']:.4f} gap={gap:+.4f} "
            f"acc_kind={val_acc['kind']:.3f} acc_width={val_acc['width']:.3f} "
            f"acc_side={val_acc['side']:.3f} t={record['epoch_seconds']:.1f}s",
            flush=True,
        )
        write_progress(
            {
                "phase": "training",
                **record,
                "history": history[-20:],
                "teacher": teacher,
                "done": len(valid_indices),
                "total": total,
            }
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_states, y_test, m_test, weights, device)
    print(f"test loss={test_loss:.4f} acc={ {k: round(v, 3) for k, v in test_acc.items()} }", flush=True)

    # Backtest sur un sous-ensemble test, en rechargeant les bars depuis l'index.
    dataset = RealBarsDataset(args.bars_file, args.index_file)
    by_pool: dict[str, list[int]] = defaultdict(list)
    for index in test_indices:
        by_pool[meta[index]["pool"]].append(index)
    backtest_indices: list[int] = []
    for pool in sorted(by_pool):
        backtest_indices.extend(sorted(by_pool[pool], key=lambda i: (meta[i]["epoch"], meta[i]["half"]))[: args.backtest_per_pool])
    if args.max_backtest_episodes:
        backtest_indices = backtest_indices[: args.max_backtest_episodes]
    backtest_episodes = []
    for index in backtest_indices:
        bars, ep_meta = dataset.read_episode(index)
        backtest_episodes.append(
            {
                "pool": meta[index]["pool"],
                "epoch": meta[index]["epoch"],
                "half": meta[index]["half"],
                "bars": bars,
                "meta": ep_meta,
                "oracle_net_pct": float(oracle_net[index]),
                "oracle_dd_pct": float(oracle_dd[index]),
            }
        )
    print(f"backtest episodes={len(backtest_episodes)}", flush=True)
    write_progress(
        {
            "phase": "backtest",
            "done": 0,
            "total": len(backtest_episodes),
            "test_loss": test_loss,
            "test_acc": test_acc,
            "teacher": teacher,
            "history": history[-20:],
            "params": params,
            "device": str(device),
        }
    )
    signal.signal(signal.SIGALRM, _episode_alarm)
    student_nets, student_dds, student_skipped = timed_backtest_student(model, backtest_episodes, device)
    fixed_nets, fixed_dds, fixed_skipped = timed_backtest_fixed(backtest_episodes)
    oracle_nets = [episode["oracle_net_pct"] for episode in backtest_episodes]
    oracle_dds = [episode["oracle_dd_pct"] for episode in backtest_episodes]
    dataset.close()
    summary = {
        "model_params": params,
        "device": str(device),
        "pools": {
            "train": sorted(set(train_pools) - val_pools),
            "val": sorted(val_pools),
            "test": sorted(test_pools),
        },
        "episodes": {
            "train": len(train_indices),
            "val": len(val_indices),
            "test": len(test_indices),
            "backtest": len(backtest_episodes),
        },
        "samples": {
            "train": int(len(train_indices) * DECISIONS),
            "val": int(len(val_indices) * DECISIONS),
            "test": int(len(test_indices) * DECISIONS),
        },
        "history": history,
        "teacher": teacher,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "backtest": {
            "student": {"net": summarize(student_nets), "drawdown": summarize(student_dds), "skipped": student_skipped},
            "oracle_rule": {"net": summarize(oracle_nets), "drawdown": summarize(oracle_dds)},
            "fixed_5pct": {"net": summarize(fixed_nets), "drawdown": summarize(fixed_dds), "skipped": fixed_skipped},
            "keep": {"net": summarize([0.0] * len(backtest_episodes)), "drawdown": summarize([0.0] * len(backtest_episodes))},
        },
    }
    torch.save(
        {"model": model.state_dict(), "n_features": N_FEATURES, "head_sizes": FACTORIZED_HEAD_SIZES},
        args.out / "model.pt",
    )
    (args.out / "results.json").write_text(json.dumps(summary, indent=1, default=str))
    write_progress(
        {
            "phase": "done",
            "results": summary,
            "teacher": teacher,
            "history": history,
            "params": params,
            "device": str(device),
            "elapsed_s": round(time.time() - start, 1),
        }
    )
    print(json.dumps(summary["backtest"], indent=1), flush=True)
    print(f"saved {args.out / 'model.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
