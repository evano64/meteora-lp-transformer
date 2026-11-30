#!/usr/bin/env python
"""Entraine la tete predictive auxiliaire sur un dataset de bougies 5 minutes.

Le script construit les labels futurs (volume 5/15/60 min, volatilite, fee yield
par bin, crash) depuis ``runs/selected_dataset`` puis entraine une tete MLP sur
les features causales compatibles avec ``env.N_FEATURES``. Il sauvegarde un
checkpoint rechargeable avec :func:`meteora_lp.predictive.load_predictive_checkpoint`.

Exemple rapide (smoke test) :

    python scripts/train_predictive.py --epochs 2 --max-tokens 8 --limit-bars 1500

Exemple complet :

    python scripts/train_predictive.py --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from meteora_lp.env import N_FEATURES
from meteora_lp.model import LPTransformer
from meteora_lp.predictive import (
    PREDICTIVE_FEATURE_NAMES,
    ForwardLabels,
    PredictiveConfig,
    PredictiveHead,
    PredictiveOutputs,
    PredictiveTargets,
    SOL_PRICE_USD,
    TargetScaler,
    TransformerLatentAdapter,
    build_features_from_bars,
    build_labels_from_bars,
    evaluate_predictions,
    predictive_loss,
    save_predictive_checkpoint,
)


@dataclass
class PreparedToken:
    """Features et labels d'un token, calcules une seule fois."""

    name: str
    pool: str
    split: str
    features: np.ndarray
    labels: ForwardLabels
    bars: int
    bin_step: int
    fee_rate: float
    tvl_sol: float


def _json_clean(value: Any) -> Any:
    """Rend une structure serialisable JSON (NaN/inf -> null)."""

    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, torch.Tensor):
        return _json_clean(value.detach().cpu().tolist())
    return value


def _split_values(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    return values or ("train",)


def _load_manifest(dataset_dir: pathlib.Path) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest introuvable: {manifest_path}")
    return json.loads(manifest_path.read_text())


def _prepare_token(
    dataset_dir: pathlib.Path,
    token: dict[str, Any],
    config: PredictiveConfig,
    *,
    limit_bars: int,
    sol_price_usd: float,
) -> PreparedToken:
    file_name = token.get("file")
    if not file_name:
        raise ValueError("token sans fichier")
    payload = json.loads((dataset_dir / file_name).read_text())
    bars = payload["bars"]
    if limit_bars > 0:
        bars = bars[:limit_bars]
    bin_step = int(token["bin_step"])
    fee_rate = float(token["fee_rate"])
    tvl_sol = float(token["tvl_sol"])
    features = build_features_from_bars(
        bars,
        bin_step=bin_step,
        fee_rate=fee_rate,
        tvl_sol=tvl_sol,
        sol_price_usd=sol_price_usd,
    )
    labels = build_labels_from_bars(
        bars,
        bin_step=bin_step,
        fee_rate=fee_rate,
        tvl_sol=tvl_sol,
        sol_price_usd=sol_price_usd,
        config=config,
    )
    return PreparedToken(
        name=str(token.get("name", "")),
        pool=str(token.get("pool", "")),
        split=str(token.get("split", "train")),
        features=features,
        labels=labels,
        bars=len(bars),
        bin_step=bin_step,
        fee_rate=fee_rate,
        tvl_sol=tvl_sol,
    )


def load_dataset(
    dataset_dir: pathlib.Path,
    config: PredictiveConfig,
    *,
    splits: Sequence[str],
    max_tokens: int,
    limit_bars: int,
    min_bars: int,
    sol_price_usd: float,
    seed: int,
    allow_empty: bool = False,
) -> tuple[list[PreparedToken], dict[str, Any]]:
    """Charge et prepare les tokens d'un ou plusieurs splits du manifest."""

    manifest = _load_manifest(dataset_dir)
    wanted = set(splits)
    candidates = [
        token
        for token in manifest.get("tokens", [])
        if token.get("file") and str(token.get("split", "train")) in wanted
    ]
    candidates.sort(key=lambda token: (str(token.get("name", "")), str(token.get("pool", ""))))
    skipped: list[dict[str, str]] = []
    prepared: list[PreparedToken] = []
    counts: dict[str, int] = {}
    for token in candidates:
        split = str(token.get("split", "train"))
        seen = counts.get(split, 0)
        if max_tokens > 0 and seen >= max_tokens:
            continue
        try:
            item = _prepare_token(
                dataset_dir,
                token,
                config,
                limit_bars=limit_bars,
                sol_price_usd=sol_price_usd,
            )
        except Exception as error:  # dataset partiel : on saute le token
            skipped.append(
                {
                    "name": str(token.get("name", "")),
                    "pool": str(token.get("pool", "")),
                    "reason": repr(error),
                }
            )
            continue
        if item.bars < min_bars:
            skipped.append(
                {
                    "name": item.name,
                    "pool": item.pool,
                    "reason": f"seulement {item.bars} bougies (< {min_bars})",
                }
            )
            continue
        prepared.append(item)
        counts[split] = seen + 1
    if not prepared and not allow_empty:
        raise SystemExit(
            f"aucun token prepare pour les splits {sorted(wanted)} dans {dataset_dir}"
        )
    info = {
        "dataset_dir": str(dataset_dir),
        "requested_splits": list(splits),
        "tokens": len(prepared),
        "bars": int(sum(item.bars for item in prepared)),
        "tokens_by_split": {
            split: sum(1 for item in prepared if item.split == split)
            for split in sorted({item.split for item in prepared})
        },
        "skipped": skipped[:50],
        "skipped_count": len(skipped),
        "seed": seed,
    }
    return prepared, info


def split_tokens(
    train_tokens: list[PreparedToken],
    val_tokens: list[PreparedToken],
    *,
    seed: int,
) -> tuple[list[PreparedToken], list[PreparedToken], bool]:
    """Retourne (train, val, val_est_holdout).

    Si le manifest ne fournit aucun token de validation, 15 % des tokens
    d'entrainement sont mis de cote de facon deterministe.
    """

    if not train_tokens:
        raise SystemExit("aucun token d'entrainement")
    if val_tokens:
        return train_tokens, val_tokens, True
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_tokens))
    n_val = max(1, int(round(0.15 * len(train_tokens))))
    if len(train_tokens) - n_val < 1:
        raise SystemExit("pas assez de tokens pour un split de validation")
    val_indices = set(int(index) for index in order[:n_val])
    train = [token for index, token in enumerate(train_tokens) if index not in val_indices]
    val = [token for index, token in enumerate(train_tokens) if index in val_indices]
    return train, val, False


def concatenate_labels(labels: Sequence[ForwardLabels], config: PredictiveConfig) -> ForwardLabels:
    """Concatene les labels de plusieurs tokens (pour fit du scaler)."""

    return ForwardLabels(
        volume=np.concatenate([item.volume for item in labels], axis=0),
        volatility=np.concatenate([item.volatility for item in labels], axis=0),
        fee_yield=np.concatenate([item.fee_yield for item in labels], axis=0),
        crash=np.concatenate([item.crash for item in labels], axis=0),
        volume_horizons=config.volume_horizons,
        volatility_horizons=config.volatility_horizons,
        fee_offsets=config.fee_offsets,
        minutes_per_decision=config.minutes_per_decision,
    )


WindowRef = tuple[int, int]


def build_windows(
    tokens: Sequence[PreparedToken],
    *,
    seq_len: int,
    stride: int,
    max_windows: int,
    seed: int,
) -> list[WindowRef]:
    """Liste des (index token, debut) pour des fenetres de ``seq_len`` pas."""

    windows: list[WindowRef] = []
    for token_index, token in enumerate(tokens):
        length = int(token.features.shape[0])
        if length < seq_len:
            continue
        for start in range(0, length - seq_len + 1, stride):
            windows.append((token_index, start))
    if not windows:
        raise SystemExit(
            f"aucune fenetre de {seq_len} pas ; reduire --seq-len ou --min-bars"
        )
    if max_windows > 0 and len(windows) > max_windows:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(windows), size=max_windows, replace=False)
        windows = [windows[int(index)] for index in np.sort(chosen)]
    return windows


def _batch_arrays(
    refs: Sequence[WindowRef],
    tokens: Sequence[PreparedToken],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    first = tokens[refs[0][0]]
    n_volume = first.labels.volume.shape[1]
    n_volatility = first.labels.volatility.shape[1]
    n_bins = first.labels.fee_yield.shape[1]
    batch = len(refs)
    features = np.empty((batch, seq_len, first.features.shape[1]), dtype=np.float32)
    volume = np.empty((batch, seq_len, n_volume), dtype=np.float32)
    volatility = np.empty((batch, seq_len, n_volatility), dtype=np.float32)
    fee_yield = np.empty((batch, seq_len, n_bins), dtype=np.float32)
    crash = np.empty((batch, seq_len), dtype=np.float32)
    for index, (token_index, start) in enumerate(refs):
        token = tokens[token_index]
        stop = start + seq_len
        features[index] = token.features[start:stop]
        volume[index] = token.labels.volume[start:stop]
        volatility[index] = token.labels.volatility[start:stop]
        fee_yield[index] = token.labels.fee_yield[start:stop]
        crash[index] = token.labels.crash[start:stop]
    return features, volume, volatility, fee_yield, crash


def make_targets(
    volume: np.ndarray,
    volatility: np.ndarray,
    fee_yield: np.ndarray,
    crash: np.ndarray,
    device: torch.device,
) -> PredictiveTargets:
    """Construit les cibles torch sur ``device``."""

    return PredictiveTargets(
        volume=torch.as_tensor(volume, dtype=torch.float32, device=device),
        volatility=torch.as_tensor(volatility, dtype=torch.float32, device=device),
        fee_yield=torch.as_tensor(fee_yield, dtype=torch.float32, device=device),
        crash=torch.as_tensor(crash, dtype=torch.float32, device=device),
    )


def train_epoch(
    head: PredictiveHead,
    scaler: TargetScaler,
    optimizer: torch.optim.Optimizer,
    windows: Sequence[WindowRef],
    tokens: Sequence[PreparedToken],
    config: PredictiveConfig,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    rng: np.random.Generator,
    max_batches: int = 0,
    encoder: torch.nn.Module | None = None,
) -> dict[str, float]:
    """Une passe d'entrainement ; retourne la moyenne des composantes de loss."""

    head.train()
    order = rng.permutation(len(windows))
    totals: dict[str, float] = {}
    batches = 0
    for start in range(0, len(order), batch_size):
        if max_batches > 0 and batches >= max_batches:
            break
        refs = [windows[int(index)] for index in order[start:start + batch_size]]
        features, volume, volatility, fee_yield, crash = _batch_arrays(refs, tokens, seq_len)
        features_tensor = torch.as_tensor(features, device=device)
        targets = make_targets(volume, volatility, fee_yield, crash, device)
        targets = scaler.normalize(targets)
        inputs = encoder(features_tensor) if encoder is not None else features_tensor
        outputs = head(inputs)
        losses = predictive_loss(outputs, targets, config=config)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach())
        batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_windows(
    head: PredictiveHead,
    scaler: TargetScaler,
    windows: Sequence[WindowRef],
    tokens: Sequence[PreparedToken],
    config: PredictiveConfig,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    crash_prior_logit: float,
    encoder: torch.nn.Module | None = None,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Loss normalisee, metriques physiques et baseline constante."""

    head.eval()
    predictions: list[PredictiveOutputs] = []
    ground_truth: list[PredictiveTargets] = []
    loss_sum = 0.0
    batches = 0
    for start in range(0, len(windows), batch_size):
        refs = list(windows[start:start + batch_size])
        features, volume, volatility, fee_yield, crash = _batch_arrays(refs, tokens, seq_len)
        features_tensor = torch.as_tensor(features, device=device)
        targets = make_targets(volume, volatility, fee_yield, crash, device)
        normalized_targets = scaler.normalize(targets)
        inputs = encoder(features_tensor) if encoder is not None else features_tensor
        outputs = head(inputs)
        losses = predictive_loss(outputs, normalized_targets, config=config)
        loss_sum += float(losses["loss"])
        batches += 1
        predictions.append(
            PredictiveOutputs(
                volume=outputs.volume.detach().cpu(),
                volatility=outputs.volatility.detach().cpu(),
                fee_yield=outputs.fee_yield.detach().cpu(),
                crash_logit=outputs.crash_logit.detach().cpu(),
            )
        )
        ground_truth.append(
            PredictiveTargets(
                volume=normalized_targets.volume.detach().cpu(),
                volatility=normalized_targets.volatility.detach().cpu(),
                fee_yield=normalized_targets.fee_yield.detach().cpu(),
                crash=targets.crash.detach().cpu(),
            )
        )
    combined_outputs = PredictiveOutputs(
        volume=torch.cat([item.volume for item in predictions], dim=0),
        volatility=torch.cat([item.volatility for item in predictions], dim=0),
        fee_yield=torch.cat([item.fee_yield for item in predictions], dim=0),
        crash_logit=torch.cat([item.crash_logit for item in predictions], dim=0),
    )
    combined_targets = PredictiveTargets(
        volume=torch.cat([item.volume for item in ground_truth], dim=0),
        volatility=torch.cat([item.volatility for item in ground_truth], dim=0),
        fee_yield=torch.cat([item.fee_yield for item in ground_truth], dim=0),
        crash=torch.cat([item.crash for item in ground_truth], dim=0),
    )
    physical_outputs = scaler.denormalize_outputs(combined_outputs)
    physical_targets = scaler.denormalize_targets(combined_targets)
    metrics = evaluate_predictions(physical_outputs, physical_targets, config=config)
    baseline_outputs = PredictiveOutputs(
        volume=torch.zeros_like(combined_outputs.volume),
        volatility=torch.zeros_like(combined_outputs.volatility),
        fee_yield=torch.zeros_like(combined_outputs.fee_yield),
        crash_logit=torch.full_like(combined_outputs.crash_logit, crash_prior_logit),
    )
    baseline_outputs = scaler.denormalize_outputs(baseline_outputs)
    baseline = evaluate_predictions(baseline_outputs, physical_targets, config=config)
    return loss_sum / max(batches, 1), metrics, baseline


def _train_base_rate(tokens: Sequence[PreparedToken]) -> float:
    values = [token.labels.crash for token in tokens if token.labels.crash.size]
    if not values:
        return 0.1
    merged = np.concatenate([value.ravel() for value in values])
    finite = merged[np.isfinite(merged)]
    if finite.size == 0:
        return 0.1
    return float(np.clip(finite.mean(), 1e-4, 1.0 - 1e-4))


def _deepcopy_state(head: PredictiveHead) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


def load_transformer_checkpoint(
    path: str | pathlib.Path,
    device: torch.device,
) -> LPTransformer:
    """Recharge un ``LPTransformer`` sauvegarde par ``scripts/train.py``."""

    payload = torch.load(pathlib.Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"checkpoint transformer invalide: {path}")
    train = payload.get("train", {})
    state = payload["model"]
    max_len = int(state["pos"].shape[1]) if "pos" in state else int(train.get("decisions", 288)) + 1
    model = LPTransformer(
        N_FEATURES,
        max_len=max_len,
        d_model=int(train.get("d_model", state["in_proj.weight"].shape[0])),
        n_heads=int(train.get("n_heads", 4)),
        n_layers=int(train.get("n_layers", 4)),
        ff_dim=int(train.get("ff_dim", 4 * int(train.get("d_model", 128)))),
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, default=pathlib.Path("runs/selected_dataset"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runs_agent/predictive"))
    parser.add_argument(
        "--mode",
        type=str,
        default="features",
        choices=("features", "latent"),
        help="entraine la tete sur les features brutes ou sur le latent d'un transformer",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        type=pathlib.Path,
        default=None,
        help="checkpoint LPTransformer requis pour --mode latent",
    )
    parser.add_argument("--train-splits", type=str, default="train")
    parser.add_argument("--val-splits", type=str, default="val")
    parser.add_argument(
        "--test-splits",
        type=str,
        default="",
        help="splits evalues une fois apres l'entrainement (ex: test), vide = aucun",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=288)
    parser.add_argument("--stride", type=int, default=288)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8, help="0 = pas d'arret anticipe")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-tokens", type=int, default=0, help="par split, 0 = tous")
    parser.add_argument("--max-windows", type=int, default=0, help="0 = toutes")
    parser.add_argument("--limit-bars", type=int, default=0, help="0 = toutes les bougies")
    parser.add_argument("--min-bars", type=int, default=64)
    parser.add_argument("--fee-bins", type=int, default=13)
    parser.add_argument("--crash-horizon", type=int, default=12)
    parser.add_argument("--crash-drawdown", type=float, default=0.05)
    parser.add_argument("--sol-price", type=float, default=SOL_PRICE_USD)
    parser.add_argument("--checkpoint-name", type=str, default="head.pt")
    parser.add_argument("--max-batches-per-epoch", type=int, default=0, help="debug seulement")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs doit etre positif")
    if args.fee_bins < 1 or args.fee_bins % 2 == 0:
        raise SystemExit("--fee-bins doit etre un entier impair positif")
    half = args.fee_bins // 2
    fee_offsets = tuple(range(-half, half + 1))
    config = PredictiveConfig(
        fee_offsets=fee_offsets,
        crash_horizon=args.crash_horizon,
        crash_drawdown=args.crash_drawdown,
        hidden=args.hidden,
        dropout=args.dropout,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    started = time.time()
    train_split = _split_values(args.train_splits)
    val_split = _split_values(args.val_splits)
    print(
        json.dumps(
            {
                "event": "start",
                "device": str(device),
                "config": _json_clean(asdict(config)),
                "args": {key: _json_clean(value) for key, value in vars(args).items()},
            }
        ),
        flush=True,
    )

    train_raw, train_info = load_dataset(
        args.dataset,
        config,
        splits=train_split,
        max_tokens=args.max_tokens,
        limit_bars=args.limit_bars,
        min_bars=args.min_bars,
        sol_price_usd=args.sol_price,
        seed=args.seed,
    )
    val_raw, val_info = load_dataset(
        args.dataset,
        config,
        splits=val_split,
        max_tokens=args.max_tokens,
        limit_bars=args.limit_bars,
        min_bars=args.min_bars,
        sol_price_usd=args.sol_price,
        seed=args.seed,
        allow_empty=True,
    )
    train_tokens, val_tokens, val_is_holdout = split_tokens(train_raw, val_raw, seed=args.seed)
    train_windows = build_windows(
        train_tokens,
        seq_len=args.seq_len,
        stride=args.stride,
        max_windows=args.max_windows,
        seed=args.seed,
    )
    val_windows = build_windows(
        val_tokens,
        seq_len=args.seq_len,
        stride=args.stride,
        max_windows=args.max_windows,
        seed=args.seed + 1,
    )
    scaler = TargetScaler.fit(concatenate_labels([token.labels for token in train_tokens], config))
    base_rate = _train_base_rate(train_tokens)
    crash_prior_logit = math.log(base_rate / (1.0 - base_rate))
    feature_dim = int(train_tokens[0].features.shape[1])
    if feature_dim != N_FEATURES:
        raise RuntimeError(
            f"features {feature_dim} != env.N_FEATURES {N_FEATURES}"
        )
    encoder: torch.nn.Module | None = None
    transformer_parameters = 0
    if args.mode == "latent":
        if args.transformer_checkpoint is None:
            raise SystemExit("--transformer-checkpoint requis avec --mode latent")
        transformer = load_transformer_checkpoint(args.transformer_checkpoint, device)
        if args.seq_len > int(transformer.pos.size(1)):
            raise SystemExit(
                f"--seq-len {args.seq_len} > max_len {int(transformer.pos.size(1))}"
            )
        transformer_parameters = sum(
            parameter.numel() for parameter in transformer.parameters()
        )
        encoder = TransformerLatentAdapter(transformer, freeze=True)
        input_dim = int(transformer.in_proj.out_features)
        head_feature_names: tuple[str, ...] = tuple(
            f"latent_{index}" for index in range(input_dim)
        )
    else:
        input_dim = feature_dim
        head_feature_names = PREDICTIVE_FEATURE_NAMES
    head = PredictiveHead(input_dim, config).to(device)
    parameters = sum(parameter.numel() for parameter in head.parameters())
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    dataset_info = {
        "train": train_info,
        "validation": val_info,
        "validation_is_holdout": val_is_holdout,
        "mode": args.mode,
        "transformer_checkpoint": None
        if args.transformer_checkpoint is None
        else str(args.transformer_checkpoint),
        "transformer_parameters": int(transformer_parameters),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "train_bars": int(sum(token.bars for token in train_tokens)),
        "val_bars": int(sum(token.bars for token in val_tokens)),
        "feature_dim": feature_dim,
        "input_dim": int(input_dim),
        "parameters": int(parameters),
        "train_crash_base_rate": base_rate,
        "label_definitions": {
            "volume": "log1p(100 * forward_volume_sol / tvl_sol), horizons "
            f"{list(config.volume_horizons)} decisions",
            "volatility": "log1p(100 * sqrt(sum(log_return^2))), horizons "
            f"{list(config.volatility_horizons)} decisions",
            "fee_yield": "log1p(1e4 * fee_rate * volume_share_bin / liquidity_share_bin), "
            f"horizon {config.fee_horizon}, offsets {list(config.fee_offsets)}",
            "crash": f"1 si drawdown >= {config.crash_drawdown} sur "
            f"{config.crash_horizon} decisions (low intra-bougie)"
            if config.crash_use_low
            else f"1 si drawdown >= {config.crash_drawdown} sur {config.crash_horizon} decisions",
        },
    }
    print(json.dumps(_json_clean({"event": "dataset", **dataset_info}), indent=2), flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_baseline: dict[str, float] | None = None
    stale = 0
    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_losses = train_epoch(
            head,
            scaler,
            optimizer,
            train_windows,
            train_tokens,
            config,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            rng=rng,
            max_batches=args.max_batches_per_epoch,
            encoder=encoder,
        )
        val_loss, val_metrics, baseline_metrics = evaluate_windows(
            head,
            scaler,
            val_windows,
            val_tokens,
            config,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=device,
            crash_prior_logit=crash_prior_logit,
            encoder=encoder,
        )
        improved = val_loss < best_loss - 1e-6
        if improved:
            best_loss = val_loss
            best_epoch = epoch
            best_state = _deepcopy_state(head)
            best_metrics = val_metrics
            best_baseline = baseline_metrics
            stale = 0
        else:
            stale += 1
        record = {
            "epoch": epoch,
            "train_loss": train_losses.get("loss", float("nan")),
            "train_volume_loss": train_losses.get("volume_loss", float("nan")),
            "train_volatility_loss": train_losses.get("volatility_loss", float("nan")),
            "train_fee_yield_loss": train_losses.get("fee_yield_loss", float("nan")),
            "train_crash_loss": train_losses.get("crash_loss", float("nan")),
            "val_loss": val_loss,
            "best": improved,
            "seconds": round(time.time() - epoch_started, 2),
            "val_metrics": val_metrics,
        }
        history.append(record)
        print(
            json.dumps(
                _json_clean(
                    {
                        "event": "epoch",
                        **record,
                        "val_metrics": {
                            key: value
                            for key, value in val_metrics.items()
                            if key.endswith(("_mae", "_auc", "_corr", "_brier"))
                            or key.startswith("fee_yield_corr_mean")
                        },
                    }
                )
            ),
            flush=True,
        )
        if args.patience > 0 and stale >= args.patience:
            stopped_early = True
            print(json.dumps({"event": "early_stop", "epoch": epoch}), flush=True)
            break

    if best_state is not None:
        head.load_state_dict(best_state)
    test_metrics: dict[str, float] | None = None
    test_baseline: dict[str, float] | None = None
    if args.test_splits.strip():
        test_split = _split_values(args.test_splits)
        test_raw, test_info = load_dataset(
            args.dataset,
            config,
            splits=test_split,
            max_tokens=args.max_tokens,
            limit_bars=args.limit_bars,
            min_bars=args.min_bars,
            sol_price_usd=args.sol_price,
            seed=args.seed + 2,
            allow_empty=True,
        )
        dataset_info["test"] = test_info
        if test_raw:
            test_windows = build_windows(
                test_raw,
                seq_len=args.seq_len,
                stride=args.stride,
                max_windows=args.max_windows,
                seed=args.seed + 2,
            )
            _, test_metrics, test_baseline = evaluate_windows(
                head,
                scaler,
                test_windows,
                test_raw,
                config,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                device=device,
                crash_prior_logit=crash_prior_logit,
                encoder=encoder,
            )
            dataset_info["test"]["windows"] = len(test_windows)
            print(
                json.dumps(
                    _json_clean(
                        {
                            "event": "test",
                            "metrics": {
                                key: value
                                for key, value in test_metrics.items()
                                if key.endswith(("_mae", "_auc", "_corr", "_brier"))
                            },
                            "baseline": {
                                key: value
                                for key, value in test_baseline.items()
                                if key.endswith(("_mae", "_auc", "_corr", "_brier"))
                            },
                        }
                    )
                ),
                flush=True,
            )
    checkpoint_path = save_predictive_checkpoint(
        out_dir / args.checkpoint_name,
        head,
        config,
        scaler=scaler,
        metadata={
            "dataset": dataset_info,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "val_metrics": best_metrics or {},
            "baseline_metrics": best_baseline or {},
            "test_metrics": test_metrics or {},
            "test_baseline": test_baseline or {},
            "train_crash_base_rate": base_rate,
            "train_crash_prior_logit": crash_prior_logit,
            "feature_names": list(head_feature_names),
            "sol_price_usd": args.sol_price,
            "script": "scripts/train_predictive.py",
        },
        feature_names=head_feature_names,
    )
    elapsed = time.time() - started
    report = {
        "event": "done",
        "checkpoint": str(checkpoint_path),
        "elapsed_s": round(elapsed, 1),
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "stopped_early": stopped_early,
        "epochs_run": len(history),
        "val_metrics": best_metrics or {},
        "baseline_metrics": best_baseline or {},
        "test_metrics": test_metrics or {},
        "test_baseline": test_baseline or {},
        "dataset": dataset_info,
        "config": asdict(config),
        "args": vars(args),
        "history": history,
        "scaler": {
            "volume_mean": scaler.volume_mean.tolist(),
            "volume_std": scaler.volume_std.tolist(),
            "volatility_mean": scaler.volatility_mean.tolist(),
            "volatility_std": scaler.volatility_std.tolist(),
            "fee_yield_mean": scaler.fee_yield_mean.tolist(),
            "fee_yield_std": scaler.fee_yield_std.tolist(),
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(_json_clean(report), indent=2, allow_nan=False)
    )
    with (out_dir / "history.jsonl").open("w") as handle:
        for record in history:
            handle.write(json.dumps(_json_clean(record), allow_nan=False) + "\n")
    print(
        json.dumps(
            _json_clean(
                {
                    "event": "done",
                    "checkpoint": str(checkpoint_path),
                    "elapsed_s": round(elapsed, 1),
                    "best_epoch": best_epoch,
                    "best_val_loss": best_loss,
                    "val_metrics": {
                        key: value
                        for key, value in (best_metrics or {}).items()
                        if key.startswith(("volume_mae", "volume_corr", "volatility_mae", "volatility_corr", "fee_yield_mae", "fee_yield_corr", "crash_"))
                    },
                    "test_metrics": {
                        key: value
                        for key, value in (test_metrics or {}).items()
                        if key.startswith(("volume_mae", "volume_corr", "volatility_mae", "volatility_corr", "fee_yield_mae", "fee_yield_corr", "crash_"))
                    },
                }
            )
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
