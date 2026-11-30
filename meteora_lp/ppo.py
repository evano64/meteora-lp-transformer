"""Entrainement PPO de la politique transformer sur l'environnement LP.

La recompense d'entrainement depend de `EnvConfig.reward_mode` (voir meteora_lp/env.py) :
`hedged` par defaut, ou `pnl` / `breakeven`. Les journaux exposent le PnL vs HODL
(`pnl_pct_mean`), le net cumule frais - couts - IL (`net_pct_mean`), sa decomposition,
le drawdown, la fraction de pas negatifs, le taux de retour a l'equilibre et le temps
median de retour a l'equilibre.

La tete predictive auxiliaire est optionnelle (`TrainConfig.predictive_head`) :
les labels futurs sont construits depuis les `info` du rollout (prix, volume,
TVL, bin_step, fee rate) et la loss est ajoutee a la loss PPO. Le latent peut
etre detache (`predictive_detach_latent=True`, defaut) pour n'entrainer que la
tete, ou laisse attache pour regulariser le transformer.
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch.distributions import Categorical

from meteora_lp.env import (
    ACTION_HEAD_SIZES,
    ACTION_TYPES,
    N_FEATURES,
    EnvConfig,
    action_head_sizes,
    feature_dim,
)
from meteora_lp.model import LPTransformer
from meteora_lp.predictive import (
    PredictiveConfig,
    PredictiveMasks,
    PredictiveTargets,
    forward_labels,
    predictive_loss,
    roc_auc,
)
from meteora_lp.vec_env import LocalVecEnv, VecEnv

REPOSITION = ACTION_TYPES.index("reposition")


@dataclass
class TrainConfig:
    iterations: int = 300
    n_envs: int = 128
    n_workers: int = 14
    epochs: int = 4
    minibatch_envs: int = 16
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_dim: int = 512
    seed: int = 0
    checkpoint_every: int = 20
    out_dir: str = "runs/default"
    env_kind: str = "base"
    dataset_path: str | None = None
    init_checkpoint: str | None = None
    max_fee_rate: float | None = None
    min_tvl_usd: float | None = None
    min_volume_24h: float | None = None
    reward_clip: float = 0.0
    per_token_limit: int = 32
    # Tete predictive auxiliaire (desactivee par defaut : comportement inchange).
    predictive_head: bool = False
    predictive_coef: float = 0.1
    predictive_horizons: tuple[int, ...] = (1, 3, 12)
    predictive_fee_offsets: tuple[int, ...] = tuple(range(-6, 7))
    predictive_fee_horizon: int = 12
    predictive_crash_horizon: int = 12
    predictive_crash_drawdown: float = 0.05
    predictive_hidden: int = 128
    # True : le latent est detache, la loss auxiliaire n'entraine que la tete.
    predictive_detach_latent: bool = True


def device_of() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predictive_config_from_train(
    cfg: TrainConfig,
    minutes_per_decision: int = 5,
) -> PredictiveConfig:
    """Construit la configuration de la tete predictive depuis `TrainConfig`.

    `predictive_horizons` s'applique au volume et a la volatilite (en decisions).
    Les defauts `(1, 3, 12)` correspondent a 5, 15 et 60 minutes.
    """

    return PredictiveConfig(
        volume_horizons=tuple(int(value) for value in cfg.predictive_horizons),
        volatility_horizons=tuple(int(value) for value in cfg.predictive_horizons),
        fee_horizon=int(cfg.predictive_fee_horizon),
        fee_offsets=tuple(int(value) for value in cfg.predictive_fee_offsets),
        crash_horizon=int(cfg.predictive_crash_horizon),
        crash_drawdown=float(cfg.predictive_crash_drawdown),
        minutes_per_decision=int(minutes_per_decision),
        hidden=int(cfg.predictive_hidden),
    )


def _float_or_nan(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def predictive_targets_from_series(
    prices: np.ndarray,
    volume_sol: np.ndarray,
    tvl_sol: np.ndarray,
    bin_step: np.ndarray,
    fee_rate: np.ndarray,
    *,
    config: PredictiveConfig,
) -> tuple[PredictiveTargets, PredictiveMasks]:
    """Construit les labels predictifs a partir des series d'un rollout.

    Alignement causal
    -----------------
    ``prices[i, t]`` est le prix a la **decision** ``t`` (prix avant la premiere
    action a ``t=0``, puis prix de fin d'intervalle). ``volume_sol[i, t]`` est le
    volume de l'intervalle ``(t, t+1]``. `forward_labels` definit le label a `t`
    sur les bougies ``t+1 .. t+h`` ; en decalant le volume d'un cran
    (``volume_series[:, 0] = NaN``), le label a `t` porte bien sur les intervalles
    ``t .. t+h-1``, donc strictement posterieurs a la decision `t`.

    Le prix initial `prices[:, 0]` n'est pas expose par `reset` : les labels de
    volatilite, fee yield et crash de la position 0 sont donc `NaN` et masques.
    Le label de volume de la position 0 reste valide.
    """

    prices = np.asarray(prices, dtype=np.float64)
    volume_sol = np.asarray(volume_sol, dtype=np.float64)
    tvl_sol = np.asarray(tvl_sol, dtype=np.float64)
    bin_step = np.asarray(bin_step, dtype=np.float64)
    fee_rate = np.asarray(fee_rate, dtype=np.float64)
    if prices.ndim != 2:
        raise ValueError(f"prices doit etre [B, L], recu {prices.shape}")
    n, length = prices.shape
    if length < 2:
        raise ValueError("une serie predictive doit contenir au moins 2 decisions")
    if volume_sol.shape != (n, length - 1):
        raise ValueError(
            f"volume_sol doit etre {(n, length - 1)}, recu {volume_sol.shape}"
        )
    for name, array in (
        ("tvl_sol", tvl_sol),
        ("bin_step", bin_step),
        ("fee_rate", fee_rate),
    ):
        if array.shape != (n,):
            raise ValueError(f"{name} doit etre ({n},), recu {array.shape}")

    horizon = length - 1
    needed = max(
        config.volume_horizons
        + config.volatility_horizons
        + (config.fee_horizon, config.crash_horizon)
    )
    if needed > horizon:
        raise ValueError(
            f"horizon predictif {needed} > horizon de rollout {horizon} : "
            "reduire --predictive-horizons/--predictive-fee-horizon/"
            "--predictive-crash-horizon ou augmenter --decisions"
        )

    volume_series = np.full((n, length), np.nan, dtype=np.float64)
    volume_series[:, 1:] = volume_sol

    volume_labels = []
    volatility_labels = []
    fee_labels = []
    crash_labels = []
    for index in range(n):
        if not np.isfinite(tvl_sol[index]) or tvl_sol[index] <= 0.0:
            raise ValueError(f"tvl_sol invalide pour l'environnement {index}: {tvl_sol[index]}")
        if not np.isfinite(bin_step[index]) or bin_step[index] <= 0.0:
            raise ValueError(f"bin_step invalide pour l'environnement {index}: {bin_step[index]}")
        if not np.isfinite(fee_rate[index]) or fee_rate[index] < 0.0:
            raise ValueError(f"fee_rate invalide pour l'environnement {index}: {fee_rate[index]}")
        labels = forward_labels(
            prices[index],
            volume_series[index],
            bin_step=float(bin_step[index]),
            fee_rate=float(fee_rate[index]),
            tvl_sol=float(tvl_sol[index]),
            config=config,
        )
        volume_labels.append(labels.volume)
        volatility_labels.append(labels.volatility)
        fee_labels.append(labels.fee_yield)
        crash_labels.append(labels.crash)

    volume = np.stack(volume_labels)
    volatility = np.stack(volatility_labels)
    fee_yield = np.stack(fee_labels)
    crash = np.stack(crash_labels)
    targets = PredictiveTargets(
        volume=torch.as_tensor(volume, dtype=torch.float32),
        volatility=torch.as_tensor(volatility, dtype=torch.float32),
        fee_yield=torch.as_tensor(fee_yield, dtype=torch.float32),
        crash=torch.as_tensor(crash, dtype=torch.float32),
    )
    masks = PredictiveMasks(
        volume=torch.as_tensor(np.isfinite(volume)),
        volatility=torch.as_tensor(np.isfinite(volatility)),
        fee_yield=torch.as_tensor(np.isfinite(fee_yield)),
        crash=torch.as_tensor(np.isfinite(crash)),
    )
    return targets, masks


def _round_stat(value) -> float | None:
    """Arrondit une statistique, en transformant NaN/None en None (JSON valide)."""
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number, 5)


def _label_fraction(mask: torch.Tensor | None) -> float:
    if mask is None or mask.numel() == 0:
        return 0.0
    return float(mask.float().mean())


def predictive_label_stats(targets: PredictiveTargets, masks: PredictiveMasks) -> dict:
    """Statistiques de couverture des labels, pour les logs d'entrainement."""

    crash_rate = None
    if bool(masks.crash.any()):
        crash_values = torch.nan_to_num(targets.crash, nan=0.0)
        crash_rate = float(crash_values[masks.crash].mean())
    return {
        "label_valid_volume": _label_fraction(masks.volume),
        "label_valid_volatility": _label_fraction(masks.volatility),
        "label_valid_fee_yield": _label_fraction(masks.fee_yield),
        "label_valid_crash": _label_fraction(masks.crash),
        "label_crash_rate": crash_rate,
    }


def log_prob_and_entropy(logits: list[torch.Tensor], actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probabilite et entropie jointes. Largeur, cote et forme ne comptent que pour l'action reposition."""
    type_dist = Categorical(logits=logits[0])
    logp = type_dist.log_prob(actions[:, 0])
    entropy = type_dist.entropy()
    mask = (actions[:, 0] == REPOSITION).float()
    for column, head in enumerate(logits[1:], start=1):
        dist = Categorical(logits=head)
        logp = logp + mask * dist.log_prob(actions[:, column])
        entropy = entropy + mask * dist.entropy()
    return logp, entropy


def sample_actions(logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([Categorical(logits=head).sample() for head in logits], dim=1)


def collect_rollouts(
    vec,
    model: LPTransformer,
    horizon: int,
    seeds: list[int],
    device: torch.device,
    per_token_limit: int = 32,
    reward_clip: float = 0.0,
    predictive_config: PredictiveConfig | None = None,
) -> dict:
    n = len(seeds)
    n_features = int(getattr(vec, "n_features", N_FEATURES))
    head_sizes = tuple(getattr(vec, "action_head_sizes", ACTION_HEAD_SIZES))
    feats = np.zeros((n, horizon + 1, n_features), dtype=np.float32)
    feats[:, 0] = vec.reset(seeds)
    actions = np.zeros((n, horizon, len(head_sizes)), dtype=np.int64)
    logps = np.zeros((n, horizon), dtype=np.float32)
    values = np.zeros((n, horizon + 1), dtype=np.float32)
    rewards = np.zeros((n, horizon), dtype=np.float64)
    # Series brutes pour les labels predictifs. `prices[:, 0]` reste NaN car
    # `reset` ne renvoie pas le prix initial ; voir predictive_targets_from_series.
    prices = np.full((n, horizon + 1), np.nan, dtype=np.float64) if predictive_config is not None else None
    interval_volume = np.zeros((n, horizon), dtype=np.float64) if predictive_config is not None else None
    tvl_sol = np.full(n, np.nan, dtype=np.float64) if predictive_config is not None else None
    bin_steps = np.full(n, np.nan, dtype=np.float64) if predictive_config is not None else None
    fee_rates = np.full(n, np.nan, dtype=np.float64) if predictive_config is not None else None
    repositions = np.zeros(n, dtype=np.int64)
    final_D = np.zeros(n, dtype=np.float64)
    final_net = np.zeros(n, dtype=np.float64)
    final_pnl = np.zeros(n, dtype=np.float64)
    final_fees = np.zeros(n, dtype=np.float64)
    final_costs = np.zeros(n, dtype=np.float64)
    final_il = np.zeros(n, dtype=np.float64)
    max_drawdown = np.zeros(n, dtype=np.float64)
    negative_steps = np.zeros(n, dtype=np.float64)
    gated_steps = np.zeros(n, dtype=np.float64)
    time_to_breakeven = np.full(n, -1, dtype=np.int64)
    breakeven_hit = np.zeros(n, dtype=bool)
    token_names: list[str | None] = [None] * n

    model.eval()
    with torch.no_grad():
        for t in range(horizon):
            prefix = torch.from_numpy(feats[:, : t + 1]).to(device)
            logits, value = model(prefix)
            last_logits = [head[:, -1] for head in logits]
            acts = sample_actions(last_logits)
            logp, _ = log_prob_and_entropy(last_logits, acts)
            values[:, t] = value[:, -1].cpu().numpy()
            logps[:, t] = logp.cpu().numpy()
            acts_np = acts.cpu().numpy()
            actions[:, t] = acts_np
            next_feats, step_rewards, infos = vec.step(acts_np)
            rewards[:, t] = step_rewards
            if reward_clip > 0:
                rewards[:, t] = np.clip(rewards[:, t], -reward_clip, reward_clip)
            for i, info in enumerate(infos):
                action_type = int(info.get("action_type", acts_np[i, 0]))
                repositions[i] += int(action_type == REPOSITION and info["executed"])
                final_D[i] = info["D"]
                final_net[i] = info.get("cum_net_pct", 0.0)
                final_pnl[i] = info.get("cum_pnl_pct", 100.0 * info["D"])
                final_fees[i] = info.get("cum_fees_pct", 0.0)
                final_costs[i] = info.get("cum_costs_pct", 0.0)
                final_il[i] = info.get("cum_il_pct", 0.0)
                max_drawdown[i] = info.get("max_drawdown_pct", 0.0)
                negative_steps[i] = info.get("negative_steps", 0)
                gated_steps[i] += float(bool(info.get("gated", False)))
                time_to_breakeven[i] = info.get("time_to_breakeven", -1)
                breakeven_hit[i] = bool(info.get("breakeven_hit", False))
                if info.get("token") is not None:
                    token_names[i] = info["token"]
                if predictive_config is not None:
                    prices[i, t + 1] = _float_or_nan(info.get("price"))
                    # `flow_sol` = volume observe (HardTokenEnv) ou simule (LPEnv).
                    interval_volume[i, t] = _float_or_nan(
                        info.get("flow_sol", info.get("volume_sol"))
                    )
                    if t == 0:
                        tvl_sol[i] = _float_or_nan(info.get("tvl_sol"))
                        bin_steps[i] = _float_or_nan(info.get("bin_step"))
                        fee_rates[i] = _float_or_nan(
                            info.get("economic_fee_rate", info.get("fee_rate"))
                        )
            feats[:, t + 1] = next_feats
        _, bootstrap = model(torch.from_numpy(feats).to(device))
        values[:, horizon] = bootstrap[:, -1].cpu().numpy()
    model.train()
    per_token = {}
    for name in sorted({name for name in token_names if name is not None}):
        values_D = np.array([final_D[i] for i in range(n) if token_names[i] == name])
        if values_D.size:
            per_token[name] = {
                "n": int(values_D.size),
                "pnl_pct_mean": round(float(100.0 * values_D.mean()), 4),
                "pnl_pct_median": round(float(100.0 * np.median(values_D)), 4),
            }
    if len(per_token) > per_token_limit:
        items = sorted(per_token.items(), key=lambda item: item[1]["pnl_pct_median"])
        half = max(1, per_token_limit // 2)
        per_token = dict(items[:half] + items[-half:])
    data = {
        "feats": feats,
        "actions": actions,
        "logps": logps,
        "values": values,
        "rewards": rewards,
        "repositions": repositions,
        "final_D": final_D,
        "final_net": final_net,
        "final_pnl": final_pnl,
        "final_fees": final_fees,
        "final_costs": final_costs,
        "final_il": final_il,
        "max_drawdown": max_drawdown,
        "negative_steps": negative_steps,
        "gated_steps": gated_steps,
        "time_to_breakeven": time_to_breakeven,
        "breakeven_hit": breakeven_hit,
        "per_token": per_token,
    }
    if predictive_config is not None:
        targets, masks = predictive_targets_from_series(
            prices,
            interval_volume,
            tvl_sol,
            bin_steps,
            fee_rates,
            config=predictive_config,
        )
        data["predictive_targets"] = targets
        data["predictive_masks"] = masks
        data["predictive_stats"] = predictive_label_stats(targets, masks)
    return data


def advantages(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    horizon = rewards.shape[1]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[0], dtype=np.float64)
    for t in reversed(range(horizon)):
        delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last
    returns = adv + values[:, :horizon]
    return adv, returns


def ppo_update(model: LPTransformer, optimizer: torch.optim.Optimizer, data: dict, cfg: TrainConfig, device: torch.device) -> dict:
    n, horizon = data["actions"].shape[:2]
    feats = torch.from_numpy(data["feats"]).to(device)
    actions = torch.from_numpy(data["actions"]).to(device)
    old_logp = torch.from_numpy(data["logps"]).to(device)
    adv = torch.from_numpy(data["adv"]).to(device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    returns = torch.from_numpy(data["returns"]).to(device)
    head = getattr(model, "predictive_head", None)
    use_predictive = bool(getattr(cfg, "predictive_head", False))
    if use_predictive:
        if head is None:
            raise ValueError(
                "predictive_head=True mais le modele n'a pas de tete predictive : "
                "construire LPTransformer(..., predictive_config=PredictiveConfig(...))"
            )
        if "predictive_targets" not in data or "predictive_masks" not in data:
            raise ValueError(
                "predictive_head=True mais data ne contient pas predictive_targets/"
                "predictive_masks : collecter les rollouts avec predictive_config"
            )
        raw_targets = data["predictive_targets"]
        raw_masks = data["predictive_masks"]
        pred_targets = PredictiveTargets(
            volume=raw_targets.volume.to(device),
            volatility=raw_targets.volatility.to(device),
            fee_yield=raw_targets.fee_yield.to(device),
            crash=raw_targets.crash.to(device),
        )
        pred_masks = PredictiveMasks(
            volume=None if raw_masks.volume is None else raw_masks.volume.to(device),
            volatility=None if raw_masks.volatility is None else raw_masks.volatility.to(device),
            fee_yield=None if raw_masks.fee_yield is None else raw_masks.fee_yield.to(device),
            crash=None if raw_masks.crash is None else raw_masks.crash.to(device),
            valid=None if raw_masks.valid is None else raw_masks.valid.to(device),
        )
        pred_config = head.config
        crash_auc_values: list[float] = []
    else:
        pred_targets = None
        pred_masks = None
        pred_config = None
        crash_auc_values = []

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0, "approx_kl": 0.0}
    if use_predictive:
        stats.update(
            {
                "pred_loss": 0.0,
                "pred_volume_loss": 0.0,
                "pred_vol_loss": 0.0,
                "pred_fee_loss": 0.0,
                "pred_crash_loss": 0.0,
            }
        )
    batches = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.minibatch_envs):
            idx = perm[start:start + cfg.minibatch_envs]
            hidden = None
            if use_predictive:
                logits, values, hidden = model(feats[idx], return_hidden=True)
            else:
                logits, values = model(feats[idx])
            flat_logits = [head_item[:, :horizon].reshape(-1, head_item.size(-1)) for head_item in logits]
            logp, entropy = log_prob_and_entropy(flat_logits, actions[idx].reshape(-1, actions.shape[2]))
            logp_old = old_logp[idx].reshape(-1)
            advantage = adv[idx].reshape(-1)
            ratio = torch.exp(logp - logp_old)
            unclipped = ratio * advantage
            clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * advantage
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * (values[:, :horizon].reshape(-1) - returns[idx].reshape(-1)).pow(2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy.mean()
            pred_losses = None
            batch_targets = None
            if use_predictive:
                assert head is not None and hidden is not None and pred_targets is not None and pred_masks is not None
                latent = hidden[:, :horizon]
                if cfg.predictive_detach_latent:
                    latent = latent.detach()
                outputs = head(latent)
                batch_targets = PredictiveTargets(
                    volume=pred_targets.volume[idx, :horizon],
                    volatility=pred_targets.volatility[idx, :horizon],
                    fee_yield=pred_targets.fee_yield[idx, :horizon],
                    crash=pred_targets.crash[idx, :horizon],
                )
                batch_masks = PredictiveMasks(
                    volume=None if pred_masks.volume is None else pred_masks.volume[idx, :horizon],
                    volatility=None if pred_masks.volatility is None else pred_masks.volatility[idx, :horizon],
                    fee_yield=None if pred_masks.fee_yield is None else pred_masks.fee_yield[idx, :horizon],
                    crash=None if pred_masks.crash is None else pred_masks.crash[idx, :horizon],
                    valid=None if pred_masks.valid is None else pred_masks.valid[idx, :horizon],
                )
                pred_losses = predictive_loss(
                    outputs,
                    batch_targets,
                    config=pred_config,
                    masks=batch_masks,
                )
                loss = loss + float(cfg.predictive_coef) * pred_losses["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                stats["policy_loss"] += float(policy_loss)
                stats["value_loss"] += float(value_loss)
                stats["entropy"] += float(entropy.mean())
                stats["clip_frac"] += float(((ratio - 1).abs() > cfg.clip).float().mean())
                stats["approx_kl"] += float((logp_old - logp).mean())
                if use_predictive and pred_losses is not None and batch_targets is not None:
                    stats["pred_loss"] += float(pred_losses["loss"])
                    stats["pred_volume_loss"] += float(pred_losses["volume_loss"])
                    stats["pred_vol_loss"] += float(pred_losses["volatility_loss"])
                    stats["pred_fee_loss"] += float(pred_losses["fee_yield_loss"])
                    stats["pred_crash_loss"] += float(pred_losses["crash_loss"])
                    crash_labels = batch_targets.crash.reshape(-1)
                    valid = torch.isfinite(crash_labels)
                    if pred_masks is not None and pred_masks.crash is not None:
                        valid = valid & pred_masks.crash[idx, :horizon].reshape(-1)
                    if bool(valid.any()):
                        scores = torch.sigmoid(outputs.crash_logit).reshape(-1)[valid].cpu().numpy()
                        labels = crash_labels[valid].cpu().numpy()
                        auc = roc_auc(labels, scores)
                        if np.isfinite(auc):
                            crash_auc_values.append(float(auc))
            batches += 1
    result = {key: value / batches for key, value in stats.items()}
    if use_predictive:
        result["pred_crash_auc"] = (
            float(np.mean(crash_auc_values)) if crash_auc_values else None
        )
    return result


def _load_init_state(model: LPTransformer, state_dict: dict) -> None:
    """Charge un checkpoint initial en tolerant les differences de tete predictive.

    - modele sans tete : les cles `predictive_head.*` du checkpoint sont ignorees ;
    - modele avec tete : les cles de tete absentes ou de shape incompatible sont
      laissees a leur initialisation aleatoire, tout le reste doit correspondre.
    """

    if model.predictive_head is None:
        model.load_state_dict(state_dict)
        return
    current = model.state_dict()
    filtered = {}
    dropped = []
    for key, value in state_dict.items():
        if key.startswith("predictive_head."):
            target = current.get(key)
            if target is None or tuple(target.shape) != tuple(value.shape):
                dropped.append(key)
                continue
        filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    missing = [key for key in missing if not key.startswith("predictive_head.")]
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint incompatible : cles manquantes={missing}, inattendues={unexpected}"
        )
    if dropped:
        print(f"tete predictive reinitialisee ({len(dropped)} cles ignorees)", flush=True)


def train(cfg: TrainConfig, env_cfg: EnvConfig) -> pathlib.Path:
    out = pathlib.Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.predictive_head and not env_cfg.predictive_head:
        # Le flag env documente l'instrumentation des rollouts (prix, TVL,
        # bin_step). On le force pour garder config/checkpoint coherents.
        env_cfg = replace(env_cfg, predictive_head=True)
    (out / "config.json").write_text(json.dumps({"train": asdict(cfg), "env": asdict(env_cfg)}, indent=2))
    device = device_of()
    n_features = feature_dim(env_cfg)
    head_sizes = action_head_sizes(env_cfg)
    predictive_config = (
        predictive_config_from_train(cfg, env_cfg.minutes_per_decision) if cfg.predictive_head else None
    )
    if predictive_config is not None:
        max_horizon = max(
            predictive_config.volume_horizons
            + predictive_config.volatility_horizons
            + (predictive_config.fee_horizon, predictive_config.crash_horizon)
        )
        if max_horizon > env_cfg.decisions:
            raise ValueError(
                f"horizon predictif {max_horizon} > decisions {env_cfg.decisions} : "
                "reduire les horizons ou augmenter --decisions"
            )
    print(f"device={device} envs={cfg.n_envs} workers={cfg.n_workers} features={n_features}", flush=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = LPTransformer(
        n_features,
        max_len=env_cfg.decisions + 1,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ff_dim=cfg.ff_dim,
        head_sizes=head_sizes,
        predictive_config=predictive_config,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    if cfg.init_checkpoint:
        checkpoint = torch.load(cfg.init_checkpoint, map_location=device)
        _load_init_state(model, checkpoint["model"])
        print(f"initialise depuis {cfg.init_checkpoint}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    if cfg.env_kind == "hard" and not cfg.dataset_path:
        raise ValueError("dataset_path requis pour env_kind='hard'")
    if cfg.n_workers > 1:
        vec = VecEnv(
            env_cfg, cfg.n_envs, cfg.n_workers,
            env_kind=cfg.env_kind, dataset_path=cfg.dataset_path,
            max_fee_rate=cfg.max_fee_rate, min_tvl_usd=cfg.min_tvl_usd, min_volume_24h=cfg.min_volume_24h,
        )
    else:
        vec = LocalVecEnv(
            env_cfg, cfg.n_envs,
            env_kind=cfg.env_kind, dataset_path=cfg.dataset_path,
            max_fee_rate=cfg.max_fee_rate, min_tvl_usd=cfg.min_tvl_usd, min_volume_24h=cfg.min_volume_24h,
        )
    log_path = out / "log.jsonl"
    status_path = out / "status.json"
    wall_start = time.time()
    best_hedged = float("-inf")
    best_pnl_median = float("-inf")
    best_net_median = float("-inf")
    last_record: dict | None = None

    def write_status(iteration: int, record: dict | None = None, running: bool = True, error: str | None = None) -> None:
        elapsed = time.time() - wall_start
        average = elapsed / max(iteration, 1)
        status = {
            "iteration": iteration,
            "iterations": cfg.iterations,
            "running": running,
            "error": error,
            "started_at": wall_start,
            "updated_at": time.time(),
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(average * max(cfg.iterations - iteration, 0), 1) if running else 0.0,
            "device": str(device),
            "n_envs": cfg.n_envs,
            "n_workers": cfg.n_workers,
            "n_features": n_features,
            "features_v2": env_cfg.features_v2,
            "widths_v2": env_cfg.widths_v2,
            "execution_model": env_cfg.execution_model,
            "predictive_head": cfg.predictive_head,
            "predictive_coef": cfg.predictive_coef if cfg.predictive_head else None,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "params": param_count,
            "reward_mode": env_cfg.reward_mode,
            "best_hedged_return": round(best_hedged, 4) if best_hedged != float("-inf") else None,
            "best_pnl_pct_median": round(best_pnl_median, 4) if best_pnl_median != float("-inf") else None,
            "best_net_pct_median": round(best_net_median, 4) if best_net_median != float("-inf") else None,
            "last": record,
            "checkpoint": str(out / "latest.pt"),
        }
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(status, indent=2))
        temp.replace(status_path)

    write_status(0)
    crashed = False
    try:
        for iteration in range(1, cfg.iterations + 1):
            started = time.time()
            seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=cfg.n_envs)]
            data = collect_rollouts(
                vec, model, env_cfg.decisions, seeds, device,
                per_token_limit=cfg.per_token_limit, reward_clip=cfg.reward_clip,
                predictive_config=predictive_config,
            )
            scaled = data["rewards"] * cfg.reward_scale
            adv, returns = advantages(scaled, data["values"], cfg.gamma, cfg.gae_lambda)
            data["adv"] = adv.astype(np.float32)
            data["returns"] = returns.astype(np.float32)
            update = ppo_update(model, optimizer, data, cfg, device)
            hedged_return = data["rewards"].sum(axis=1)
            horizon = data["rewards"].shape[1]
            hit = data["breakeven_hit"]
            record = {
                "iteration": iteration,
                "reward_mode": env_cfg.reward_mode,
                "features_v2": env_cfg.features_v2,
                "widths_v2": env_cfg.widths_v2,
                "execution_model": env_cfg.execution_model,
                "predictive_head": cfg.predictive_head,
                "predictive_coef": cfg.predictive_coef if cfg.predictive_head else None,
                "hedged_return_mean": round(float(hedged_return.mean()), 4),
                "pnl_pct_mean": round(float(100 * data["final_D"].mean()), 4),
                "pnl_pct_median": round(float(100 * np.median(data["final_D"])), 4),
                "net_pct_mean": round(float(data["final_net"].mean()), 4),
                "net_pct_median": round(float(np.median(data["final_net"])), 4),
                "fees_pct_mean": round(float(data["final_fees"].mean()), 4),
                "costs_pct_mean": round(float(data["final_costs"].mean()), 4),
                "il_pct_mean": round(float(data["final_il"].mean()), 4),
                "max_drawdown_pct_mean": round(float(data["max_drawdown"].mean()), 4),
                "negative_step_frac_mean": round(float((data["negative_steps"] / max(horizon, 1)).mean()), 4),
                "gated_frac_mean": round(float((data["gated_steps"] / max(horizon, 1)).mean()), 4),
                "breakeven_hit_rate": round(float(hit.mean()), 4) if hit.size else 0.0,
                "time_to_breakeven_mean": (
                    round(float(data["time_to_breakeven"][hit].mean()), 2) if bool(hit.any()) else None
                ),
                "repositions_mean": round(float(data["repositions"].mean()), 2),
                "per_token": data.get("per_token", {}),
                "seconds": round(time.time() - started, 2),
                **{key: _round_stat(value) for key, value in update.items()},
                **{
                    key: _round_stat(value)
                    for key, value in data.get("predictive_stats", {}).items()
                },
            }
            with log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            best_hedged = max(best_hedged, float(record["hedged_return_mean"]))
            best_pnl_median = max(best_pnl_median, float(record["pnl_pct_median"]))
            best_net_median = max(best_net_median, float(record["net_pct_median"]))
            last_record = record
            write_status(iteration, record)
            print(json.dumps(record), flush=True)
            if iteration % cfg.checkpoint_every == 0 or iteration == cfg.iterations:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "train": asdict(cfg),
                        "env": asdict(env_cfg),
                        "n_features": n_features,
                        "action_head_sizes": list(head_sizes),
                        "features_v2": env_cfg.features_v2,
                        "widths_v2": env_cfg.widths_v2,
                        "execution_model": env_cfg.execution_model,
                        "predictive_head": predictive_config is not None,
                        "predictive_config": asdict(predictive_config) if predictive_config is not None else None,
                    },
                    out / "latest.pt",
                )
    except Exception as error:
        crashed = True
        write_status(iteration if "iteration" in locals() else 0, last_record, running=False, error=repr(error))
        raise
    finally:
        vec.close()
        if not crashed:
            write_status(cfg.iterations if "iteration" in locals() else 0, last_record, running=False)
    return out / "latest.pt"
