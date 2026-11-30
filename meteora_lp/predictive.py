"""Tete auxiliaire de prevision pour la politique LP.

Le modele coeur :class:`meteora_lp.model.LPTransformer` est causal : a la decision
``t`` il ne voit que les features ``<= t``. Cette tete auxiliaire est entrainee a
part, avec la meme contrainte de causalite, a predire des cibles futures utiles au
choix de liquidite :

- volume futur sur 5 / 15 / 60 minutes (1 / 3 / 12 decisions de 5 min) ;
- volatilite realisee future sur les memes horizons ;
- fee yield futur par bin, sur une grille d'offsets autour du bin courant ;
- probabilite de crash (drawdown sur 60 minutes).

Les labels sont construits avec une decoupe stricte : les features a l'indice ``t``
n'utilisent que les bougies ``<= t``, les cibles portent sur les bougies
``t+1 .. t+h``. Les valeurs manquantes (fin de serie, NaN, volume nul) sont
representees par ``NaN`` et masquees dans les losses.

Le module ne modifie ni ``model.py`` ni ``ppo.py``. L'integration se fait via
:class:`TransformerLatentAdapter` (extrait le latent causal d'un transformer
existant) et :class:`PredictiveModule`.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from meteora_lp.env import ACTION_HEAD_SIZES, FEATURE_NAMES, N_FEATURES

SOL_PRICE_USD = 71.9
MINUTES_PER_DECISION = 5
ACTION_HEAD_NAMES = ("type", "width", "side", "shape")
#: Noms des 35 entrees attendues par le transformer, dans l'ordre de ``env``.
PREDICTIVE_FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_NAMES) + tuple(
    f"last_{name}_{index}"
    for name, size in zip(ACTION_HEAD_NAMES, ACTION_HEAD_SIZES)
    for index in range(size)
)
DEFAULT_VOLUME_HORIZONS: tuple[int, ...] = (1, 3, 12)
DEFAULT_VOLATILITY_HORIZONS: tuple[int, ...] = (1, 3, 12)
DEFAULT_FEE_OFFSETS: tuple[int, ...] = tuple(range(-6, 7))
DEFAULT_FEE_HORIZON = 12
DEFAULT_CRASH_HORIZON = 12
DEFAULT_CRASH_DRAWDOWN = 0.05
CHECKPOINT_FORMAT_VERSION = 1

#: Prix moyen suppose d'un swap pour le proxy de nombre de swaps des features.
ASSUMED_TRADE_USD = 500.0
#: Priorite de transaction neutre (log10(2e5 micro-lamports)/3 - 1).
NEUTRAL_PRIORITY_FEATURE = 0.75
#: Fee yield maximal conserve dans les labels (100 % du capital sur l'horizon).
MAX_FEE_YIELD_BPS = 1e4


@dataclass(frozen=True)
class PredictiveConfig:
    """Horizons, grille de bins et hyperparametres de la tete predictive.

    Tous les horizons sont exprimes en decisions (par defaut 5 minutes). Les
    offsets de bins sont relatifs au bin actif au moment de la decision.
    """

    volume_horizons: tuple[int, ...] = DEFAULT_VOLUME_HORIZONS
    volatility_horizons: tuple[int, ...] = DEFAULT_VOLATILITY_HORIZONS
    fee_horizon: int = DEFAULT_FEE_HORIZON
    fee_offsets: tuple[int, ...] = DEFAULT_FEE_OFFSETS
    crash_horizon: int = DEFAULT_CRASH_HORIZON
    crash_drawdown: float = DEFAULT_CRASH_DRAWDOWN
    crash_use_low: bool = True
    minutes_per_decision: int = MINUTES_PER_DECISION
    hidden: int = 128
    dropout: float = 0.0
    huber_delta: float = 1.0
    volume_weight: float = 1.0
    volatility_weight: float = 0.5
    fee_weight: float = 0.5
    crash_weight: float = 0.2
    min_liquidity_share: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("volume_horizons", "volatility_horizons", "fee_offsets"):
            values = tuple(int(value) for value in getattr(self, name))
            if not values:
                raise ValueError(f"{name} ne peut pas etre vide")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} contient des doublons")
            object.__setattr__(self, name, values)
        if tuple(sorted(self.fee_offsets)) != self.fee_offsets:
            raise ValueError("fee_offsets doit etre strictement croissant")
        for name in ("fee_horizon", "crash_horizon", "minutes_per_decision", "hidden"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} doit etre positif")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "crash_use_low", bool(self.crash_use_low))
        for name in (
            "crash_drawdown",
            "dropout",
            "huber_delta",
            "volume_weight",
            "volatility_weight",
            "fee_weight",
            "crash_weight",
            "min_liquidity_share",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))
        if any(horizon <= 0 for horizon in self.volume_horizons + self.volatility_horizons):
            raise ValueError("les horizons doivent etre positifs")
        if not 0.0 < float(self.crash_drawdown) < 1.0:
            raise ValueError("crash_drawdown doit etre dans (0, 1)")
        if float(self.huber_delta) <= 0.0:
            raise ValueError("huber_delta doit etre positif")
        for name in (
            "volume_weight",
            "volatility_weight",
            "fee_weight",
            "crash_weight",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} doit etre >= 0")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout doit etre dans [0, 1)")
        if float(self.min_liquidity_share) <= 0.0:
            raise ValueError("min_liquidity_share doit etre positif")

    @property
    def n_volume_targets(self) -> int:
        return len(self.volume_horizons)

    @property
    def n_volatility_targets(self) -> int:
        return len(self.volatility_horizons)

    @property
    def n_fee_bins(self) -> int:
        return len(self.fee_offsets)


@dataclass
class PredictiveTargets:
    """Cibles supervisees, alignees sur les positions ``[B, L]`` du transformer.

    Shapes :
      - ``volume`` : ``[B, L, n_volume_targets]``, ``log1p(100 * volume_sol / tvl_sol)`` ;
      - ``volatility`` : ``[B, L, n_volatility_targets]``, ``log1p(100 * sigma)`` ;
      - ``fee_yield`` : ``[B, L, n_fee_bins]``, ``log1p(fee_yield_bps)`` ;
      - ``crash`` : ``[B, L]``, 0/1.
    Les valeurs manquantes sont ``NaN`` et doivent etre masquees.
    """

    volume: torch.Tensor
    volatility: torch.Tensor
    fee_yield: torch.Tensor
    crash: torch.Tensor


@dataclass
class PredictiveMasks:
    """Masques booleens optionnels ; ``True`` = cible valide.

    ``valid`` de shape ``[B, L]`` s'applique a toutes les familles (par exemple
    les positions de padding d'un batch). Les masques specifiques ont la shape
    de leur cible.
    """

    volume: torch.Tensor | None = None
    volatility: torch.Tensor | None = None
    fee_yield: torch.Tensor | None = None
    crash: torch.Tensor | None = None
    valid: torch.Tensor | None = None


@dataclass
class PredictiveOutputs:
    """Sorties brutes de la tete (avant denormalisation)."""

    volume: torch.Tensor
    volatility: torch.Tensor
    fee_yield: torch.Tensor
    crash_logit: torch.Tensor

    def crash_prob(self) -> torch.Tensor:
        """Probabilite de crash, shape ``[B, L]``."""

        return torch.sigmoid(self.crash_logit)


@dataclass
class ForwardLabels:
    """Labels numpy construits pour une serie de bougies.

    Les arrays ont la shape ``[L, ...]``. La derniere ligne est partiellement
    ``NaN`` car le futur de l'horizon n'est pas encore connu.
    """

    volume: np.ndarray
    volatility: np.ndarray
    fee_yield: np.ndarray
    crash: np.ndarray
    volume_horizons: tuple[int, ...]
    volatility_horizons: tuple[int, ...]
    fee_offsets: tuple[int, ...]
    minutes_per_decision: int

    def __len__(self) -> int:
        return int(self.crash.shape[0])

    def masks(self) -> "ForwardLabelMasks":
        """Masques numpy derives des NaN (``True`` = label disponible)."""

        return ForwardLabelMasks(
            volume=np.isfinite(self.volume),
            volatility=np.isfinite(self.volatility),
            fee_yield=np.isfinite(self.fee_yield),
            crash=np.isfinite(self.crash),
        )

    def to_torch(self, device: torch.device | str = "cpu") -> tuple[PredictiveTargets, PredictiveMasks]:
        """Convertit labels et masques en tenseurs sur ``device``."""

        masks = self.masks()
        targets = PredictiveTargets(
            volume=torch.as_tensor(self.volume, dtype=torch.float32, device=device),
            volatility=torch.as_tensor(self.volatility, dtype=torch.float32, device=device),
            fee_yield=torch.as_tensor(self.fee_yield, dtype=torch.float32, device=device),
            crash=torch.as_tensor(self.crash, dtype=torch.float32, device=device),
        )
        torch_masks = PredictiveMasks(
            volume=torch.as_tensor(masks.volume, device=device),
            volatility=torch.as_tensor(masks.volatility, device=device),
            fee_yield=torch.as_tensor(masks.fee_yield, device=device),
            crash=torch.as_tensor(masks.crash, device=device),
        )
        return targets, torch_masks


@dataclass
class ForwardLabelMasks:
    """Masques numpy pour :class:`ForwardLabels`."""

    volume: np.ndarray
    volatility: np.ndarray
    fee_yield: np.ndarray
    crash: np.ndarray


def _as_1d_float(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} doit etre 1-D, shape recue {array.shape}")
    return array


def _positive_or_nan(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values) & (values > 0.0), values, np.nan)


def _forward_windows(values: np.ndarray, horizon: int) -> np.ndarray:
    """Fenetres ``values[t+1 : t+horizon+1]`` pour ``t = 0 .. L-1``, shape ``[L, h]``.

    Les dernieres lignes sont completees par des ``NaN`` (futur indisponible).
    """

    padded = np.concatenate(
        [values, np.full(horizon, np.nan, dtype=np.float64)]
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, horizon + 1)
    return windows[:, 1:]


def _window_sum(values: np.ndarray, horizon: int) -> np.ndarray:
    return np.sum(_forward_windows(values, horizon), axis=1)


def forward_labels(
    close: Sequence[float] | np.ndarray,
    volume: Sequence[float] | np.ndarray,
    *,
    bin_step: float,
    fee_rate: float,
    tvl_sol: float,
    high: Sequence[float] | np.ndarray | None = None,
    low: Sequence[float] | np.ndarray | None = None,
    liquidity: Sequence[float] | np.ndarray | None = None,
    config: PredictiveConfig | None = None,
) -> ForwardLabels:
    """Construit les labels futurs a partir d'une serie de bougies 5 minutes.

    Parametres
    ----------
    close, volume:
        Prix de cloture et volume de chaque bougie, en SOL (meme longueur).
    bin_step:
        Pas de bin en points de base (100 = 1 %).
    fee_rate:
        Taux de frais du pool (fraction, 0.02 = 2 %).
    tvl_sol:
        TVL du pool en SOL, utilisee pour normaliser le volume futur.
    high, low:
        Extremes de la bougie. Si absents, on utilise le segment
        ``close[t-1] -> close[t]`` pour estimer la plage traversee.
    liquidity:
        Liquidite relative de chaque offset de la grille ``fee_offsets``. Si
        absent, la liquidite est supposee uniforme. Sert a convertir la part de
        volume en fee yield par bin.
    config:
        Configuration des horizons et de la grille de bins.

    Notes
    -----
    - Volume : ``log1p(100 * sum_{i=t+1}^{t+h} volume_i / tvl_sol)``.
    - Volatilite : ``log1p(100 * sqrt(sum r_i^2))``, ``r_i = log(c_i / c_{i-1})``.
    - Fee yield : part du volume futur traversant chaque bin de la grille,
      divisee par la part de liquidite du bin, en points de base :
      ``1e4 * fee_rate * volume_share_k / liquidity_share_k``.
    - Crash : vaut 1 si le prix futur touche un drawdown de
      ``config.crash_drawdown`` sur ``config.crash_horizon`` decisions.
    - Toute cible dont une donnee d'entree est manquante est ``NaN``.
    """

    cfg = config or PredictiveConfig()
    close_array = _as_1d_float(close, "close")
    volume_array = _as_1d_float(volume, "volume")
    if close_array.shape != volume_array.shape:
        raise ValueError("close et volume doivent avoir la meme longueur")
    if close_array.size == 0:
        raise ValueError("serie vide")
    if not np.isfinite(bin_step) or bin_step <= 0.0:
        raise ValueError("bin_step doit etre positif")
    if not np.isfinite(fee_rate) or fee_rate < 0.0:
        raise ValueError("fee_rate doit etre >= 0")
    if not np.isfinite(tvl_sol) or tvl_sol <= 0.0:
        raise ValueError("tvl_sol doit etre positif")

    n = close_array.size
    valid_close = np.isfinite(close_array) & (close_array > 0.0)
    valid_volume = np.isfinite(volume_array) & (volume_array >= 0.0)
    close_safe = np.where(valid_close, close_array, np.nan)
    volume_safe = np.where(valid_volume, volume_array, np.nan)
    log_close = np.log(np.where(valid_close, close_array, 1.0))
    log_close[~valid_close] = np.nan

    returns = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        returns[1:] = log_close[1:] - log_close[:-1]

    # --- Volume futur -----------------------------------------------------
    volume_labels = np.full((n, cfg.n_volume_targets), np.nan, dtype=np.float64)
    for index, horizon in enumerate(cfg.volume_horizons):
        future_volume = _window_sum(volume_safe, horizon)
        ratio = 100.0 * future_volume / float(tvl_sol)
        label = np.log1p(np.clip(ratio, 0.0, 1e4))
        label[~np.isfinite(ratio)] = np.nan
        volume_labels[:, index] = label

    # --- Volatilite future ------------------------------------------------
    squared_returns = returns * returns
    volatility_labels = np.full((n, cfg.n_volatility_targets), np.nan, dtype=np.float64)
    for index, horizon in enumerate(cfg.volatility_horizons):
        variance = _window_sum(squared_returns, horizon)
        sigma = np.sqrt(variance)
        percent = 100.0 * sigma
        label = np.log1p(np.clip(percent, 0.0, 1e4))
        label[~np.isfinite(percent)] = np.nan
        volatility_labels[:, index] = label

    # --- Plage traversee par chaque bougie --------------------------------
    if high is None and low is None:
        previous_close = np.concatenate([close_safe[:1], close_safe[:-1]])
        bar_low = np.fmin(previous_close, close_safe)
        bar_high = np.fmax(previous_close, close_safe)
    else:
        if high is None or low is None:
            raise ValueError("high et low doivent etre fournis ensemble")
        high_array = _as_1d_float(high, "high")
        low_array = _as_1d_float(low, "low")
        if high_array.shape != close_array.shape or low_array.shape != close_array.shape:
            raise ValueError("high/low doivent avoir la meme longueur que close")
        bar_low = np.where(np.isfinite(low_array) & (low_array > 0.0), low_array, close_safe)
        bar_high = np.where(np.isfinite(high_array) & (high_array > 0.0), high_array, close_safe)
        bar_low = np.fmin(bar_low, close_safe)
        bar_high = np.fmax(bar_high, close_safe)
    bar_low = _positive_or_nan(bar_low)
    bar_high = _positive_or_nan(bar_high)

    # --- Fee yield futur par bin ------------------------------------------
    horizon = cfg.fee_horizon
    log_low = np.log(np.where(np.isfinite(bar_low), bar_low, 1.0))
    log_low[~np.isfinite(bar_low)] = np.nan
    log_high = np.log(np.where(np.isfinite(bar_high), bar_high, 1.0))
    log_high[~np.isfinite(bar_high)] = np.nan

    low_windows = _forward_windows(log_low, horizon)
    high_windows = _forward_windows(log_high, horizon)
    volume_windows = _forward_windows(volume_safe, horizon)
    base = log_close[:, None]
    step = math.log1p(float(bin_step) / 1e4)
    bin_low = np.floor((low_windows - base) / step)
    bin_high = np.ceil((high_windows - base) / step)
    bin_high = np.maximum(bin_high, bin_low)
    span = bin_high - bin_low + 1.0
    span = np.where(np.isfinite(span) & (span > 0.0), span, np.nan)

    offsets = np.asarray(cfg.fee_offsets, dtype=np.float64)[None, None, :]
    overlap_low = np.maximum(bin_low[..., None], offsets)
    overlap_high = np.minimum(bin_high[..., None], offsets)
    overlap = np.clip(overlap_high - overlap_low + 1.0, 0.0, None)
    overlap = overlap / span[..., None]
    weighted = overlap * volume_windows[..., None]
    volume_per_bin = np.sum(weighted, axis=1)
    total_volume = np.sum(volume_windows, axis=1)

    if liquidity is None:
        liquidity_share = np.full(cfg.n_fee_bins, 1.0 / cfg.n_fee_bins, dtype=np.float64)
    else:
        liquidity_array = _as_1d_float(liquidity, "liquidity")
        if liquidity_array.shape != (cfg.n_fee_bins,):
            raise ValueError(
                f"liquidity doit avoir la shape ({cfg.n_fee_bins},), "
                f"recue {liquidity_array.shape}"
            )
        liquidity_array = np.where(
            np.isfinite(liquidity_array) & (liquidity_array > 0.0),
            liquidity_array,
            0.0,
        )
        total_liquidity = float(liquidity_array.sum())
        if total_liquidity <= 0.0:
            raise ValueError("liquidity doit contenir au moins une valeur positive")
        liquidity_share = np.maximum(
            liquidity_array / total_liquidity, float(cfg.min_liquidity_share)
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        volume_share = volume_per_bin / total_volume[:, None]
        fee_yield_bps = 1e4 * float(fee_rate) * volume_share / liquidity_share[None, :]
    fee_yield_bps = np.clip(fee_yield_bps, 0.0, MAX_FEE_YIELD_BPS)
    fee_yield_bps[~np.isfinite(volume_share)] = np.nan
    fee_yield_bps[~(total_volume > 0.0)] = np.nan
    fee_labels = np.log1p(fee_yield_bps)

    # --- Crash -------------------------------------------------------------
    crash_reference = bar_low if cfg.crash_use_low else close_safe
    crash_windows = _forward_windows(crash_reference, cfg.crash_horizon)
    with np.errstate(invalid="ignore"):
        minimum_future = np.min(crash_windows, axis=1)
        drawdown = 1.0 - minimum_future / close_safe
    crash_labels = (drawdown >= float(cfg.crash_drawdown)).astype(np.float64)
    crash_labels[~np.isfinite(drawdown)] = np.nan

    return ForwardLabels(
        volume=volume_labels.astype(np.float32),
        volatility=volatility_labels.astype(np.float32),
        fee_yield=fee_labels.astype(np.float32),
        crash=crash_labels.astype(np.float32),
        volume_horizons=cfg.volume_horizons,
        volatility_horizons=cfg.volatility_horizons,
        fee_offsets=cfg.fee_offsets,
        minutes_per_decision=cfg.minutes_per_decision,
    )


def _extract_ohlcv(bars: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, ...]:
    """Extrait close/high/low/volume (USD) d'une liste de bougies, NaN si absent."""

    n = len(bars)
    close = np.full(n, np.nan, dtype=np.float64)
    high = np.full(n, np.nan, dtype=np.float64)
    low = np.full(n, np.nan, dtype=np.float64)
    volume = np.full(n, np.nan, dtype=np.float64)
    for index, bar in enumerate(bars):
        for key, target in (
            ("close", close),
            ("high", high),
            ("low", low),
            ("volume", volume),
        ):
            value = bar.get(key, np.nan) if isinstance(bar, Mapping) else np.nan
            try:
                target[index] = float(value)
            except (TypeError, ValueError):
                target[index] = np.nan
    return close, high, low, volume


def build_labels_from_bars(
    bars: Sequence[Mapping[str, Any]],
    *,
    bin_step: float,
    fee_rate: float,
    tvl_sol: float,
    sol_price_usd: float = SOL_PRICE_USD,
    liquidity: Sequence[float] | np.ndarray | None = None,
    config: PredictiveConfig | None = None,
) -> ForwardLabels:
    """Construit les labels depuis des bougies OHLCV (volume en USD)."""

    if not np.isfinite(sol_price_usd) or sol_price_usd <= 0.0:
        raise ValueError("sol_price_usd doit etre positif")
    close, high, low, volume = _extract_ohlcv(bars)
    volume_sol = volume / float(sol_price_usd)
    return forward_labels(
        close,
        volume_sol,
        bin_step=bin_step,
        fee_rate=fee_rate,
        tvl_sol=tvl_sol,
        high=high,
        low=low,
        liquidity=liquidity,
        config=config,
    )


def build_features_from_bars(
    bars: Sequence[Mapping[str, Any]],
    *,
    bin_step: float,
    fee_rate: float,
    tvl_sol: float,
    capital_sol: float = 20.0,
    sol_price_usd: float = SOL_PRICE_USD,
    assumed_trade_usd: float = ASSUMED_TRADE_USD,
) -> np.ndarray:
    """Construit des features compatibles avec ``env.N_FEATURES`` depuis des bougies.

    Les features de marche (rendement, volatilites EWMA, debit, frais, bin step)
    sont calculees ; les champs lies a une position ouverte et l'action
    precedente sont neutres (pas de position). Les NaN sont remplaces par 0 et
    les valeurs sont bornees a ``[-10, 10]``.
    """

    if not np.isfinite(tvl_sol) or tvl_sol <= 0.0:
        raise ValueError("tvl_sol doit etre positif")
    if not np.isfinite(sol_price_usd) or sol_price_usd <= 0.0:
        raise ValueError("sol_price_usd doit etre positif")
    close, _, _, volume = _extract_ohlcv(bars)
    valid = np.isfinite(close) & (close > 0.0)
    close_safe = np.where(valid, close, np.nan)
    volume_sol = volume / float(sol_price_usd)
    volume_sol = np.where(np.isfinite(volume_sol) & (volume_sol >= 0.0), volume_sol, 0.0)

    alpha_fast = 0.5 ** (1.0 / 6.0)
    alpha_slow = 0.5 ** (1.0 / 48.0)
    vol_fast_var = 0.0
    vol_slow_var = 0.0
    previous_log = None
    features = np.zeros((len(bars), N_FEATURES), dtype=np.float64)
    for index in range(len(bars)):
        price = close_safe[index]
        if np.isfinite(price):
            log_price = math.log(float(price))
            ret = 0.0 if previous_log is None else log_price - previous_log
            previous_log = log_price
        else:
            ret = 0.0
        vol_fast_var = alpha_fast * vol_fast_var + (1.0 - alpha_fast) * ret * ret
        vol_slow_var = alpha_slow * vol_slow_var + (1.0 - alpha_slow) * ret * ret
        vol_fast = math.sqrt(max(vol_fast_var, 0.0))
        vol_slow = math.sqrt(max(vol_slow_var, 0.0))
        volume_usd = volume_sol[index] * float(sol_price_usd)
        features[index, 0] = abs(ret) * 100.0 / 3.0
        features[index, 1] = vol_fast * 100.0 / 3.0
        features[index, 2] = vol_slow * 100.0 / 3.0
        features[index, 3] = math.log1p(volume_sol[index] / float(tvl_sol) * 100.0) / 2.0
        features[index, 4] = math.log1p(volume_usd / float(assumed_trade_usd)) / 2.0
        features[index, 5] = float(fee_rate) * 100.0
        features[index, 6] = NEUTRAL_PRIORITY_FEATURE
        features[index, 7] = float(bin_step) / 100.0
        features[index, 8] = math.log10(max(float(capital_sol), 1e-6))
        # in_range, has_position, dist_low, dist_high, width_pct restent a 0.
        features[index, 14] = min(index, 48) / 48.0
        # frac_position, frac_token, unclaimed_fee, fees_interval restent a 0.
        # Action precedente neutre = etat initial de l'env (keep, 0.02, 0, spot).
        offset = len(FEATURE_NAMES)
        for size in ACTION_HEAD_SIZES:
            features[index, offset] = 1.0
            offset += size
    features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(features, -10.0, 10.0).astype(np.float32)


def _config_from_dict(payload: Mapping[str, Any]) -> PredictiveConfig:
    allowed = {
        "volume_horizons",
        "volatility_horizons",
        "fee_horizon",
        "fee_offsets",
        "crash_horizon",
        "crash_drawdown",
        "crash_use_low",
        "minutes_per_decision",
        "hidden",
        "dropout",
        "huber_delta",
        "volume_weight",
        "volatility_weight",
        "fee_weight",
        "crash_weight",
        "min_liquidity_share",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"champs de configuration inconnus: {sorted(unknown)}")
    return PredictiveConfig(**dict(payload))


class PredictiveHead(nn.Module):
    """Tete auxiliaire : latent/features ``[B, L, D]`` -> cibles futures.

    Un tronc MLP partage alimente quatre tetes lineaires (volume, volatilite,
    fee yield par bin, logit de crash). Les entrees non finies sont remplacees
    par 0 pour garantir des sorties finies ; le masquage des cibles manquantes
    se fait dans :func:`predictive_loss`.
    """

    def __init__(
        self,
        input_dim: int,
        config: PredictiveConfig | None = None,
        *,
        extra_dim: int = 0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim doit etre positif")
        if extra_dim < 0:
            raise ValueError("extra_dim doit etre >= 0")
        self.config = config or PredictiveConfig()
        self.input_dim = int(input_dim)
        self.extra_dim = int(extra_dim)
        total_dim = self.input_dim + self.extra_dim
        hidden = self.config.hidden
        self.norm = nn.LayerNorm(total_dim)
        self.trunk = nn.Sequential(
            nn.Linear(total_dim, hidden),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.volume_head = nn.Linear(hidden, self.config.n_volume_targets)
        self.volatility_head = nn.Linear(hidden, self.config.n_volatility_targets)
        self.fee_yield_head = nn.Linear(hidden, self.config.n_fee_bins)
        self.crash_head = nn.Linear(hidden, 1)
        for head in (self.volume_head, self.volatility_head, self.fee_yield_head, self.crash_head):
            nn.init.zeros_(head.bias)
            nn.init.normal_(head.weight, std=0.01)

    def forward(self, latent: torch.Tensor, extra: torch.Tensor | None = None) -> PredictiveOutputs:
        """Predit les cibles pour chaque position ; shapes conservees sur ``L``."""

        if latent.ndim != 3:
            raise ValueError(f"latent doit etre [B, L, D], recu {tuple(latent.shape)}")
        latent = torch.nan_to_num(latent, nan=0.0, posinf=0.0, neginf=0.0)
        if self.extra_dim:
            if extra is None:
                raise ValueError("extra est requis quand extra_dim > 0")
            if extra.shape[:-1] != latent.shape[:-1] or extra.shape[-1] != self.extra_dim:
                raise ValueError(
                    f"extra doit etre {tuple(latent.shape[:-1]) + (self.extra_dim,)}, "
                    f"recu {tuple(extra.shape)}"
                )
            extra = torch.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)
            latent = torch.cat([latent, extra], dim=-1)
        hidden = self.trunk(self.norm(latent))
        return PredictiveOutputs(
            volume=self.volume_head(hidden),
            volatility=self.volatility_head(hidden),
            fee_yield=self.fee_yield_head(hidden),
            crash_logit=self.crash_head(hidden).squeeze(-1),
        )


class TransformerLatentAdapter(nn.Module):
    """Extrait le latent causal d'un ``LPTransformer`` sans modifier son code.

    Reproduit la passe avant jusqu'a ``norm`` (in_proj + position + encoder
    causal). Le transformer est fige par defaut et n'est pas enregistre dans le
    ``state_dict`` de l'adaptateur (pas de duplication de poids).
    """

    def __init__(self, model: nn.Module, *, freeze: bool = True) -> None:
        super().__init__()
        if not all(hasattr(model, name) for name in ("in_proj", "pos", "encoder", "norm", "causal_mask")):
            raise TypeError("modele incompatible avec TransformerLatentAdapter")
        self._model_ref = [model]
        self.freeze = bool(freeze)
        if self.freeze:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            model.eval()

    @property
    def model(self) -> nn.Module:
        return self._model_ref[0]

    def train(self, mode: bool = True) -> "TransformerLatentAdapter":
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        if seq.ndim != 3:
            raise ValueError(f"seq doit etre [B, L, F], recu {tuple(seq.shape)}")
        model = self.model
        length = int(seq.size(1))
        if length > int(model.pos.size(1)):
            raise ValueError(
                f"sequence de {length} > max_len {int(model.pos.size(1))}"
            )

        def run() -> torch.Tensor:
            hidden = model.in_proj(seq) + model.pos[:, :length]
            hidden = model.encoder(
                hidden,
                mask=model.causal_mask[:length, :length],
                is_causal=True,
            )
            return model.norm(hidden)

        if self.freeze:
            with torch.no_grad():
                return run()
        return run()


class PredictiveModule(nn.Module):
    """Transformer gele + tete predictive, utilisable tel quel dans ``ppo.py``."""

    def __init__(
        self,
        model: nn.Module,
        config: PredictiveConfig | None = None,
        *,
        extra_dim: int = 0,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or PredictiveConfig()
        self.adapter = TransformerLatentAdapter(model, freeze=freeze)
        d_model = int(model.in_proj.out_features)
        self.head = PredictiveHead(d_model, self.config, extra_dim=extra_dim)
        # Remplis par :func:`attach_predictive_head` avec le scaler du checkpoint.
        self.scaler: TargetScaler | None = None
        self.checkpoint_metadata: dict[str, Any] = {}

    def forward(self, seq: torch.Tensor, extra: torch.Tensor | None = None) -> PredictiveOutputs:
        return self.head(self.adapter(seq), extra)


def _expand_mask(mask: torch.Tensor, ndim: int) -> torch.Tensor:
    while mask.ndim < ndim:
        mask = mask.unsqueeze(-1)
    return mask


def masked_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Huber (smooth L1) moyenne sur les elements valides uniquement.

    Une cible ``NaN``/``inf`` est toujours ignoree. Si aucun element n'est
    valide, retourne zero en gardant le graphe (pas de NaN dans la loss).
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"shapes incompatibles: {tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    valid = torch.isfinite(target)
    if mask is not None:
        valid = valid & _expand_mask(mask.bool(), target.ndim)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[valid], target[valid], beta=delta, reduction="mean")


def masked_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE with logits moyennee sur les cibles 0/1 disponibles."""

    if logits.shape != target.shape:
        raise ValueError(
            f"shapes incompatibles: {tuple(logits.shape)} vs {tuple(target.shape)}"
        )
    valid = torch.isfinite(target)
    if mask is not None:
        valid = valid & _expand_mask(mask.bool(), target.ndim)
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[valid], target[valid].clamp(0.0, 1.0), reduction="mean"
    )


def predictive_loss(
    outputs: PredictiveOutputs,
    targets: PredictiveTargets,
    *,
    config: PredictiveConfig | None = None,
    masks: PredictiveMasks | None = None,
    valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Loss multi-taches ponderee, avec masquage des cibles manquantes.

    Retourne ``{"loss", "volume_loss", "volatility_loss", "fee_yield_loss",
    "crash_loss"}`` (tenseurs scalaires).
    """

    cfg = config or PredictiveConfig()
    family_masks = masks or PredictiveMasks()
    valid = valid if valid is not None else family_masks.valid

    def combine(family_mask: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor | None:
        result: torch.Tensor | None = None
        if family_mask is not None:
            result = _expand_mask(family_mask.bool(), target.ndim)
        if valid is not None:
            valid_mask = _expand_mask(valid.bool(), target.ndim)
            result = valid_mask if result is None else result & valid_mask
        return result

    volume_mask = combine(family_masks.volume, targets.volume)
    volatility_mask = combine(family_masks.volatility, targets.volatility)
    fee_mask = combine(family_masks.fee_yield, targets.fee_yield)
    crash_mask = combine(family_masks.crash, targets.crash)

    volume_loss = masked_huber_loss(
        outputs.volume, targets.volume, volume_mask, delta=cfg.huber_delta
    )
    volatility_loss = masked_huber_loss(
        outputs.volatility, targets.volatility, volatility_mask, delta=cfg.huber_delta
    )
    fee_loss = masked_huber_loss(
        outputs.fee_yield, targets.fee_yield, fee_mask, delta=cfg.huber_delta
    )
    crash_loss = masked_bce_loss(outputs.crash_logit, targets.crash, crash_mask)
    total = (
        cfg.volume_weight * volume_loss
        + cfg.volatility_weight * volatility_loss
        + cfg.fee_weight * fee_loss
        + cfg.crash_weight * crash_loss
    )
    return {
        "loss": total,
        "volume_loss": volume_loss,
        "volatility_loss": volatility_loss,
        "fee_yield_loss": fee_loss,
        "crash_loss": crash_loss,
    }


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or y.size != x.size:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = float(np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2)))
    if not np.isfinite(denominator) or denominator < 1e-12:
        return float("nan")
    return float(np.sum(x_centered * y_centered) / denominator)


def roc_auc(labels: Sequence[float] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """AUC ROC via Mann-Whitney, rangs moyens pour les ex aequo.

    Retourne ``NaN`` si une seule classe est presente ou si aucune paire valide
    n'existe.
    """

    label_array = np.asarray(labels, dtype=np.float64)
    score_array = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(label_array) & np.isfinite(score_array)
    label_array = label_array[valid]
    score_array = score_array[valid]
    if label_array.size == 0:
        return float("nan")
    positive = label_array >= 0.5
    n_positive = int(positive.sum())
    n_negative = int(positive.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    order = np.argsort(score_array, kind="mergesort")
    sorted_scores = score_array[order]
    ranks = np.empty(score_array.size, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        stop = start + 1
        while stop < sorted_scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        # Rangs 1-based start+1 .. stop, moyenne = (start+1+stop)/2.
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    positive_rank_sum = float(ranks[positive].sum())
    return (positive_rank_sum - n_positive * (n_positive + 1) / 2.0) / (
        n_positive * n_negative
    )


def _mae_corr(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[float, float, int]:
    finite = np.isfinite(target) & np.isfinite(prediction)
    if mask is not None:
        finite = finite & mask.astype(bool)
    if not finite.any():
        return float("nan"), float("nan"), 0
    predicted = prediction[finite].astype(np.float64)
    actual = target[finite].astype(np.float64)
    mae = float(np.mean(np.abs(predicted - actual)))
    return mae, _pearson(predicted, actual), int(finite.sum())


def _horizon_tag(horizon: int, minutes_per_decision: int) -> str:
    return f"{int(horizon) * int(minutes_per_decision)}m"


def evaluate_predictions(
    outputs: PredictiveOutputs,
    targets: PredictiveTargets,
    *,
    config: PredictiveConfig | None = None,
    masks: PredictiveMasks | None = None,
    minutes_per_decision: int | None = None,
) -> dict[str, float]:
    """Calcule MAE, correlation et AUC sur des tenseurs deja comparables.

    Les sorties doivent etre dans le meme espace que les cibles (par exemple
    denormalisees dans les unites physiques). Les NaN sont ignores.
    """

    cfg = config or PredictiveConfig()
    minutes = int(minutes_per_decision or cfg.minutes_per_decision)
    masks = masks or PredictiveMasks()

    def numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy()

    volume_pred = numpy(outputs.volume)
    volume_true = numpy(targets.volume)
    volatility_pred = numpy(outputs.volatility)
    volatility_true = numpy(targets.volatility)
    fee_pred = numpy(outputs.fee_yield)
    fee_true = numpy(targets.fee_yield)
    crash_prob = numpy(torch.sigmoid(outputs.crash_logit))
    crash_true = numpy(targets.crash)

    volume_mask = None if masks.volume is None else numpy(masks.volume)
    volatility_mask = None if masks.volatility is None else numpy(masks.volatility)
    fee_mask = None if masks.fee_yield is None else numpy(masks.fee_yield)
    crash_mask = None if masks.crash is None else numpy(masks.crash)
    valid_mask = None if masks.valid is None else numpy(masks.valid)

    if volume_mask is not None:
        volume_mask = np.broadcast_to(volume_mask, volume_pred.shape)
    if volatility_mask is not None:
        volatility_mask = np.broadcast_to(volatility_mask, volatility_pred.shape)
    if fee_mask is not None:
        fee_mask = np.broadcast_to(fee_mask, fee_pred.shape)
    if crash_mask is not None:
        crash_mask = np.broadcast_to(crash_mask, crash_prob.shape)

    if volume_pred.shape != volume_true.shape:
        raise ValueError("shapes volume incompatibles")
    if volatility_pred.shape != volatility_true.shape:
        raise ValueError("shapes volatilite incompatibles")
    if fee_pred.shape != fee_true.shape:
        raise ValueError("shapes fee_yield incompatibles")
    if crash_prob.shape != crash_true.shape:
        raise ValueError("shapes crash incompatibles")
    if volume_pred.shape[-1] != cfg.n_volume_targets:
        raise ValueError("le nombre de cibles volume ne correspond pas a la config")
    if volatility_pred.shape[-1] != cfg.n_volatility_targets:
        raise ValueError("le nombre de cibles volatilite ne correspond pas a la config")
    if fee_pred.shape[-1] != cfg.n_fee_bins:
        raise ValueError("le nombre de bins fee_yield ne correspond pas a la config")

    metrics: dict[str, float] = {}
    for index, horizon in enumerate(cfg.volume_horizons):
        mask = volume_mask[..., index] if volume_mask is not None else None
        if valid_mask is not None:
            mask = valid_mask if mask is None else (mask & valid_mask)
        mae, corr, count = _mae_corr(
            volume_pred[..., index], volume_true[..., index], mask
        )
        tag = _horizon_tag(horizon, minutes)
        metrics[f"volume_mae_{tag}"] = mae
        metrics[f"volume_corr_{tag}"] = corr
        metrics[f"volume_n_{tag}"] = float(count)

    for index, horizon in enumerate(cfg.volatility_horizons):
        mask = volatility_mask[..., index] if volatility_mask is not None else None
        if valid_mask is not None:
            mask = valid_mask if mask is None else (mask & valid_mask)
        mae, corr, count = _mae_corr(
            volatility_pred[..., index], volatility_true[..., index], mask
        )
        tag = _horizon_tag(horizon, minutes)
        metrics[f"volatility_mae_{tag}"] = mae
        metrics[f"volatility_corr_{tag}"] = corr
        metrics[f"volatility_n_{tag}"] = float(count)

    if valid_mask is not None:
        valid_fee = np.broadcast_to(valid_mask[..., None], fee_pred.shape)
        fee_mask = valid_fee if fee_mask is None else (fee_mask & valid_fee)
    mae, corr, count = _mae_corr(fee_pred, fee_true, fee_mask)
    metrics["fee_yield_mae"] = mae
    metrics["fee_yield_corr"] = corr
    metrics["fee_yield_n"] = float(count)
    positive_mask = None if fee_mask is None else (fee_mask & (fee_true > 0.0))
    if fee_mask is None:
        positive_mask = np.isfinite(fee_true) & (fee_true > 0.0)
    _, positive_corr, positive_count = _mae_corr(fee_pred, fee_true, positive_mask)
    metrics["fee_yield_corr_positive"] = positive_corr
    metrics["fee_yield_n_positive"] = float(positive_count)
    bin_correlations = []
    for index, offset in enumerate(cfg.fee_offsets):
        mask = fee_mask[..., index] if fee_mask is not None else None
        _, bin_corr, _ = _mae_corr(fee_pred[..., index], fee_true[..., index], mask)
        metrics[f"fee_yield_corr_bin_{offset}"] = bin_corr
        if np.isfinite(bin_corr):
            bin_correlations.append(bin_corr)
    metrics["fee_yield_corr_mean_bin"] = (
        float(np.mean(bin_correlations)) if bin_correlations else float("nan")
    )

    crash_valid = np.isfinite(crash_true) & np.isfinite(crash_prob)
    if crash_mask is not None:
        crash_valid = crash_valid & crash_mask.astype(bool)
    if valid_mask is not None:
        crash_valid = crash_valid & valid_mask.astype(bool)
    labels = crash_true[crash_valid]
    probabilities = np.clip(crash_prob[crash_valid], 0.0, 1.0)
    metrics["crash_n"] = float(labels.size)
    metrics["crash_base_rate"] = float(labels.mean()) if labels.size else float("nan")
    metrics["crash_auc"] = roc_auc(labels, probabilities)
    metrics["crash_brier"] = (
        float(np.mean((probabilities - labels) ** 2)) if labels.size else float("nan")
    )
    return metrics


def _stats_1d(values: np.ndarray, min_std: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError("les labels doivent etre 1-D ou 2-D")
    mean = np.zeros(values.shape[1], dtype=np.float64)
    std = np.ones(values.shape[1], dtype=np.float64)
    finite = np.isfinite(values)
    for column in range(values.shape[1]):
        column_values = values[finite[:, column], column]
        if column_values.size == 0:
            continue
        column_mean = float(column_values.mean())
        column_std = float(column_values.std())
        mean[column] = column_mean if np.isfinite(column_mean) else 0.0
        std[column] = (
            column_std if np.isfinite(column_std) and column_std >= min_std else 1.0
        )
    return mean, std


@dataclass
class TargetScaler:
    """Standardisation par famille de cibles, calculee sur le train.

    Les labels sont deja dans un espace ``log1p`` ; le scaler centre et reduit
    cet espace. Les methodes ``denormalize_*`` reviennent dans les unites
    physiques (%, bps) via ``expm1``.
    """

    volume_mean: torch.Tensor
    volume_std: torch.Tensor
    volatility_mean: torch.Tensor
    volatility_std: torch.Tensor
    fee_yield_mean: torch.Tensor
    fee_yield_std: torch.Tensor

    @classmethod
    def fit(
        cls,
        labels: ForwardLabels,
        *,
        min_std: float = 1e-6,
    ) -> "TargetScaler":
        """Estime moyenne/ecart-type par colonne en ignorant les NaN."""

        volume_mean, volume_std = _stats_1d(labels.volume, min_std)
        volatility_mean, volatility_std = _stats_1d(labels.volatility, min_std)
        fee_mean, fee_std = _stats_1d(labels.fee_yield, min_std)
        return cls(
            volume_mean=torch.as_tensor(volume_mean, dtype=torch.float32),
            volume_std=torch.as_tensor(volume_std, dtype=torch.float32),
            volatility_mean=torch.as_tensor(volatility_mean, dtype=torch.float32),
            volatility_std=torch.as_tensor(volatility_std, dtype=torch.float32),
            fee_yield_mean=torch.as_tensor(fee_mean, dtype=torch.float32),
            fee_yield_std=torch.as_tensor(fee_std, dtype=torch.float32),
        )

    def _normalize(self, values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        mean = mean.to(device=values.device, dtype=values.dtype)
        std = std.to(device=values.device, dtype=values.dtype)
        result = (values - mean) / std
        return torch.where(torch.isfinite(values), result, values)

    def _denormalize(
        self,
        values: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        physical: bool,
    ) -> torch.Tensor:
        mean = mean.to(device=values.device, dtype=values.dtype)
        std = std.to(device=values.device, dtype=values.dtype)
        transformed = values * std + mean
        if physical:
            # Les trois familles physiques sont positives (%, bps).
            result = torch.expm1(torch.clamp(transformed, min=0.0, max=20.0))
        else:
            result = transformed
        return torch.where(torch.isfinite(values), result, values)

    def normalize(self, targets: PredictiveTargets) -> PredictiveTargets:
        """Centre/reduit les cibles (NaN conserves)."""

        return PredictiveTargets(
            volume=self._normalize(targets.volume, self.volume_mean, self.volume_std),
            volatility=self._normalize(
                targets.volatility, self.volatility_mean, self.volatility_std
            ),
            fee_yield=self._normalize(
                targets.fee_yield, self.fee_yield_mean, self.fee_yield_std
            ),
            crash=targets.crash,
        )

    def denormalize_targets(self, targets: PredictiveTargets) -> PredictiveTargets:
        """Repasse les cibles dans les unites physiques (volume %, vol %, bps)."""

        return PredictiveTargets(
            volume=self._denormalize(
                targets.volume, self.volume_mean, self.volume_std, physical=True
            ),
            volatility=self._denormalize(
                targets.volatility,
                self.volatility_mean,
                self.volatility_std,
                physical=True,
            ),
            fee_yield=self._denormalize(
                targets.fee_yield, self.fee_yield_mean, self.fee_yield_std, physical=True
            ),
            crash=targets.crash,
        )

    def denormalize_outputs(self, outputs: PredictiveOutputs) -> PredictiveOutputs:
        """Repasse les predictions dans les unites physiques (volume %, vol %, bps)."""

        return PredictiveOutputs(
            volume=self._denormalize(
                outputs.volume, self.volume_mean, self.volume_std, physical=True
            ),
            volatility=self._denormalize(
                outputs.volatility,
                self.volatility_mean,
                self.volatility_std,
                physical=True,
            ),
            fee_yield=self._denormalize(
                outputs.fee_yield, self.fee_yield_mean, self.fee_yield_std, physical=True
            ),
            crash_logit=outputs.crash_logit,
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "volume_mean": self.volume_mean.detach().cpu(),
            "volume_std": self.volume_std.detach().cpu(),
            "volatility_mean": self.volatility_mean.detach().cpu(),
            "volatility_std": self.volatility_std.detach().cpu(),
            "fee_yield_mean": self.fee_yield_mean.detach().cpu(),
            "fee_yield_std": self.fee_yield_std.detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "TargetScaler":
        required = (
            "volume_mean",
            "volume_std",
            "volatility_mean",
            "volatility_std",
            "fee_yield_mean",
            "fee_yield_std",
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"scaler incomplet, champs manquants: {missing}")
        return cls(
            **{
                key: torch.as_tensor(state[key], dtype=torch.float32)
                for key in required
            }
        )


def save_predictive_checkpoint(
    path: str | pathlib.Path,
    head: PredictiveHead,
    config: PredictiveConfig,
    *,
    scaler: TargetScaler | None = None,
    metadata: Mapping[str, Any] | None = None,
    feature_names: Sequence[str] | None = None,
) -> pathlib.Path:
    """Sauvegarde tete + config + scaler dans un checkpoint rechargeable."""

    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "state_dict": {
            key: value.detach().cpu() for key, value in head.state_dict().items()
        },
        # JSON round-trip : convertit les tuples en listes, compatible
        # torch.load(weights_only=True).
        "config": json.loads(json.dumps(asdict(config))),
        "input_dim": int(head.input_dim),
        "extra_dim": int(head.extra_dim),
        "scaler": None if scaler is None else scaler.state_dict(),
        "metadata_json": json.dumps(metadata or {}, sort_keys=True, default=str),
        "feature_names": list(feature_names or ()),
    }
    torch.save(payload, destination)
    return destination


@dataclass
class LoadedPredictiveCheckpoint:
    """Contenu d'un checkpoint de tete predictive."""

    head: PredictiveHead
    config: PredictiveConfig
    scaler: TargetScaler | None
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]
    input_dim: int
    extra_dim: int


def load_predictive_checkpoint(
    path: str | pathlib.Path,
    *,
    map_location: torch.device | str = "cpu",
) -> LoadedPredictiveCheckpoint:
    """Recharge un checkpoint sauvegarde par :func:`save_predictive_checkpoint`."""

    payload = torch.load(pathlib.Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint invalide")
    if int(payload.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("version de checkpoint non supportee")
    config = _config_from_dict(payload["config"])
    input_dim = int(payload["input_dim"])
    extra_dim = int(payload.get("extra_dim", 0))
    head = PredictiveHead(input_dim, config, extra_dim=extra_dim)
    head.load_state_dict(payload["state_dict"])
    head.eval()
    scaler_state = payload.get("scaler")
    scaler = TargetScaler.from_state_dict(scaler_state) if scaler_state else None
    metadata_raw = payload.get("metadata_json", "{}")
    metadata = json.loads(metadata_raw) if isinstance(metadata_raw, str) else dict(metadata_raw)
    return LoadedPredictiveCheckpoint(
        head=head,
        config=config,
        scaler=scaler,
        metadata=metadata,
        feature_names=tuple(payload.get("feature_names", ())),
        input_dim=input_dim,
        extra_dim=extra_dim,
    )


def attach_predictive_head(
    model: nn.Module,
    checkpoint_path: str | pathlib.Path,
    *,
    map_location: torch.device | str = "cpu",
    freeze: bool = True,
) -> PredictiveModule:
    """Charge un checkpoint de tete et l'attache a un ``LPTransformer`` existant.

    Le checkpoint doit avoir ete entraine sur le latent (``input_dim`` egal a
    ``model.in_proj.out_features``). Le transformer n'est pas modifie et reste
    gele par defaut. Le scaler et les metadonnees du checkpoint sont copies sur
    ``module.scaler`` et ``module.checkpoint_metadata``.
    """

    loaded = load_predictive_checkpoint(checkpoint_path, map_location=map_location)
    d_model = int(getattr(model.in_proj, "out_features"))
    if loaded.input_dim != d_model:
        raise ValueError(
            f"checkpoint input_dim={loaded.input_dim} incompatible avec d_model={d_model}; "
            "entrainer avec scripts/train_predictive.py --mode latent"
        )
    module = PredictiveModule(
        model,
        loaded.config,
        extra_dim=loaded.extra_dim,
        freeze=freeze,
    )
    module.head.load_state_dict(loaded.head.state_dict())
    module.scaler = loaded.scaler
    module.checkpoint_metadata = dict(loaded.metadata)
    module.eval()
    return module
