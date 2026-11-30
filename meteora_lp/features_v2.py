"""Features v2 pour la gestion de liquidite DLMM Meteora.

Ce module est volontairement **independant** de :mod:`meteora_lp.env`. Il expose
un extracteur incremental qui transforme un etat de marche, un pool et une
position en un vecteur nomme, sans modifier le modele ni l'environnement actuel.

Un appel a :meth:`FeatureExtractorV2.update` correspond a **une bougie** (5 min
dans le projet). L'extracteur conserve l'historique des prix, volumes et PnL ;
il doit donc etre reutilise pendant tout l'episode, et remis a zero avec
:meth:`FeatureExtractorV2.reset` entre deux episodes.

Conventions d'unites
--------------------
Les features sont sans dimension autant que possible. Pour les grandeurs
monetaires, l'appelant doit rester **coherent** :

- soit tout en SOL et tokens humains (recommande pour ``env.py``) ;
- soit tout en lamports et unites brutes de token (les ratios restent valides,
  mais ``entry_cost_ratio`` et ``pnl_cum`` doivent alors etre convertis).

Les champs ``*_sol`` sont donc a comprendre comme "dans l'unite de cotation
choisie par l'appelant" ; dans le projet, cette unite est le SOL.

Formules principales
--------------------
- rendements : ``r_k = log(P_t / P_{t-k})`` pour ``k in (1, 3, 12, 48)`` ;
- volatilite EWMA : ``var_t = (1 - alpha) * var_{t-1} + alpha * r_t^2`` avec
  ``alpha = 1 - 0.5 ** (1 / demi_vie)`` (poids d'innovation) ;
- drawdown prix : ``P_t / max(high_{t-W+1..t}) - 1`` ;
- turnover 24 h : ``mean(volume_sur_48_bougies) * 288 / TVL`` ;
- fee yield : ``fee_rate * volume / TVL`` (brut, tous LP confondus) ;
- concentration locale : ``sum(liquidity des bins a +/-N de la bin active) /
  sum(liquidity de tous les bins)`` ;
- HHI : ``sum((liquidity_bin / liquidite_totale)^2)`` ;
- distance signee a la position : 0 dans le range, negative si le prix est sous
  la borne basse (position au-dessus du marche, token-only), positive si le prix
  est au-dessus de la borne haute (position sous le marche, SOL-only) ;
- PnL : ``pnl_cum / capital`` et drawdown ``pnl - max(pnl)`` ;
- regime : calm / range / trend / crash, encode en one-hot.

Toutes les valeurs retournees sont finies. Les entrees manquantes, NaN ou
infinies sont remplacees par une valeur neutre documentee dans le code.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from meteora_lp.chain import BIN_ARRAY_RENT, LAMPORTS_PER_SOL, POSITION_RENT, FeeModel
from meteora_lp.dlmm.qmath import FEE_PRECISION, price_from_id

RETURN_LAGS: tuple[int, ...] = (1, 3, 12, 48)
MAX_ABS_FEATURE = 1e12
EPS = 1e-12

FEATURE_NAMES_V2: tuple[str, ...] = (
    # Momentum signe
    "ret_1",
    "ret_3",
    "ret_12",
    "ret_48",
    "ret_accel",
    # Drawdown prix
    "drawdown_recent",
    # Volatilite EWMA
    "vol_fast",
    "vol_slow",
    "vol_ratio",
    # Flux, frais, TVL
    "volume_sol_log",
    "volume_rel",
    "turnover_24h",
    "fee_rate",
    "fee_yield_bar",
    "fee_yield_24h",
    "fee_yield_cum",
    "tvl_sol_log",
    # Liquidite / concentration
    "liq_near_frac",
    "liq_hhi",
    "liq_near_value_log",
    "liq_total_value_log",
    # Position et range
    "has_position",
    "in_range",
    "pos_dist_active_bins",
    "pos_dist_active_norm",
    "pos_active_offset",
    "pos_width_bins",
    "pos_width_pct",
    "pos_side",
    "pos_value_frac",
    "pending_fee_frac",
    # Cout d'entree
    "entry_cost_ratio",
    "capital_sol_log",
    # PnL
    "pnl_cum",
    "pnl_drawdown",
    "time_since_open",
    # Regime
    "regime_calm",
    "regime_range",
    "regime_trend",
    "regime_crash",
    "trend_strength",
    # Inventaire
    "inv_token_frac",
    "inv_sol_frac",
    "inv_imbalance",
    "inventory_token_log",
    "inventory_sol_log",
)
N_FEATURES_V2: int = len(FEATURE_NAMES_V2)

FEATURE_GROUPS: Mapping[str, tuple[str, ...]] = {
    "momentum": ("ret_1", "ret_3", "ret_12", "ret_48", "ret_accel"),
    "drawdown": ("drawdown_recent",),
    "volatility": ("vol_fast", "vol_slow", "vol_ratio"),
    "flow": (
        "volume_sol_log",
        "volume_rel",
        "turnover_24h",
        "fee_rate",
        "fee_yield_bar",
        "fee_yield_24h",
        "fee_yield_cum",
    ),
    "liquidity": (
        "tvl_sol_log",
        "liq_near_frac",
        "liq_hhi",
        "liq_near_value_log",
        "liq_total_value_log",
    ),
    "position": (
        "has_position",
        "in_range",
        "pos_dist_active_bins",
        "pos_dist_active_norm",
        "pos_active_offset",
        "pos_width_bins",
        "pos_width_pct",
        "pos_side",
        "pos_value_frac",
        "pending_fee_frac",
    ),
    "cost": ("entry_cost_ratio", "capital_sol_log"),
    "pnl": ("pnl_cum", "pnl_drawdown", "time_since_open"),
    "regime": (
        "regime_calm",
        "regime_range",
        "regime_trend",
        "regime_crash",
        "trend_strength",
    ),
    "inventory": (
        "inv_token_frac",
        "inv_sol_frac",
        "inv_imbalance",
        "inventory_token_log",
        "inventory_sol_log",
    ),
}


# ---------------------------------------------------------------------------
# Petits utilitaires numeriques : tout doit rester fini, meme avec des NaN.
# ---------------------------------------------------------------------------


def _finite(value: Any, default: float = 0.0) -> float:
    """Convertit en float fini, sinon retourne ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _positive(value: Any, default: float = 0.0) -> float:
    result = _finite(value, default)
    return result if result > 0.0 else default


def _non_negative(value: Any, default: float = 0.0) -> float:
    result = _finite(value, default)
    return max(0.0, result)


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return default
    if abs(denominator) <= EPS:
        return default
    result = numerator / denominator
    return result if math.isfinite(result) else default


def _safe_log1p(value: Any) -> float:
    number = _finite(value, 0.0)
    if number <= 0.0:
        return 0.0
    return math.log1p(min(number, 1e300))


def _clip(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


def _pick(mapping: Mapping[str, Any], names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def _get_attr(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


# ---------------------------------------------------------------------------
# Etats d'entree : dataclasses simples + adaptateurs pour objets existants.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketState:
    """Etat de marche a une bougie.

    Attributes:
        price: prix courant (SOL par token humain, ou unite de cotation).
        volume_sol: volume de la bougie dans l'unite de cotation.
        tvl_sol: TVL du pool dans la meme unite.
        fee_rate: taux de frais en fraction (0.01 = 1 %).
        bin_step: pas de bin en points de base (100 = 1 %).
        active_bin: identifiant de la bin active.
        bins: liquidite par bin, deja valorisee dans l'unite de cotation.
        high: plus haut de la bougie ; si absent, ``price`` est utilise.
        low: plus bas de la bougie (non utilise directement, conserve pour
            compatibilite avec les flux OHLC).
        timestamp: timestamp de la bougie en secondes.
    """

    price: float = 0.0
    volume_sol: float = 0.0
    tvl_sol: float = 0.0
    fee_rate: float = 0.0
    bin_step: int = 0
    active_bin: int | None = None
    bins: Mapping[int, Any] | None = None
    high: float | None = None
    low: float | None = None
    timestamp: float | None = None


@dataclass(frozen=True)
class PoolState:
    """Etat du pool (peut etre construit depuis ``LbPool`` par duck-typing)."""

    active_bin: int | None = None
    bin_step: int = 0
    bins: Mapping[int, Any] | None = None
    tvl_sol: float = 0.0
    fee_rate: float = 0.0
    price: float | None = None


@dataclass(frozen=True)
class PositionState:
    """Position et portefeuille.

    Les montants de la position sont hors frais. ``wallet_*`` designe ce qui est
    detenu **en dehors** de la position. ``equity_sol`` inclut idealement wallet,
    position et frais non reclames. ``pnl_pct`` est prioritaire sur ``pnl_sol``,
    lui-meme prioritaire sur ``equity / capital - 1``.
    """

    lower_bin: int | None = None
    upper_bin: int | None = None
    width: int | None = None
    token_amount: float = 0.0
    sol_amount: float = 0.0
    pending_fee_token: float = 0.0
    pending_fee_sol: float = 0.0
    claimed_fee_token: float = 0.0
    claimed_fee_sol: float = 0.0
    wallet_token: float = 0.0
    wallet_sol: float = 0.0
    equity_sol: float = 0.0
    entry_cost_sol: float = 0.0
    capital_sol: float = 0.0
    pnl_sol: float | None = None
    pnl_pct: float | None = None
    opened_at: float | None = None
    opened_bars: float | None = None
    new_bin_arrays: int = 0
    priority_micro: int = 100_000
    in_range: bool | None = None


@dataclass(frozen=True)
class FeatureConfigV2:
    """Parametres de calcul des features (valeurs par defaut = 5 min)."""

    fast_halflife: float = 6.0
    slow_halflife: float = 48.0
    drawdown_window: int = 288
    volume_window: int = 48
    liquidity_near_bins: int = 10
    bars_per_day: int = 288
    time_norm_bars: int = 288
    seconds_per_bar: float = 300.0
    clip_distance: float = 5.0
    eps: float = EPS

    def __post_init__(self) -> None:
        if self.fast_halflife <= 0 or self.slow_halflife <= 0:
            raise ValueError("les demi-vies EWMA doivent etre positives")
        if self.drawdown_window < 1 or self.volume_window < 1:
            raise ValueError("les fenetres doivent etre >= 1")
        if self.bars_per_day < 1 or self.time_norm_bars < 1:
            raise ValueError("bars_per_day et time_norm_bars doivent etre >= 1")
        if self.seconds_per_bar <= 0:
            raise ValueError("seconds_per_bar doit etre positif")
        if self.clip_distance <= 0:
            raise ValueError("clip_distance doit etre positif")


@dataclass(frozen=True)
class FeatureVector:
    """Vecteur nomme : ``values[i]`` correspond a ``names[i]``."""

    values: np.ndarray
    names: tuple[str, ...] = FEATURE_NAMES_V2

    def __post_init__(self) -> None:
        array = np.asarray(self.values, dtype=np.float64).reshape(-1)
        if array.size != len(self.names):
            raise ValueError(
                f"taille {array.size} incompatible avec {len(self.names)} noms"
            )
        object.__setattr__(self, "values", array)

    def as_dict(self) -> dict[str, float]:
        """Retourne un dictionnaire nom -> valeur."""
        return {name: float(value) for name, value in zip(self.names, self.values)}

    def items(self) -> Iterable[tuple[str, float]]:
        return ((name, float(value)) for name, value in zip(self.names, self.values))

    def __getitem__(self, key: str | int) -> float:
        if isinstance(key, str):
            try:
                index = self.names.index(key)
            except ValueError as exc:
                raise KeyError(key) from exc
            return float(self.values[index])
        return float(self.values[key])

    def __len__(self) -> int:
        return int(self.values.size)

    def tolist(self) -> list[float]:
        """Retourne une liste Python (utile pour JSON)."""
        return [float(value) for value in self.values]

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        names: tuple[str, ...] = FEATURE_NAMES_V2,
        fill: float = 0.0,
    ) -> "FeatureVector":
        return cls(vectorize(mapping, names=names, fill=fill), names=names)


def _sanitize(values: Any, fill: float = 0.0) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = np.nan_to_num(
        array, nan=fill, posinf=MAX_ABS_FEATURE, neginf=-MAX_ABS_FEATURE
    )
    return np.clip(array, -MAX_ABS_FEATURE, MAX_ABS_FEATURE)


def vectorize(
    features: FeatureVector | Mapping[str, Any] | Sequence[float] | np.ndarray,
    names: tuple[str, ...] = FEATURE_NAMES_V2,
    fill: float = 0.0,
) -> np.ndarray:
    """Vectorise un ``FeatureVector``, un dict ou une sequence dans l'ordre ``names``.

    Les cles absentes d'un dictionnaire prennent ``fill``. Les valeurs non
    finies sont remplacees par ``fill`` ou bornees pour rester finies.
    """
    if isinstance(features, FeatureVector):
        if features.names == names:
            return _sanitize(features.values, fill)
        features = features.as_dict()
    if isinstance(features, Mapping):
        output = np.full(len(names), fill, dtype=np.float64)
        for index, name in enumerate(names):
            if name in features:
                output[index] = _finite(features[name], fill)
        return _sanitize(output, fill)
    array = np.asarray(features, dtype=np.float64).reshape(-1)
    if array.size != len(names):
        raise ValueError(f"taille {array.size} != {len(names)} noms attendus")
    return _sanitize(array, fill)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizationStats:
    """Statistiques de normalisation ``(x - center) / scale`` puis clipping."""

    names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    clip: float = 5.0

    def __post_init__(self) -> None:
        if len(self.center) != len(self.names) or len(self.scale) != len(self.names):
            raise ValueError("center/scale doivent avoir la taille de names")
        if any((not math.isfinite(value)) for value in self.center):
            raise ValueError("center contient une valeur non finie")
        if any((not math.isfinite(value) or value <= 0) for value in self.scale):
            raise ValueError("scale doit etre fini et strictement positif")
        if self.clip <= 0:
            raise ValueError("clip doit etre positif")


_DEFAULT_SCALE: Mapping[str, float] = {
    "ret_1": 0.02,
    "ret_3": 0.03,
    "ret_12": 0.05,
    "ret_48": 0.08,
    "ret_accel": 0.02,
    "drawdown_recent": 0.20,
    "vol_fast": 0.02,
    "vol_slow": 0.02,
    "vol_ratio": 1.0,
    "volume_sol_log": 3.0,
    "volume_rel": 2.0,
    "turnover_24h": 20.0,
    "fee_rate": 0.01,
    "fee_yield_bar": 0.005,
    "fee_yield_24h": 0.05,
    "fee_yield_cum": 0.05,
    "tvl_sol_log": 3.0,
    "liq_near_frac": 0.5,
    "liq_hhi": 0.05,
    "liq_near_value_log": 3.0,
    "liq_total_value_log": 3.0,
    "has_position": 1.0,
    "in_range": 1.0,
    "pos_dist_active_bins": 10.0,
    "pos_dist_active_norm": 2.0,
    "pos_active_offset": 1.0,
    "pos_width_bins": 20.0,
    "pos_width_pct": 0.2,
    "pos_side": 1.0,
    "pos_value_frac": 0.5,
    "pending_fee_frac": 0.01,
    "entry_cost_ratio": 0.02,
    "capital_sol_log": 1.5,
    "pnl_cum": 0.1,
    "pnl_drawdown": 0.1,
    "time_since_open": 2.0,
    "regime_calm": 1.0,
    "regime_range": 1.0,
    "regime_trend": 1.0,
    "regime_crash": 1.0,
    "trend_strength": 2.0,
    "inv_token_frac": 0.5,
    "inv_sol_frac": 0.5,
    "inv_imbalance": 1.0,
    "inventory_token_log": 3.0,
    "inventory_sol_log": 3.0,
}
_FIXED_SCALE_NAMES = frozenset(
    {
        "has_position",
        "in_range",
        "regime_calm",
        "regime_range",
        "regime_trend",
        "regime_crash",
    }
)


def default_normalization(
    names: tuple[str, ...] = FEATURE_NAMES_V2,
) -> NormalizationStats:
    """Normalisation par defaut, sans ajustement sur les donnees."""
    center = tuple(0.0 for _ in names)
    scale = tuple(_DEFAULT_SCALE.get(name, 1.0) for name in names)
    return NormalizationStats(names=names, center=center, scale=scale, clip=5.0)


DEFAULT_NORMALIZATION: NormalizationStats = default_normalization()


def fit_normalization(
    samples: Iterable[FeatureVector | Mapping[str, Any] | Sequence[float]],
    names: tuple[str, ...] = FEATURE_NAMES_V2,
    clip: float = 5.0,
    min_scale: float = 1e-4,
) -> NormalizationStats:
    """Ajuste une normalisation robuste (mediane / IQR, fallback ecart-type).

    Args:
        samples: iterable de vecteurs deja ordonnes ou de dictionnaires.
        names: ordre des features.
        clip: clipping applique ensuite par :func:`normalize_features`.
        min_scale: plancher d'echelle pour eviter une division par zero.

    Raises:
        ValueError: si ``samples`` est vide ou si ``min_scale <= 0``.
    """
    if min_scale <= 0:
        raise ValueError("min_scale doit etre positif")
    rows = [vectorize(sample, names=names) for sample in samples]
    if not rows:
        raise ValueError("fit_normalization necessite au moins un echantillon")
    matrix = np.vstack(rows)
    center = np.nanmedian(matrix, axis=0)
    q25, q75 = np.nanpercentile(matrix, (25, 75), axis=0)
    scale = (q75 - q25) / 1.349
    std = np.nanstd(matrix, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > min_scale), scale, std)
    scale = np.where(np.isfinite(scale) & (scale > min_scale), scale, min_scale)
    center = np.where(np.isfinite(center), center, 0.0)
    for index, name in enumerate(names):
        if name in _FIXED_SCALE_NAMES:
            center[index] = 0.0
            scale[index] = 1.0
    return NormalizationStats(
        names=tuple(names),
        center=tuple(float(value) for value in center),
        scale=tuple(float(value) for value in scale),
        clip=clip,
    )


def normalize_features(
    features: FeatureVector | Mapping[str, Any] | Sequence[float] | np.ndarray,
    stats: NormalizationStats | None = None,
    clip: float | None = None,
) -> np.ndarray:
    """Normalise un vecteur : ``clip((x - center) / scale)``.

    Args:
        features: vecteur nomme, dict ou sequence.
        stats: statistiques ajustees ; par defaut
            :data:`DEFAULT_NORMALIZATION`.
        clip: surcharge le clipping des statistiques.

    Returns:
        Un ``np.ndarray`` fini de taille ``len(stats.names)``.
    """
    stats = stats or DEFAULT_NORMALIZATION
    array = vectorize(features, names=stats.names)
    center = np.asarray(stats.center, dtype=np.float64)
    scale = np.asarray(stats.scale, dtype=np.float64)
    transformed = (array - center) / scale
    transformed = np.nan_to_num(
        transformed, nan=0.0, posinf=MAX_ABS_FEATURE, neginf=-MAX_ABS_FEATURE
    )
    limit = stats.clip if clip is None else float(clip)
    if limit <= 0:
        raise ValueError("clip doit etre positif")
    return np.clip(transformed, -limit, limit)


def normalization_to_dict(stats: NormalizationStats) -> dict[str, Any]:
    """Serialise des statistiques en dictionnaire compatible JSON."""
    return {
        "names": list(stats.names),
        "center": list(stats.center),
        "scale": list(stats.scale),
        "clip": stats.clip,
    }


def normalization_from_dict(data: Mapping[str, Any]) -> NormalizationStats:
    """Reconstruit des statistiques depuis :func:`normalization_to_dict`."""
    names = tuple(str(name) for name in data["names"])
    return NormalizationStats(
        names=names,
        center=tuple(float(value) for value in data["center"]),
        scale=tuple(float(value) for value in data["scale"]),
        clip=float(data.get("clip", 5.0)),
    )


# ---------------------------------------------------------------------------
# Adaptateurs : dataclasses, mappings et objets du projet (LbPool, Position).
# ---------------------------------------------------------------------------


def _bin_value(
    value: Any,
    bin_id: int,
    bin_step: int,
    pool_obj: Any = None,
) -> float:
    """Convertit une valeur de bin en liquidite valorisee positive.

    Ordre de priorite :

    1. nombre deja valorise ;
    2. tuple ``(amount_x, amount_y, liquidity_supply)`` ou objet ``Bin`` :
       ``liquidity_supply >> 64`` (valeur Y equivalente, convention du projet) ;
    3. fallback ``amount_x * prix_bin + amount_y``.
    """
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = _finite(value, 0.0)
        return number if number > 0 else 0.0

    amount_x = amount_y = supply = 0.0
    if isinstance(value, (tuple, list)):
        if len(value) >= 3:
            amount_x, amount_y, supply = (
                _finite(value[0], 0.0),
                _finite(value[1], 0.0),
                _finite(value[2], 0.0),
            )
        elif len(value) == 2:
            amount_x, amount_y = _finite(value[0], 0.0), _finite(value[1], 0.0)
    else:
        amount_x = _finite(_get_attr(value, ("amount_x",), 0.0), 0.0)
        amount_y = _finite(_get_attr(value, ("amount_y",), 0.0), 0.0)
        supply = _finite(_get_attr(value, ("liquidity_supply",), 0.0), 0.0)

    if supply > 0:
        return supply / float(1 << 64)
    if amount_x <= 0 and amount_y <= 0:
        return 0.0

    price_q64: float | None = None
    if pool_obj is not None and callable(getattr(pool_obj, "price", None)):
        try:
            price_q64 = _finite(pool_obj.price(bin_id), 0.0)
        except Exception:
            price_q64 = None
    if (price_q64 is None or price_q64 <= 0) and bin_step > 0:
        try:
            price_q64 = float(price_from_id(bin_id, bin_step))
        except Exception:
            price_q64 = None
    if price_q64 is None or price_q64 <= 0:
        return max(0.0, amount_x + amount_y)
    return max(0.0, amount_x * price_q64 / float(1 << 64) + amount_y)


def _normalize_bins(
    bins: Any,
    bin_step: int = 0,
    pool_obj: Any = None,
) -> dict[int, float]:
    """Normalise un mapping de bins en ``{bin_id: liquidite positive}``."""
    if not isinstance(bins, Mapping):
        return {}
    output: dict[int, float] = {}
    for key, value in bins.items():
        try:
            bin_id = int(key)
        except (TypeError, ValueError, OverflowError):
            continue
        liquid = _bin_value(value, bin_id, bin_step, pool_obj)
        if math.isfinite(liquid) and liquid > 0.0:
            output[bin_id] = liquid
    return output


def _market_from_any(market: Any) -> MarketState:
    if isinstance(market, MarketState):
        return market
    if market is None:
        return MarketState()
    if isinstance(market, (int, float, np.integer, np.floating)):
        return MarketState(price=float(market))
    if isinstance(market, Mapping):
        return MarketState(
            price=_finite(_pick(market, ("price", "close"), 0.0), 0.0),
            volume_sol=_non_negative(_pick(market, ("volume_sol", "volume"), 0.0)),
            tvl_sol=_non_negative(_pick(market, ("tvl_sol", "tvl"), 0.0)),
            fee_rate=_finite(_pick(market, ("fee_rate",), 0.0), 0.0),
            bin_step=int(_finite(_pick(market, ("bin_step",), 0), 0)),
            active_bin=_optional_int(_pick(market, ("active_bin", "active_id"), None)),
            bins=_pick(market, ("bins",), None),
            high=_optional_float(_pick(market, ("high",), None)),
            low=_optional_float(_pick(market, ("low",), None)),
            timestamp=_optional_float(_pick(market, ("timestamp", "ts"), None)),
        )
    return MarketState(
        price=_finite(_get_attr(market, ("price", "close"), 0.0), 0.0),
        volume_sol=_non_negative(_get_attr(market, ("volume_sol", "volume"), 0.0)),
        tvl_sol=_non_negative(_get_attr(market, ("tvl_sol", "tvl"), 0.0)),
        fee_rate=_finite(_get_attr(market, ("fee_rate",), 0.0), 0.0),
        bin_step=int(_finite(_get_attr(market, ("bin_step",), 0), 0)),
        active_bin=_optional_int(_get_attr(market, ("active_bin", "active_id"), None)),
        bins=_get_attr(market, ("bins",), None),
        high=_optional_float(_get_attr(market, ("high",), None)),
        low=_optional_float(_get_attr(market, ("low",), None)),
        timestamp=_optional_float(_get_attr(market, ("timestamp", "ts"), None)),
    )


def _pool_from_any(pool: Any) -> PoolState:
    """Accepte ``PoolState``, un mapping ou un ``LbPool``."""
    if isinstance(pool, PoolState):
        return pool
    if pool is None:
        return PoolState()
    if isinstance(pool, Mapping):
        return PoolState(
            active_bin=_optional_int(_pick(pool, ("active_bin", "active_id"), None)),
            bin_step=int(_finite(_pick(pool, ("bin_step",), 0), 0)),
            bins=_pick(pool, ("bins",), None),
            tvl_sol=_non_negative(_pick(pool, ("tvl_sol", "tvl"), 0.0)),
            fee_rate=_finite(_pick(pool, ("fee_rate",), 0.0), 0.0),
            price=_optional_float(_pick(pool, ("price",), None)),
        )

    params = getattr(pool, "params", None)
    bin_step = int(
        _finite(_get_attr(pool, ("bin_step",), _get_attr(params, ("bin_step",), 0)), 0)
    )
    fee_rate = _finite(_get_attr(pool, ("fee_rate",), 0.0), 0.0)
    if fee_rate <= 0 and callable(getattr(pool, "total_fee_rate", None)):
        try:
            fee_rate = float(pool.total_fee_rate()) / float(FEE_PRECISION)
        except Exception:
            fee_rate = 0.0
    tvl_sol = _non_negative(_get_attr(pool, ("tvl_sol",), 0.0))
    price = _optional_float(_get_attr(pool, ("price",), None))
    if callable(getattr(pool, "price_float", None)):
        try:
            price = _optional_float(pool.price_float())
        except Exception:
            pass
    if tvl_sol <= 0 and price is not None:
        reserve_x = _finite(_get_attr(pool, ("reserve_x",), 0.0), 0.0)
        reserve_y = _finite(_get_attr(pool, ("reserve_y",), 0.0), 0.0)
        if reserve_x > 0 or reserve_y > 0:
            tvl_sol = max(0.0, (reserve_x * price + reserve_y) / LAMPORTS_PER_SOL)
    return PoolState(
        active_bin=_optional_int(_get_attr(pool, ("active_bin", "active_id"), None)),
        bin_step=bin_step,
        bins=_get_attr(pool, ("bins",), None),
        tvl_sol=tvl_sol,
        fee_rate=fee_rate,
        price=price,
    )


def _position_from_any(position: Any, pool_obj: Any = None) -> PositionState | None:
    if position is None:
        return None
    if isinstance(position, PositionState):
        return position
    if isinstance(position, Mapping):
        lower = _optional_int(
            _pick(position, ("lower_bin", "lower_bin_id", "lower"), None)
        )
        upper = _optional_int(
            _pick(position, ("upper_bin", "upper_bin_id", "upper"), None)
        )
        width = _optional_int(_pick(position, ("width",), None))
        return PositionState(
            lower_bin=lower,
            upper_bin=upper,
            width=width,
            token_amount=_finite(
                _pick(position, ("token_amount", "amount_x", "pos_x"), 0.0), 0.0
            ),
            sol_amount=_finite(
                _pick(position, ("sol_amount", "amount_y", "pos_y"), 0.0), 0.0
            ),
            pending_fee_token=_finite(
                _pick(position, ("pending_fee_token", "pending_x"), 0.0), 0.0
            ),
            pending_fee_sol=_finite(
                _pick(position, ("pending_fee_sol", "pending_y"), 0.0), 0.0
            ),
            claimed_fee_token=_finite(
                _pick(position, ("claimed_fee_token", "claimed_x"), 0.0), 0.0
            ),
            claimed_fee_sol=_finite(
                _pick(position, ("claimed_fee_sol", "claimed_y"), 0.0), 0.0
            ),
            wallet_token=_finite(
                _pick(position, ("wallet_token", "wallet_x"), 0.0), 0.0
            ),
            wallet_sol=_finite(
                _pick(position, ("wallet_sol", "wallet_y"), 0.0), 0.0
            ),
            equity_sol=_finite(_pick(position, ("equity_sol",), 0.0), 0.0),
            entry_cost_sol=_finite(
                _pick(position, ("entry_cost_sol",), 0.0), 0.0
            ),
            capital_sol=_finite(_pick(position, ("capital_sol",), 0.0), 0.0),
            pnl_sol=_optional_float(_pick(position, ("pnl_sol",), None)),
            pnl_pct=_optional_float(_pick(position, ("pnl_pct",), None)),
            opened_at=_optional_float(_pick(position, ("opened_at",), None)),
            opened_bars=_optional_float(
                _pick(position, ("opened_bars", "bars_since_open"), None)
            ),
            new_bin_arrays=int(
                _finite(_pick(position, ("new_bin_arrays",), 0), 0)
            ),
            priority_micro=int(
                _finite(_pick(position, ("priority_micro",), 100_000), 100_000)
            ),
            in_range=_optional_bool(_pick(position, ("in_range",), None)),
        )

    lower = _optional_int(_get_attr(position, ("lower_bin", "lower_bin_id"), None))
    upper = _optional_int(_get_attr(position, ("upper_bin", "upper_bin_id"), None))
    width = _optional_int(_get_attr(position, ("width",), None))
    token_amount = _finite(_get_attr(position, ("token_amount", "amount_x"), 0.0), 0.0)
    sol_amount = _finite(_get_attr(position, ("sol_amount", "amount_y"), 0.0), 0.0)
    if pool_obj is not None and callable(getattr(position, "amounts", None)):
        try:
            token_amount, sol_amount = position.amounts(pool_obj)
            token_amount = _finite(token_amount, 0.0)
            sol_amount = _finite(sol_amount, 0.0)
        except Exception:
            pass

    pending_token = _finite(_get_attr(position, ("pending_fee_token", "pending_x"), 0.0), 0.0)
    pending_sol = _finite(_get_attr(position, ("pending_fee_sol", "pending_y"), 0.0), 0.0)
    if pool_obj is not None and callable(getattr(position, "peek_pending_fees", None)):
        try:
            pending_token, pending_sol = position.peek_pending_fees(pool_obj)
            pending_token = _finite(pending_token, 0.0)
            pending_sol = _finite(pending_sol, 0.0)
        except Exception:
            pass

    return PositionState(
        lower_bin=lower,
        upper_bin=upper,
        width=width,
        token_amount=token_amount,
        sol_amount=sol_amount,
        pending_fee_token=pending_token,
        pending_fee_sol=pending_sol,
        claimed_fee_token=_finite(
            _get_attr(position, ("claimed_fee_token", "claimed_x"), 0.0), 0.0
        ),
        claimed_fee_sol=_finite(
            _get_attr(position, ("claimed_fee_sol", "claimed_y"), 0.0), 0.0
        ),
        wallet_token=_finite(_get_attr(position, ("wallet_token", "wallet_x"), 0.0), 0.0),
        wallet_sol=_finite(_get_attr(position, ("wallet_sol", "wallet_y"), 0.0), 0.0),
        equity_sol=_finite(_get_attr(position, ("equity_sol",), 0.0), 0.0),
        entry_cost_sol=_finite(_get_attr(position, ("entry_cost_sol",), 0.0), 0.0),
        capital_sol=_finite(_get_attr(position, ("capital_sol",), 0.0), 0.0),
        pnl_sol=_optional_float(_get_attr(position, ("pnl_sol",), None)),
        pnl_pct=_optional_float(_get_attr(position, ("pnl_pct",), None)),
        opened_at=_optional_float(_get_attr(position, ("opened_at",), None)),
        opened_bars=_optional_float(
            _get_attr(position, ("opened_bars", "bars_since_open"), None)
        ),
        new_bin_arrays=int(_finite(_get_attr(position, ("new_bin_arrays",), 0), 0)),
        priority_micro=int(
            _finite(_get_attr(position, ("priority_micro",), 100_000), 100_000)
        ),
        in_range=_optional_bool(_get_attr(position, ("in_range",), None)),
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    number = _finite(value, float("nan"))
    if not math.isfinite(number):
        return None
    return int(number)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = _finite(value, float("nan"))
    return number if math.isfinite(number) else None


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return None


def estimate_entry_cost_sol(
    width_bins: int,
    *,
    n_new_bin_arrays: int = 0,
    priority_micro_lamports_per_cu: int = 100_000,
) -> float:
    """Cout d'ouverture estime d'une position, en SOL.

    Inclut les transactions d'ouverture, le loyer de position (verrouille mais
    rembourse a la fermeture) et les loyers des nouveaux BinArray (irrecuperables).
    """
    width = max(1, int(_finite(width_bins, 1)))
    arrays = max(0, int(_finite(n_new_bin_arrays, 0)))
    priority = max(0, int(_finite(priority_micro_lamports_per_cu, 100_000)))
    fees = FeeModel(priority_micro_lamports_per_cu=priority)
    lamports = (
        fees.open_cost()
        + POSITION_RENT
        + arrays * (BIN_ARRAY_RENT + fees.bin_array_cost())
    )
    return float(lamports) / float(LAMPORTS_PER_SOL)


# ---------------------------------------------------------------------------
# Extracteur incremental
# ---------------------------------------------------------------------------


class FeatureExtractorV2:
    """Extrait un vecteur nomme a chaque bougie.

    Exemple:
        >>> extractor = FeatureExtractorV2()
        >>> _ = extractor.update(MarketState(price=100.0, volume_sol=10.0, tvl_sol=1000.0))
        >>> features = extractor.update(MarketState(price=101.0, volume_sol=12.0, tvl_sol=1000.0))
        >>> features["ret_1"] > 0
        True

    L'extracteur est **stateful** : il conserve les prix, les volumes, le pic de
    PnL et l'instant d'ouverture de la position. Reutiliser la meme instance sur
    tout l'episode, puis appeler :meth:`reset`.
    """

    def __init__(
        self,
        config: FeatureConfigV2 | None = None,
        *,
        default_capital_sol: float = 0.0,
    ) -> None:
        self.config = config or FeatureConfigV2()
        self.default_capital_sol = _non_negative(default_capital_sol)
        self.reset()

    # -- cycle de vie -----------------------------------------------------

    def reset(self) -> None:
        """Vide l'historique et les compteurs de PnL/ouverture."""
        cfg = self.config
        history = max(cfg.drawdown_window, max(RETURN_LAGS) + 1, 2)
        self._prices: deque[float] = deque(maxlen=history)
        self._highs: deque[float] = deque(maxlen=cfg.drawdown_window)
        self._volumes: deque[float] = deque(maxlen=cfg.volume_window)
        self._last_price: float | None = None
        self._last_tvl = 0.0
        self._last_fee_rate = 0.0
        self._last_active_bin: int | None = None
        self._last_bin_step = 0
        self._last_bins: dict[int, float] = {}
        self._vol_fast_var = 0.0
        self._vol_slow_var = 0.0
        self._n_updates = 0
        self._pnl_cum = 0.0
        self._pnl_peak = 0.0
        self._open_key: tuple[int, int] | None = None
        self._open_index: int | None = None
        self._had_position = False

    # -- API principale ---------------------------------------------------

    def update(
        self,
        market: MarketState | Mapping[str, Any] | float | None,
        pool: PoolState | Mapping[str, Any] | Any | None = None,
        position: PositionState | Mapping[str, Any] | Any | None = None,
        *,
        wallet_token: float | None = None,
        wallet_sol: float | None = None,
        equity_sol: float | None = None,
        capital_sol: float | None = None,
        pnl_sol: float | None = None,
        pnl_pct: float | None = None,
        opened_bars: float | None = None,
        entry_cost_sol: float | None = None,
    ) -> FeatureVector:
        """Met a jour l'historique et retourne les features de la bougie.

        Args:
            market: :class:`MarketState`, mapping, prix scalaire ou objet
                exposant ``price`` / ``volume_sol`` / ``tvl_sol`` / ``fee_rate``.
            pool: :class:`PoolState`, mapping ou objet type ``LbPool``. Le pool
                fournit en priorite la bin active, le bin step, les bins, le TVL
                et le fee rate.
            position: :class:`PositionState`, mapping ou objet type
                ``meteora_lp.dlmm.position.Position``.
            wallet_token: surcharge le token detenu hors position.
            wallet_sol: surcharge le solde SOL hors position.
            equity_sol: surcharge la valeur totale du portefeuille.
            capital_sol: surcharge le capital initial (denominateur du PnL).
            pnl_sol: surcharge le PnL absolu.
            pnl_pct: surcharge le PnL en fraction du capital.
            opened_bars: surcharge l'age de la position en bougies.
            entry_cost_sol: surcharge le cout d'entree estime.

        Returns:
            :class:`FeatureVector` de taille :data:`N_FEATURES_V2`, fini.
        """
        cfg = self.config
        market_state = _market_from_any(market)
        pool_state = _pool_from_any(pool)
        position_state = _position_from_any(position, pool)

        overrides: dict[str, Any] = {}
        if wallet_token is not None:
            overrides["wallet_token"] = _finite(wallet_token, 0.0)
        if wallet_sol is not None:
            overrides["wallet_sol"] = _finite(wallet_sol, 0.0)
        if equity_sol is not None:
            overrides["equity_sol"] = _finite(equity_sol, 0.0)
        if capital_sol is not None:
            overrides["capital_sol"] = _finite(capital_sol, 0.0)
        if pnl_sol is not None:
            overrides["pnl_sol"] = _finite(pnl_sol, 0.0)
        if pnl_pct is not None:
            overrides["pnl_pct"] = _finite(pnl_pct, 0.0)
        if opened_bars is not None:
            overrides["opened_bars"] = _non_negative(opened_bars)
        if entry_cost_sol is not None:
            overrides["entry_cost_sol"] = _non_negative(entry_cost_sol)

        if position_state is None and overrides:
            position_state = PositionState(**overrides)
        elif position_state is not None and overrides:
            position_state = replace(position_state, **overrides)

        # -- prix, volumes, historique -----------------------------------
        price = _positive(market_state.price, 0.0)
        if price <= 0:
            price = _positive(pool_state.price, 0.0)
        if price <= 0:
            price = _positive(self._last_price, 1.0)

        volume = _non_negative(market_state.volume_sol)
        high = _positive(market_state.high, price)
        if high < price:
            high = price

        previous_price = self._last_price
        self._prices.append(price)
        self._highs.append(high)
        self._volumes.append(volume)
        self._last_price = price
        self._n_updates += 1

        r1 = 0.0
        if previous_price is not None and previous_price > 0 and price > 0:
            r1 = math.log(price / previous_price)
            r1 = _finite(r1, 0.0)
        # Poids d'innovation : alpha = 1 - 0.5 ** (1 / demi-vie).
        alpha_fast = 1.0 - 0.5 ** (1.0 / max(cfg.fast_halflife, cfg.eps))
        alpha_slow = 1.0 - 0.5 ** (1.0 / max(cfg.slow_halflife, cfg.eps))
        self._vol_fast_var = (
            (1.0 - alpha_fast) * self._vol_fast_var + alpha_fast * r1 * r1
        )
        self._vol_slow_var = (
            (1.0 - alpha_slow) * self._vol_slow_var + alpha_slow * r1 * r1
        )
        vol_fast = math.sqrt(max(self._vol_fast_var, 0.0))
        vol_slow = math.sqrt(max(self._vol_slow_var, 0.0))
        vol_ratio = _safe_div(vol_fast, vol_slow, 0.0)

        ret_1 = self._log_return(1)
        ret_3 = self._log_return(3)
        ret_12 = self._log_return(12)
        ret_48 = self._log_return(48)
        ret_accel = ret_1 - ret_3 / 3.0

        peak_high = max(self._highs) if self._highs else price
        drawdown = _safe_div(price, peak_high, 1.0) - 1.0
        drawdown = _clip(drawdown, -1.0, 0.0)

        # -- pool, TVL, frais ---------------------------------------------
        active_bin = (
            pool_state.active_bin
            if pool_state.active_bin is not None
            else market_state.active_bin
        )
        if active_bin is None:
            active_bin = self._last_active_bin
        else:
            self._last_active_bin = active_bin

        bin_step = pool_state.bin_step if pool_state.bin_step > 0 else market_state.bin_step
        if bin_step <= 0:
            bin_step = self._last_bin_step
        else:
            self._last_bin_step = bin_step

        bins_source = pool_state.bins if pool_state.bins else market_state.bins
        bins = _normalize_bins(bins_source, bin_step, pool)
        if bins:
            self._last_bins = bins
        else:
            bins = self._last_bins

        tvl = _positive(market_state.tvl_sol, 0.0)
        if tvl <= 0:
            tvl = _positive(pool_state.tvl_sol, 0.0)
        if tvl <= 0:
            tvl = self._last_tvl
        else:
            self._last_tvl = tvl

        fee_rate = _non_negative(market_state.fee_rate)
        if fee_rate <= 0:
            fee_rate = _non_negative(pool_state.fee_rate)
        if fee_rate <= 0:
            fee_rate = self._last_fee_rate
        else:
            self._last_fee_rate = fee_rate
        fee_rate = _clip(fee_rate, 0.0, 1.0)

        mean_volume = (
            sum(self._volumes) / len(self._volumes) if self._volumes else 0.0
        )
        turnover_24h = _safe_div(mean_volume * cfg.bars_per_day, tvl, 0.0)
        fee_yield_bar = _safe_div(fee_rate * volume, tvl, 0.0)
        fee_yield_24h = _safe_div(fee_rate * mean_volume * cfg.bars_per_day, tvl, 0.0)
        volume_rel = _safe_div(volume, mean_volume, 0.0) if mean_volume > 0 else 0.0

        total_liquidity = sum(bins.values())
        near_liquidity = 0.0
        if active_bin is not None and total_liquidity > 0:
            near_liquidity = sum(
                liquidity
                for bin_id, liquidity in bins.items()
                if abs(bin_id - active_bin) <= cfg.liquidity_near_bins
            )
        liq_near_frac = _safe_div(near_liquidity, total_liquidity, 0.0)
        liq_hhi = 0.0
        if total_liquidity > 0:
            liq_hhi = sum(
                (liquidity / total_liquidity) ** 2 for liquidity in bins.values()
            )
            liq_hhi = _clip(liq_hhi, 0.0, 1.0)

        # -- position -----------------------------------------------------
        pos = position_state
        has_position = bool(
            pos is not None
            and pos.lower_bin is not None
            and pos.upper_bin is not None
        )
        lower = upper = 0
        width = 0
        if has_position:
            assert pos is not None
            lower = int(pos.lower_bin)  # type: ignore[arg-type]
            upper = int(pos.upper_bin)  # type: ignore[arg-type]
            if upper < lower:
                lower, upper = upper, lower
            width = int(pos.width) if pos.width is not None else upper - lower + 1
            width = max(1, width)

        in_range = 0.0
        dist_active_bins = 0.0
        dist_active_norm = 0.0
        active_offset = 0.0
        pos_side = 0.0
        width_pct = 0.0
        if has_position and active_bin is not None:
            in_range = (
                float(bool(pos.in_range))
                if pos is not None and pos.in_range is not None
                else float(lower <= active_bin <= upper)
            )
            if active_bin < lower:
                dist_active_bins = float(active_bin - lower)
                pos_side = 1.0
            elif active_bin > upper:
                dist_active_bins = float(active_bin - upper)
                pos_side = -1.0
            dist_active_norm = _clip(
                _safe_div(dist_active_bins, width, 0.0),
                -cfg.clip_distance,
                cfg.clip_distance,
            )
            active_offset = _clip(
                _safe_div(active_bin - lower, width, 0.0),
                -cfg.clip_distance,
                cfg.clip_distance,
            )
            step = math.log1p(bin_step / 10_000.0) if bin_step > 0 else 0.0
            width_pct = math.expm1(min(width * step, 50.0))
            width_pct = _finite(width_pct, 0.0)

        token_amount = _non_negative(pos.token_amount) if pos is not None else 0.0
        sol_amount = _non_negative(pos.sol_amount) if pos is not None else 0.0
        pending_token = (
            _non_negative(pos.pending_fee_token) if pos is not None else 0.0
        )
        pending_sol = _non_negative(pos.pending_fee_sol) if pos is not None else 0.0
        claimed_token = (
            _non_negative(pos.claimed_fee_token) if pos is not None else 0.0
        )
        claimed_sol = _non_negative(pos.claimed_fee_sol) if pos is not None else 0.0
        wallet_token_value = _non_negative(pos.wallet_token) if pos is not None else 0.0
        wallet_sol_value = _non_negative(pos.wallet_sol) if pos is not None else 0.0

        pos_value = token_amount * price + sol_amount
        pending_value = pending_token * price + pending_sol
        fees_value = (claimed_token + pending_token) * price + claimed_sol + pending_sol

        equity = _positive(pos.equity_sol) if pos is not None else 0.0
        if equity <= 0:
            equity = (
                pos_value
                + pending_value
                + wallet_token_value * price
                + wallet_sol_value
            )
        capital = self._resolve_capital(pos)
        if equity <= 0:
            equity = capital

        pos_value_frac = _clip(_safe_div(pos_value, equity, 0.0), 0.0, 2.0)
        pending_fee_frac = _clip(_safe_div(pending_value, equity, 0.0), 0.0, 2.0)
        fee_yield_cum = _clip(_safe_div(fees_value, capital, 0.0), 0.0, 100.0)

        entry_cost = _non_negative(pos.entry_cost_sol) if pos is not None else 0.0
        if entry_cost <= 0 and has_position and pos is not None:
            entry_cost = estimate_entry_cost_sol(
                width,
                n_new_bin_arrays=pos.new_bin_arrays,
                priority_micro_lamports_per_cu=pos.priority_micro,
            )
        entry_cost_ratio = _clip(_safe_div(entry_cost, capital, 0.0), 0.0, 100.0)

        inventory_token = wallet_token_value + token_amount
        inventory_sol = wallet_sol_value + sol_amount
        token_value = inventory_token * price
        inventory_value = token_value + inventory_sol
        inv_token_frac = _clip(_safe_div(token_value, inventory_value, 0.0), 0.0, 1.0)
        inv_sol_frac = _clip(_safe_div(inventory_sol, inventory_value, 0.0), 0.0, 1.0)
        inv_imbalance = _clip(2.0 * inv_token_frac - 1.0, -1.0, 1.0)

        # -- PnL et temps depuis l'ouverture ------------------------------
        pnl_cum = self._resolve_pnl(pos, capital, equity, has_position)
        self._pnl_cum = pnl_cum
        self._pnl_peak = max(self._pnl_peak, pnl_cum, 0.0)
        pnl_drawdown = _clip(pnl_cum - self._pnl_peak, -100.0, 0.0)

        if has_position:
            key = (lower, upper)
            if (not self._had_position) or key != self._open_key:
                self._open_key = key
                self._open_index = self._n_updates
        else:
            self._open_key = None
            self._open_index = None
        self._had_position = has_position

        bars_since_open = 0.0
        if has_position and pos is not None:
            if pos.opened_bars is not None:
                bars_since_open = _non_negative(pos.opened_bars)
            elif pos.opened_at is not None and market_state.timestamp is not None:
                bars_since_open = max(
                    0.0,
                    (market_state.timestamp - pos.opened_at) / cfg.seconds_per_bar,
                )
            elif self._open_index is not None:
                bars_since_open = float(max(0, self._n_updates - self._open_index))
        time_since_open = _clip(
            _safe_div(
                math.log1p(max(0.0, bars_since_open)),
                math.log1p(max(1, cfg.time_norm_bars)),
                0.0,
            ),
            0.0,
            10.0,
        )

        # -- regime -------------------------------------------------------
        sigma_12 = vol_fast * math.sqrt(12.0)
        trend_strength = _clip(_safe_div(ret_12, sigma_12, 0.0), -10.0, 10.0)
        crash = (ret_12 <= -max(2.0 * sigma_12, 0.02)) or (
            drawdown <= -0.15 and ret_12 <= -max(0.5 * sigma_12, 0.005)
        )
        trend = (
            not crash
            and abs(trend_strength) >= 1.0
            and abs(ret_12) >= max(0.002, 0.5 * sigma_12)
        )
        calm = (not crash) and (not trend) and (
            sigma_12 <= 0.005 or vol_fast <= 0.70 * vol_slow
        )
        regime_calm = float(calm)
        regime_range = float((not crash) and (not trend) and (not calm))
        regime_trend = float(trend)
        regime_crash = float(crash)

        payload: dict[str, float] = {
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_12": ret_12,
            "ret_48": ret_48,
            "ret_accel": ret_accel,
            "drawdown_recent": drawdown,
            "vol_fast": vol_fast,
            "vol_slow": vol_slow,
            "vol_ratio": vol_ratio,
            "volume_sol_log": _safe_log1p(volume),
            "volume_rel": volume_rel,
            "turnover_24h": turnover_24h,
            "fee_rate": fee_rate,
            "fee_yield_bar": fee_yield_bar,
            "fee_yield_24h": fee_yield_24h,
            "fee_yield_cum": fee_yield_cum,
            "tvl_sol_log": _safe_log1p(tvl),
            "liq_near_frac": liq_near_frac,
            "liq_hhi": liq_hhi,
            "liq_near_value_log": _safe_log1p(near_liquidity),
            "liq_total_value_log": _safe_log1p(total_liquidity),
            "has_position": float(has_position),
            "in_range": in_range,
            "pos_dist_active_bins": dist_active_bins,
            "pos_dist_active_norm": dist_active_norm,
            "pos_active_offset": active_offset,
            "pos_width_bins": float(width),
            "pos_width_pct": width_pct,
            "pos_side": pos_side,
            "pos_value_frac": pos_value_frac,
            "pending_fee_frac": pending_fee_frac,
            "entry_cost_ratio": entry_cost_ratio,
            "capital_sol_log": _safe_log1p(capital),
            "pnl_cum": pnl_cum,
            "pnl_drawdown": pnl_drawdown,
            "time_since_open": time_since_open,
            "regime_calm": regime_calm,
            "regime_range": regime_range,
            "regime_trend": regime_trend,
            "regime_crash": regime_crash,
            "trend_strength": trend_strength,
            "inv_token_frac": inv_token_frac,
            "inv_sol_frac": inv_sol_frac,
            "inv_imbalance": inv_imbalance,
            "inventory_token_log": _safe_log1p(inventory_token),
            "inventory_sol_log": _safe_log1p(inventory_sol),
        }
        return FeatureVector.from_mapping(payload)

    # -- helpers ----------------------------------------------------------

    def _log_return(self, lag: int) -> float:
        lag = max(1, int(lag))
        if len(self._prices) <= lag:
            return 0.0
        current = self._prices[-1]
        previous = self._prices[-1 - lag]
        if current <= 0 or previous <= 0:
            return 0.0
        return _finite(math.log(current / previous), 0.0)

    def _resolve_capital(self, position: PositionState | None) -> float:
        if position is not None:
            capital = _positive(position.capital_sol, 0.0)
            if capital > 0:
                return capital
        return self.default_capital_sol

    def _resolve_pnl(
        self,
        position: PositionState | None,
        capital: float,
        equity: float,
        has_position: bool,
    ) -> float:
        if position is not None and position.pnl_pct is not None:
            return _clip(_finite(position.pnl_pct, self._pnl_cum), -100.0, 100.0)
        if position is not None and position.pnl_sol is not None and capital > 0:
            return _clip(
                _safe_div(position.pnl_sol, capital, 0.0), -100.0, 100.0
            )
        if has_position and capital > 0 and equity > 0:
            return _clip(_safe_div(equity, capital, 1.0) - 1.0, -100.0, 100.0)
        return self._pnl_cum


def extract_features_v2(
    market: MarketState | Mapping[str, Any] | float | None,
    pool: PoolState | Mapping[str, Any] | Any | None = None,
    position: PositionState | Mapping[str, Any] | Any | None = None,
    *,
    extractor: FeatureExtractorV2 | None = None,
    **kwargs: Any,
) -> FeatureVector:
    """Raccourci fonctionnel autour de :class:`FeatureExtractorV2`.

    Attention : pour conserver les rendements et le PnL, passer la **meme**
    instance ``extractor`` a chaque bougie. Sans instance fournie, un extracteur
    neuf est cree et les rendements historiques valent zero.
    """
    engine = extractor or FeatureExtractorV2()
    return engine.update(market, pool, position, **kwargs)
