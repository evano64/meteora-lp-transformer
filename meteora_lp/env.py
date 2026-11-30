"""Environnement d'entrainement : un agent gere une position DLMM par decisions periodiques.

Chaque decision (toutes les 5 minutes) l'agent choisit :
  - type : garder / repositionner (retirer puis redeposer) / retirer tout ;
  - largeur de range (en % de prix), position du prix dans le range, forme (spot / curve / bidask).
L'agent ne choisit jamais de sens de trade : il ne fait que placer et replacer de la liquidite.

Trois modes de recompense sont disponibles (`EnvConfig.reward_mode`) :
  - `hedged` (defaut) : variation de la valeur en delta, `dEquity - tokens_{t-1} * dPrix`.
    C'est le mode historique, conserve a l'identique pour les checkpoints existants.
    Il correspond a `frais - couts - IL` sur l'intervalle.
  - `pnl` : variation du PnL vs HODL, `100 * (D_t - D_{t-1})`.
  - `breakeven` : variation du net cumule `frais - couts - IL` (ou du PnL vs HODL si
    `breakeven_basis="pnl"`), avec penalites de negativite / drawdown, bonus de retour
    a l'equilibre et stop-loss (`breakeven_gate`).

Le net cumule est suivi dans `info["cum_net_pct"]` (en % du capital initial), et decompose
en `cum_fees_pct - cum_costs_pct - cum_il_pct`. L'IL est le residu comptable du PnL couvert :
il capture les pertes d'arbitrage (LVR), le slippage, les arrondis et la revaluation des
frais. Le PnL reel vs HODL reste disponible dans `info["cum_pnl_pct"]`, `info["reward_pnl"]`
et `info["D"]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from meteora_lp.actions_v2 import (
    ACTION_KINDS,
    ALLOCATION_FRACTIONS,
    FACTORIZED_HEAD_NAMES,
    FACTORIZED_HEAD_SIZES,
    WIDTH_LABELS as WIDTH_LABELS_V2,
    WIDTH_PCTS as WIDTH_PCTS_V2,
    WITHDRAW_FRACTIONS,
    Action,
    ActionKind,
    action_from_heads,
    head_indices,
    keep,
    withdraw_total,
)
from meteora_lp.chain import BIN_ARRAY_RENT, LAMPORTS_PER_SOL, POSITION_RENT, FeeModel
from meteora_lp.dlmm.pool import LbPool
from meteora_lp.dlmm.position import Position
from meteora_lp.dlmm.qmath import FEE_PRECISION, SCALE_OFFSET, bin_array_index, shl_div
from meteora_lp.execution import (
    ExecutionAction,
    ExecutionConfig,
    ExecutionResult,
    estimate_fee_lamports,
    position_notional_lamports,
    simulate_claim,
    simulate_open,
    simulate_reposition,
    simulate_withdraw,
)
from meteora_lp.features_v2 import (
    FEATURE_NAMES_V2,
    N_FEATURES_V2,
    FeatureConfigV2,
    FeatureExtractorV2,
    MarketState,
    PoolState,
    PositionState,
    normalize_features,
)
from meteora_lp.market import MarketPath, mirror_path, sample_garch, sample_market
from meteora_lp.presets import PRESETS

WIDTH_PCTS = (0.02, 0.05, 0.10, 0.20, 0.35)
"""Largeurs historiques (indices 0..4), conservees pour les checkpoints existants."""

WIDTH_PCTS_LEGACY = WIDTH_PCTS
"""Alias explicite des largeurs v1."""
SIDE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
SHAPES = ("spot", "curve", "bidask")
ACTION_TYPES = ("keep", "reposition", "withdraw")
ACTION_HEAD_SIZES = (len(ACTION_TYPES), len(WIDTH_PCTS), len(SIDE_FRACTIONS), len(SHAPES))
KEEP = ACTION_TYPES.index("keep")
REPOSITION = ACTION_TYPES.index("reposition")
WITHDRAW = ACTION_TYPES.index("withdraw")
REWARD_MODES = ("hedged", "pnl", "breakeven", "capital_pct")
BREAKEVEN_BASES = ("net", "pnl")
GATE_ACTIONS = ("withdraw", "keep")
# Tolerance (en points de %) pour classer un net nul comme non negatif malgre les
# arrondis flottants du PnL en delta (ex. hold pur : ~1e-16).
SIGN_EPS_PCT = 1e-9
MAX_BINS = 70
BG_WIDTH = 69
BG_SHAPE = "spot"
BG_LOWER_OFFSET = BG_WIDTH // 2
HUGE_AMOUNT = 1 << 62
MINUTES_PER_DAY = 1440
P0_SOL_RANGE = (1e-6, 1e-4)
FEATURE_NAMES = (
    "abs_ret_interval",
    "vol_fast",
    "vol_slow",
    "flow_ratio",
    "swap_count",
    "fee_rate",
    "log_priority",
    "bin_step",
    "log_capital",
    "in_range",
    "has_position",
    "dist_low",
    "dist_high",
    "width_pct",
    "since_reposition",
    "frac_position",
    "frac_token",
    "unclaimed_fee",
    "fees_interval",
)
N_FEATURES = len(FEATURE_NAMES) + sum(ACTION_HEAD_SIZES)

# Largeur v2 : 1 bin, puis 0.5 %, 1 %, 2 %, 5 %, 10 %, 20 %, 35 %.
ACTION_HEAD_SIZES_V2 = (
    len(ACTION_TYPES),
    len(WIDTH_PCTS_V2),
    len(SIDE_FRACTIONS),
    len(SHAPES),
)
"""Tailles des 4 tetes quand `EnvConfig.widths_v2=True` : (3, 8, 5, 3)."""

# Fenetre de bins transmise a `FeatureExtractorV2`. Les features de concentration
# (liq_near_frac) utilisent un rayon de 10 bins ; au-dela de cette fenetre,
# `liq_hhi` et `liq_total_value_log` deviennent des mesures locales.
FEATURES_V2_BIN_RADIUS = 128


def action_head_sizes(cfg: "EnvConfig") -> tuple[int, ...]:
    """Tailles des tetes d'action pour une configuration donnee."""
    if cfg.heads_v2:
        return FACTORIZED_HEAD_SIZES
    widths = len(WIDTH_PCTS_V2) if cfg.widths_v2 else len(WIDTH_PCTS)
    return (len(ACTION_TYPES), widths, len(SIDE_FRACTIONS), len(SHAPES))


def width_pcts(cfg: "EnvConfig") -> tuple[float | None, ...]:
    """Largeurs actives (v1 ou v2). La valeur `None` signifie "1 bin"."""
    return WIDTH_PCTS_V2 if (cfg.widths_v2 or cfg.heads_v2) else WIDTH_PCTS


def _width_label(pct: float | None) -> str:
    if pct is None:
        return "1_bin"
    return f"{pct * 100:g}pct"


def _action_feature_names(cfg: "EnvConfig") -> tuple[str, ...]:
    """Noms des one-hot d'action, dans l'ordre du vecteur d'observation."""
    labels = WIDTH_LABELS_V2 if (cfg.widths_v2 or cfg.heads_v2) else tuple(
        _width_label(pct) for pct in WIDTH_PCTS
    )
    clean = tuple(label.replace(" ", "_").replace("%", "pct") for label in labels)
    names: list[str] = []
    if cfg.heads_v2:
        names.extend(f"action_kind_{kind.value}" for kind in ACTION_KINDS)
        names.extend(f"action_slot_{index}" for index in range(FACTORIZED_HEAD_SIZES[1]))
        names.extend(f"action_width_{label}" for label in clean)
        names.extend(f"action_side_{frac:g}" for frac in SIDE_FRACTIONS)
        names.extend(f"action_shape_{shape}" for shape in SHAPES)
        names.extend(
            f"action_allocation_{frac:g}" for frac in ALLOCATION_FRACTIONS
        )
        names.extend(f"action_fraction_{frac:g}" for frac in WITHDRAW_FRACTIONS)
        return tuple(names)
    names.extend(f"action_type_{name}" for name in ACTION_TYPES)
    names.extend(f"action_width_{label}" for label in clean)
    names.extend(f"action_side_{frac:g}" for frac in SIDE_FRACTIONS)
    names.extend(f"action_shape_{shape}" for shape in SHAPES)
    return tuple(names)


def feature_names_for(cfg: "EnvConfig") -> tuple[str, ...]:
    """Noms des colonnes de `window()` pour une configuration donnee."""
    names: list[str] = list(FEATURE_NAMES)
    if cfg.features_v2:
        names.extend(FEATURE_NAMES_V2)
    names.extend(_action_feature_names(cfg))
    return tuple(names)


def feature_dim(cfg: "EnvConfig") -> int:
    """Dimension d'entree du transformer pour une configuration donnee."""
    return len(feature_names_for(cfg))


@dataclass(frozen=True)
class EnvConfig:
    decisions: int = 288
    minutes_per_decision: int = 5
    ctx: int = 64
    capital_sol: tuple[float, float] = (5.0, 50.0)
    tvl_sol: tuple[float, float] = (20.0, 500.0)
    turnover: tuple[float, float] = (4.0, 40.0)
    retail_rate: tuple[float, float] = (1.0, 8.0)
    priority_micro: tuple[float, float] = (1e4, 3e6)
    gas_sol: float = 0.5
    max_bins: int = MAX_BINS
    in_range_bonus: float = 0.0
    out_of_range_penalty: float = 0.0
    reposition_penalty: float = 0.0
    flat_penalty: float = 0.0
    wallet_drawdown_penalty: float = 0.0
    wallet_terminal_penalty: float = 0.0
    bg_refresh_minutes: tuple[int, ...] = (60, 240)
    token_decimals: int = 6
    mean_reversion_prob: float = 0.0
    market_kind: str = "svj"
    mirror: bool = False
    market_path: object | None = None
    pool_params_override: object | None = None
    tvl_sol_fixed: float | None = None
    turnover_fixed: float | None = None
    capital_sol_fixed: float | None = None
    p0_sol_fixed: float | None = None
    retail_rate_fixed: float | None = None
    priority_micro_fixed: int | None = None
    existing_bin_arrays: tuple[int, ...] = ()
    real_bins: object | None = None
    synthetic_bg: bool = True
    observed_fee_rate: float | None = None
    observed_volume_sol: object | None = None
    observed_swaps: object | None = None
    # Simulation fidele : volumes/swaps reels par barre de 5 min (288 valeurs).
    # Si fournis, _simulate_interval les utilise au lieu du Poisson retail.
    sim_volume_sol: object | None = None
    sim_swaps: object | None = None
    # Recompense : voir la docstring du module pour les formules.
    reward_mode: str = "hedged"  # hedged | pnl | breakeven
    breakeven_basis: str = "net"  # net (frais - couts - IL) | pnl (vs HODL)
    negative_penalty: float = 0.0  # cout par nouveau point de % sous zero
    drawdown_penalty: float = 0.0  # cout par nouveau point de % de drawdown
    terminal_penalty: float = 0.0  # cout par point de % sous zero en fin d'episode
    breakeven_bonus: float = 0.0  # bonus unique au premier retour au-dessus de zero
    loss_penalty_coef: float = 0.0  # capital_pct : penalite par point de perte par bar
    breakeven_gate: bool = False  # stop-loss : bloque ouvertures/repositions
    gate_threshold_pct: float = -5.0  # seuil du gate, en % de h0
    gate_action: str = "withdraw"  # withdraw | keep
    # Layout des observations et de l'espace d'action.
    features_v2: bool = False  # ajoute les 46 features de features_v2.py
    widths_v2: bool = False  # 8 largeurs : 1 bin, 0.5 %, ..., 35 %
    heads_v2: bool = False  # 7 tetes : kind, slot, width, side, shape, allocation, fraction
    # Modele d'execution (priority fee, slippage, echecs, claim) dans les hooks d'action.
    execution_model: bool = False
    execution_failure_probability: float = 0.0  # 0 = entrainement stable
    execution_slippage_bps: float = 10.0
    execution_retry_attempts: int = 2
    execution_charge_fee_on_failure: bool = True
    # Tete auxiliaire predictive : `info` expose `price`, `tvl_sol` et `bin_step`
    # a chaque decision pour construire les labels futurs dans ppo.collect_rollouts.
    # La tete et la loss sont activees par `TrainConfig.predictive_head`.
    predictive_head: bool = False

    def __post_init__(self) -> None:
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode inconnu: {self.reward_mode!r} (attendu: {REWARD_MODES})")
        if self.breakeven_basis not in BREAKEVEN_BASES:
            raise ValueError(f"breakeven_basis inconnu: {self.breakeven_basis!r} (attendu: {BREAKEVEN_BASES})")
        if self.gate_action not in GATE_ACTIONS:
            raise ValueError(f"gate_action inconnu: {self.gate_action!r} (attendu: {GATE_ACTIONS})")
        for name in ("negative_penalty", "drawdown_penalty", "terminal_penalty", "breakeven_bonus", "loss_penalty_coef"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} doit etre >= 0")
        if not 0.0 <= self.execution_failure_probability <= 1.0:
            raise ValueError("execution_failure_probability doit etre dans [0, 1]")
        if not 0.0 <= self.execution_slippage_bps <= 10_000.0:
            raise ValueError("execution_slippage_bps doit etre dans [0, 10_000]")
        if not 0 <= self.execution_retry_attempts <= 10:
            raise ValueError("execution_retry_attempts doit etre dans [0, 10]")


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def bin_of_price(price_raw: float, bin_step: int) -> int:
    return int(math.floor(math.log(price_raw) / math.log1p(bin_step / 1e4)))


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class LPEnv:
    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng()
        self.decision = 0
        self.last_info: dict = {}
        # Optionnel (inference/visualisation) : capture l'etat juste apres
        # l'action et avant la simulation de l'intervalle. Desactive par defaut,
        # donc aucun cout pour l'entrainement.
        self.capture_after_action = False
        self.last_after_action: dict | None = None
        self.snapshot: tuple[float, float, float, float] | None = None
        self.position: Position | None = None
        self.bg: Position | None = None
        # Etat cumulatif de la recompense (reinitialise dans reset()).
        self.cum_fees = 0.0
        self.cum_costs = 0.0
        self.cum_net = 0.0
        self.cum_il = 0.0
        self.peak_net = 0.0
        self.drawdown = 0.0
        self.max_drawdown = 0.0
        self.negative_steps = 0
        self.time_to_breakeven = -1
        self.breakeven_hit = False
        self.gated = False
        self._prev_gas_rent = 0
        self._fees_flow = 0.0
        self._costs_flow = 0.0
        self._prev_neg_depth = 0.0
        self._prev_drawdown = 0.0
        self._was_negative = False
        # Layout (recalcule dans reset si la config change, ex. HardTokenEnv).
        self._configure_layout()
        self.feature_extractor_v2: FeatureExtractorV2 | None = None
        self.exec_cfg: ExecutionConfig | None = None
        self.exec_rng = np.random.default_rng()
        self.last_exec: ExecutionResult | None = None
        self.last_claim_exec: ExecutionResult | None = None
        self._last_entry_cost_sol = 0.0

    def _configure_layout(self) -> None:
        """Met a jour les dimensions d'observation et d'action depuis la config."""
        self.action_head_sizes = action_head_sizes(self.cfg)
        self.width_pcts = width_pcts(self.cfg)
        self.feature_names = feature_names_for(self.cfg)
        self.n_features = len(self.feature_names)

    def _build_execution_config(self) -> ExecutionConfig:
        """Construit la config d'execution depuis `EnvConfig` et le `FeeModel` courant."""
        cfg = self.cfg
        base = ExecutionConfig.from_env(self)
        return replace(
            base,
            slippage_bps=cfg.execution_slippage_bps,
            max_slippage_bps=max(100.0, cfg.execution_slippage_bps),
            failure_probability=cfg.execution_failure_probability,
            retry_attempts=cfg.execution_retry_attempts,
            charge_fee_on_failure=cfg.execution_charge_fee_on_failure,
        )

    @property
    def alpha_fast(self) -> float:
        return 0.5 ** (1.0 / 6.0)

    @property
    def alpha_slow(self) -> float:
        return 0.5 ** (1.0 / 48.0)

    def reset(self, seed: int | None = None) -> np.ndarray:
        cfg = self.cfg
        self._configure_layout()
        rng = np.random.default_rng(seed)
        self.rng = rng
        minutes = cfg.decisions * cfg.minutes_per_decision
        if cfg.market_path is not None:
            self.market = cfg.market_path
            assert len(self.market.log_price) >= minutes + 1
            assert len(self.market.activity) >= minutes
        elif cfg.market_kind == "garch":
            self.market = sample_garch(rng, minutes)
        else:
            self.market = sample_market(rng, minutes, mean_reversion_prob=cfg.mean_reversion_prob)
            if cfg.mirror:
                self.market = mirror_path(self.market)
        if cfg.pool_params_override is not None:
            self.params = cfg.pool_params_override
            self.preset = PRESETS[0]
        else:
            self.preset = PRESETS[int(rng.integers(len(PRESETS)))]
            self.params = self.preset.params()
        priority = cfg.priority_micro_fixed if cfg.priority_micro_fixed is not None else int(_log_uniform(rng, *cfg.priority_micro))
        self.fees = FeeModel(priority_micro_lamports_per_cu=priority)
        self.tvl_sol = cfg.tvl_sol_fixed if cfg.tvl_sol_fixed is not None else _log_uniform(rng, *cfg.tvl_sol)
        self.capital_sol = cfg.capital_sol_fixed if cfg.capital_sol_fixed is not None else _log_uniform(rng, *cfg.capital_sol)
        self.exec_cfg = self._build_execution_config() if cfg.execution_model else None
        self.exec_rng = np.random.default_rng(
            None if seed is None else int(seed) + 1_000_003
        )
        self.last_exec = None
        self.last_claim_exec = None
        self.feature_extractor_v2 = (
            FeatureExtractorV2(
                FeatureConfigV2(
                    bars_per_day=max(1, MINUTES_PER_DAY // max(1, cfg.minutes_per_decision)),
                    seconds_per_bar=float(cfg.minutes_per_decision * 60),
                ),
                default_capital_sol=self.capital_sol,
            )
            if cfg.features_v2
            else None
        )
        self._last_entry_cost_sol = 0.0
        p0_sol = cfg.p0_sol_fixed if cfg.p0_sol_fixed is not None else _log_uniform(rng, *P0_SOL_RANGE)
        self.p0_raw = p0_sol * 10 ** (9 - cfg.token_decimals)

        self.pool = LbPool(self.params, bin_of_price(self.p0_raw, self.params.bin_step), now=0)
        self.bin_arrays_init: set[int] = set(cfg.existing_bin_arrays)
        self.bg = None
        if cfg.real_bins:
            for key, (amount_x, amount_y, supply) in cfg.real_bins.items():
                bin_id = int(key)
                current = self.pool.bin(bin_id)
                current.amount_x = int(amount_x)
                current.amount_y = int(amount_y)
                current.liquidity_supply = int(supply)
                self.pool.reserve_x += current.amount_x
                self.pool.reserve_y += current.amount_y
                self.bin_arrays_init.add(bin_id // 70)
            if cfg.synthetic_bg:
                self.bg_x = int(self.tvl_sol * LAMPORTS_PER_SOL / 2 / self.p0_raw)
                self.bg_y = int(self.tvl_sol * LAMPORTS_PER_SOL / 2)
                if self.bg_x > 0 or self.bg_y > 0:
                    self._recenter_background()
                    self.bg_refresh = int(rng.choice(cfg.bg_refresh_minutes))
                else:
                    self.bg_refresh = 10**9
            else:
                self.bg_x = 0
                self.bg_y = 0
                self.bg_refresh = 10**9
        else:
            self.bg_x = int(self.tvl_sol * LAMPORTS_PER_SOL / 2 / self.p0_raw)
            self.bg_y = int(self.tvl_sol * LAMPORTS_PER_SOL / 2)
            self._recenter_background()
            self.bg_refresh = int(rng.choice(cfg.bg_refresh_minutes))

        half = self.capital_sol / 2 * LAMPORTS_PER_SOL
        self.x0 = int(half / self.p0_raw)
        self.y0 = int(half)
        self.gas0 = int(cfg.gas_sol * LAMPORTS_PER_SOL)
        self.gas = self.gas0
        self.wallet_x = self.x0
        self.wallet_y = self.y0
        self.position = None
        self.rent_locked = 0
        self.closed_fee_x = 0
        self.closed_fee_y = 0
        self.h0 = self.x0 * self.p0_raw + self.y0 + self.gas0
        self.wallet_peak = float(self.h0)
        self.wallet_dd = 0.0
        self._prev_wallet_dd = 0.0
        self.prev_earned_x = 0
        self.prev_earned_y = 0
        self.prev_pool_log = math.log(self.pool.price_float())
        self.vol_fast_var = 0.0
        self.vol_slow_var = 0.0
        self.since_reposition = 0
        self.repositions = 0
        self.last_action = (0,) * len(self.action_head_sizes)
        self.decision = 0

        turnover = cfg.turnover_fixed if cfg.turnover_fixed is not None else _log_uniform(rng, *cfg.turnover)
        volume_per_minute = turnover * self.tvl_sol / MINUTES_PER_DAY
        self.retail_rate = cfg.retail_rate_fixed if cfg.retail_rate_fixed is not None else _log_uniform(rng, *cfg.retail_rate)
        self.size_median = volume_per_minute / (self.retail_rate * math.exp(0.5))

        self._reset_reward_state()
        self._feats = [self._measure(0.0, 0)]
        self.last_info.update(self._reward_info())
        self.last_info["gated"] = False
        self.last_info["gate_blocked"] = False
        return self.window()

    def _reset_reward_state(self) -> None:
        """Remet a zero le suivi cumulatif (frais, couts, IL, drawdown, gate)."""
        self.cum_fees = 0.0
        self.cum_costs = 0.0
        self.cum_net = 0.0
        self.cum_il = 0.0
        self.peak_net = 0.0
        self.drawdown = 0.0
        self.max_drawdown = 0.0
        self.negative_steps = 0
        self.time_to_breakeven = -1
        self.breakeven_hit = False
        self.gated = False
        self._prev_gas_rent = self.gas + self.rent_locked
        self._fees_flow = 0.0
        self._costs_flow = 0.0
        self._prev_neg_depth = 0.0
        self._prev_drawdown = 0.0
        self._was_negative = False

    def window(self) -> np.ndarray:
        ctx = self.cfg.ctx
        feats = self._feats[-ctx:]
        stacked = np.zeros((ctx, self.n_features), dtype=np.float32)
        stacked[ctx - len(feats):] = np.stack(feats)
        return stacked

    def capture_state(self) -> dict:
        """Snapshot de l'etat courant (wallet, position, frais en attente).

        Utilise par l'interface d'inference pour valoriser la position bougie
        par bougie sans attendre la fin de l'intervalle horaire. N'a aucun effet
        sur l'environnement (lectures pures).
        """
        position = self.position
        pos_x = pos_y = pend_x = pend_y = 0
        lower_bin = upper_bin = None
        if position is not None:
            pos_x, pos_y = position.amounts(self.pool)
            pend_x, pend_y = position.peek_pending_fees(self.pool)
            lower_bin = position.lower_bin_id
            upper_bin = position.upper_bin_id
        return {
            "wallet_x": int(self.wallet_x),
            "wallet_y": int(self.wallet_y),
            "gas": int(self.gas),
            "rent_locked": int(self.rent_locked),
            "pos_x": int(pos_x),
            "pos_y": int(pos_y),
            "pend_x": int(pend_x),
            "pend_y": int(pend_y),
            "lower_bin": lower_bin,
            "upper_bin": upper_bin,
            "has_position": position is not None,
            "active_bin": int(self.pool.active_id),
        }

    def step(self, action) -> tuple[np.ndarray, float, bool, dict]:
        if self.cfg.heads_v2:
            raise RuntimeError("EnvConfig.heads_v2=True: utiliser step_v2(action7)")
        a_type, a_width, a_side, a_shape = (int(v) for v in action)
        cfg = self.cfg
        requested = a_type
        gated = self.gated
        self.last_exec = None
        self.last_claim_exec = None
        a_type, gate_blocked = self._gate_action(a_type)
        executed = self._apply_action(a_type, a_width, a_side, a_shape)
        volume_sol, swaps = self._simulate_interval()
        bar = self.decision
        flow_sol = volume_sol
        flow_swaps = swaps
        if cfg.observed_volume_sol is not None:
            flow_sol = float(cfg.observed_volume_sol[bar])
        if cfg.observed_swaps is not None:
            flow_swaps = int(cfg.observed_swaps[bar])
        self.decision += 1
        self.last_action = (a_type, a_width, a_side, a_shape)
        previous = self.snapshot
        self._feats.append(self._measure(volume_sol, swaps, flow_sol, flow_swaps))
        done = self.decision >= cfg.decisions
        reward = self._settle_reward(previous, executed, done)
        self.last_info["gated"] = gated
        self.last_info["gate_blocked"] = gate_blocked
        self.last_info["action_type"] = a_type
        self.last_info["requested_action_type"] = requested
        return self.window(), reward, done, self.last_info

    def step_v2(self, action: Action | Sequence[int]) -> tuple[np.ndarray, float, bool, dict]:
        """Pas d'environnement avec l'espace d'action v2 a 7 tetes.

        L'env reste mono-position pour ce premier run : la tete ``slot`` est
        apprise mais le slot 1 n'est pas encore materialise (les labels oracle
        utilisent slot=0). L'allocation et le retrait partiel sont, eux, actifs.
        """
        if not isinstance(action, Action):
            action = action_from_heads(tuple(int(value) for value in action))
        cfg = self.cfg
        gated = self.gated
        gate_blocked = False
        a_type = KEEP
        if action.kind is ActionKind.OPEN_REPOSITION:
            a_type = REPOSITION
        elif action.kind in (ActionKind.WITHDRAW_PARTIAL, ActionKind.WITHDRAW_TOTAL):
            a_type = WITHDRAW
        effective, gate_blocked = self._gate_action(a_type)
        if gate_blocked:
            action = withdraw_total() if effective == WITHDRAW else keep()

        executed = False
        if action.kind is ActionKind.OPEN_REPOSITION:
            plan = action.plan
            assert plan is not None
            executed = self._apply_action(
                REPOSITION,
                plan.width,
                SIDE_FRACTIONS.index(plan.side),
                SHAPES.index(plan.shape),
                allocation=plan.allocation,
            )
        elif action.kind is ActionKind.WITHDRAW_TOTAL:
            executed = self._apply_action(WITHDRAW, 0, 0, 0)
        elif action.kind is ActionKind.WITHDRAW_PARTIAL:
            executed = self._apply_withdraw_partial(action.slot, action.fraction)

        # Etat au debut de l'intervalle, apres l'action : permet a l'interface
        # d'inference de valoriser la position sur les 12 bougies de l'heure.
        after_action = self.capture_state() if self.capture_after_action else None

        volume_sol, swaps = self._simulate_interval()
        bar = self.decision
        flow_sol = volume_sol
        flow_swaps = swaps
        if cfg.observed_volume_sol is not None:
            flow_sol = float(cfg.observed_volume_sol[bar])
        if cfg.observed_swaps is not None:
            flow_swaps = int(cfg.observed_swaps[bar])
        self.decision += 1
        heads = head_indices(action)
        self.last_action = heads
        previous = self.snapshot
        self._feats.append(self._measure(volume_sol, swaps, flow_sol, flow_swaps))
        done = self.decision >= cfg.decisions
        reward = self._settle_reward(previous, executed, done)
        self.last_info["gated"] = gated
        self.last_info["gate_blocked"] = gate_blocked
        self.last_info["action_type"] = a_type
        self.last_info["requested_action_type"] = a_type
        self.last_info["action_v2"] = heads
        self.last_info["executed_v2"] = bool(executed)
        if after_action is not None:
            self.last_after_action = after_action
            self.last_info["after_action"] = after_action
        return self.window(), reward, done, self.last_info

    def _apply_withdraw_partial(self, slot: int, fraction: float) -> bool:
        """Retrait partiel du slot unique (slot 1 reserve pour la phase 2)."""
        position = self.position
        if position is None:
            return False
        ox, oy = position.withdraw_fraction(self.pool, fraction)
        fx, fy = position.claim_fees(self.pool)
        self.wallet_x += ox + fx
        self.wallet_y += oy + fy
        if not any(position.shares):
            self.gas += POSITION_RENT - self.fees.close_cost()
            self.rent_locked -= POSITION_RENT
            self.closed_fee_x += position.claimed_x
            self.closed_fee_y += position.claimed_y
            self.position = None
            self._last_entry_cost_sol = 0.0
        return True

    def _gate_action(self, a_type: int) -> tuple[int, bool]:
        """Applique le stop-loss : bloque ouvertures/repositions sous le seuil.

        Le gate ne s'active que si `breakeven_gate=True` et si le net cumule (ou le PnL
        vs HODL selon `breakeven_basis`) est sous `gate_threshold_pct`. Une position
        ouverte est alors fermee (meme si la politique demande `keep`) si
        `gate_action="withdraw"` ; sinon l'action est remplacee par `keep`. Sans
        position, toute ouverture/reposition est bloquee. Retourne
        (action effective, action bloquee).
        """
        if not self.gated:
            return a_type, False
        if self.position is not None:
            if self.cfg.gate_action == "withdraw":
                return WITHDRAW, a_type != WITHDRAW
            if a_type == REPOSITION:
                return KEEP, True
            return a_type, False
        if a_type == REPOSITION:
            return KEEP, True
        return a_type, False

    def _basis_pct(self) -> float:
        """Net cumule utilise par le gate et les penalites, en % du capital initial."""
        if self.cfg.breakeven_basis == "net":
            return 100.0 * self.cum_net / self.h0
        return 100.0 * float(self.snapshot[3])

    def _interval_in_range_frac(self) -> float | None:
        """Fraction des minutes du dernier intervalle passees dans le range.

        Retourne ``None`` si aucune position n'etait ouverte pendant l'intervalle
        (flat) : dans ce cas la reward d'uptime est neutre.
        """
        if self.position is None:
            return None
        minutes = int(self.cfg.minutes_per_decision)
        start = (self.decision - 1) * minutes
        end = self.decision * minutes
        if start < 0 or end <= start:
            return None
        lower = self.pool.price(self.position.lower_bin_id) / float(1 << SCALE_OFFSET)
        upper = self.pool.price(self.position.upper_bin_id + 1) / float(1 << SCALE_OFFSET)
        n = 0
        inside = 0
        limit = min(end, len(self.market.log_price))
        for minute in range(start, limit):
            price = self.p0_raw * math.exp(self.market.log_price[minute])
            n += 1
            if lower <= price <= upper:
                inside += 1
        return inside / n if n else None

    def _reward_info(self) -> dict:
        """Metriques cumulatives exposees dans `info` (pourcentages du capital initial)."""
        return {
            "cum_fees_sol": self.cum_fees / LAMPORTS_PER_SOL,
            "cum_costs_sol": self.cum_costs / LAMPORTS_PER_SOL,
            "cum_il_sol": self.cum_il / LAMPORTS_PER_SOL,
            "cum_net_sol": self.cum_net / LAMPORTS_PER_SOL,
            "cum_fees_pct": 100.0 * self.cum_fees / self.h0,
            "cum_costs_pct": 100.0 * self.cum_costs / self.h0,
            "cum_il_pct": 100.0 * self.cum_il / self.h0,
            "cum_net_pct": 100.0 * self.cum_net / self.h0,
            "cum_pnl_pct": 100.0 * float(self.snapshot[3]) if self.snapshot is not None else 0.0,
            "peak_net_pct": self.peak_net,
            "drawdown_pct": self.drawdown,
            "max_drawdown_pct": self.max_drawdown,
            "negative_steps": self.negative_steps,
            "time_to_breakeven": self.time_to_breakeven,
            "breakeven_hit": self.breakeven_hit,
            "gate_active": self.gated,
        }

    def _settle_reward(self, previous: tuple[float, float, float, float], executed: bool, done: bool) -> float:
        """Met a jour le suivi cumulatif puis calcule la recompense du pas.

        Formules (en % du capital initial h0) :
          hedged_t   = 100 * (dEquity - tokens_{t-1} * dPrix) / h0
          pnl_t      = 100 * (D_t - D_{t-1})
          net_t      = cum_fees - cum_costs - cum_il  (identite : net_t = cum_hedged)
          r_t = base_t - lambda_neg * d(neg_depth) - lambda_dd * d(drawdown)
                + bonus * 1[retour a l'equilibre] - lambda_term * neg_depth_T
        """
        cfg = self.cfg
        equity, _, price, D = self.snapshot
        prev_equity, prev_tokens, prev_price, prev_D = previous
        hedged_flow = equity - prev_equity - prev_tokens * (price - prev_price)
        hedged_pct = 100.0 * hedged_flow / self.h0
        pnl_pct = 100.0 * (D - prev_D)
        # Rendement de la bougie sur le capital courant (pas en $, pas vs HODL).
        capital_pct = 100.0 * (equity / prev_equity - 1.0) if prev_equity > 0 else 0.0
        loss_pct = max(0.0, -capital_pct)

        self.cum_fees += self._fees_flow
        self.cum_costs += self._costs_flow
        self.cum_net += hedged_flow
        self.cum_il = self.cum_fees - self.cum_costs - self.cum_net

        basis_pct = self._basis_pct()
        neg_depth = max(0.0, -basis_pct)
        neg_inc = max(0.0, neg_depth - self._prev_neg_depth)
        self.peak_net = max(self.peak_net, basis_pct)
        self.drawdown = max(0.0, self.peak_net - basis_pct)
        dd_inc = max(0.0, self.drawdown - self._prev_drawdown)
        self.max_drawdown = max(self.max_drawdown, self.drawdown)
        negative = basis_pct < -SIGN_EPS_PCT
        self.negative_steps += int(negative)

        bonus = 0.0
        if basis_pct >= -SIGN_EPS_PCT and self._was_negative and not self.breakeven_hit:
            self.breakeven_hit = True
            self.time_to_breakeven = self.decision
            bonus = cfg.breakeven_bonus
        if negative:
            self._was_negative = True
        self._prev_neg_depth = neg_depth
        self._prev_drawdown = self.drawdown

        if cfg.reward_mode == "hedged":
            base = hedged_pct
        elif cfg.reward_mode == "pnl":
            base = pnl_pct
        elif cfg.reward_mode == "capital_pct":
            base = capital_pct
        else:
            base = hedged_pct if cfg.breakeven_basis == "net" else pnl_pct
        loss_penalty = -cfg.loss_penalty_coef * loss_pct
        penalty_negative = -cfg.negative_penalty * neg_inc
        penalty_drawdown = -cfg.drawdown_penalty * dd_inc
        penalty_terminal = -cfg.terminal_penalty * neg_depth if done else 0.0
        step_hours = float(cfg.minutes_per_decision) / 60.0
        uptime_frac = self._interval_in_range_frac()
        uptime_reward = 0.0
        if uptime_frac is not None:
            uptime_reward = (
                cfg.in_range_bonus * uptime_frac
                - cfg.out_of_range_penalty * (1.0 - uptime_frac)
            ) * step_hours
        action_penalty = -cfg.reposition_penalty if executed else 0.0
        flat_reward = (-cfg.flat_penalty * step_hours) if self.position is None else 0.0
        wallet_dd_inc = max(0.0, self.wallet_dd - self._prev_wallet_dd)
        wallet_dd_penalty = -cfg.wallet_drawdown_penalty * wallet_dd_inc
        wallet_term_penalty = -cfg.wallet_terminal_penalty * self.wallet_dd if done else 0.0
        self._prev_wallet_dd = self.wallet_dd
        reward = (
            base + loss_penalty + penalty_negative + penalty_drawdown + bonus
            + penalty_terminal + uptime_reward + action_penalty + flat_reward
            + wallet_dd_penalty + wallet_term_penalty
        )

        self.gated = bool(cfg.breakeven_gate and basis_pct < cfg.gate_threshold_pct - SIGN_EPS_PCT)
        self.last_info.update({
            "reward": reward,
            "reward_base": base,
            "reward_pnl": pnl_pct,
            "reward_hedged": hedged_pct,
            "reward_capital_pct": capital_pct,
            "loss_pct": loss_pct,
            "loss_penalty": loss_penalty,
            "penalty_negative": penalty_negative,
            "penalty_drawdown": penalty_drawdown,
            "penalty_terminal": penalty_terminal,
            "breakeven_bonus": bonus,
            "uptime_frac": uptime_frac,
            "uptime_reward": uptime_reward,
            "action_penalty": action_penalty,
            "flat_reward": flat_reward,
            "wallet_dd_pct": self.wallet_dd,
            "wallet_dd_penalty": wallet_dd_penalty,
            "wallet_term_penalty": wallet_term_penalty,
            "position_frac": 0.0 if self.position is None else 1.0,
            "executed": executed,
            **self._reward_info(),
        })
        return reward

    def _p_ext_raw(self, minute: int) -> float:
        return self.p0_raw * math.exp(self.market.log_price[minute])

    def _width_bins(self, index: int) -> int:
        """Traduit une largeur en bins.

        En mode v1 (defaut), la largeur minimale est 2 bins, comportement historique.
        En mode `widths_v2`, l'index 0 vaut exactement 1 bin et les pourcentages
        suivent ``ceil(log1p(pct) / log1p(bin_step / 1e4))`` (0.5 % = 3 bins sur GTA6).
        """
        pct = self.width_pcts[index]
        if pct is None:
            return 1
        step = math.log1p(self.params.bin_step / 1e4)
        needed = math.ceil(math.log1p(pct) / step)
        minimum = 1 if self.cfg.widths_v2 else 2
        cap = max(1, min(MAX_BINS, int(self.cfg.max_bins)))
        return max(minimum, min(cap, needed))

    def _range_bounds(self, width: int, frac: float) -> tuple[int, int]:
        active = self.pool.active_id
        if frac == 0.0:
            return active + 1, active + width
        if frac == 1.0:
            return active - width, active - 1
        n_below = max(1, int(round(frac * width)))
        n_above = width - n_below
        return active - n_below + 1, active + n_above

    def _new_bin_arrays(self, lower: int, upper: int) -> list[int]:
        indices = range(bin_array_index(lower), bin_array_index(upper) + 1)
        return [i for i in indices if i not in self.bin_arrays_init]

    def _apply_action(
        self,
        a_type: int,
        a_width: int,
        a_side: int,
        a_shape: int,
        allocation: float = 1.0,
    ) -> bool:
        if a_type == 0:
            return False
        if self.exec_cfg is not None and allocation != 1.0:
            raise ValueError("allocation != 1.0 n'est pas supportee avec execution_model")
        if self.exec_cfg is not None:
            return self._apply_action_execution(a_type, a_width, a_side, a_shape)
        fees = self.fees
        has_position = self.position is not None
        refund = POSITION_RENT if has_position else 0
        close_cost = fees.close_cost() if has_position else 0
        new_arrays: list[int] = []
        open_cost = 0
        if a_type == 1:
            width = self._width_bins(a_width)
            lower, upper = self._range_bounds(width, SIDE_FRACTIONS[a_side])
            new_arrays = self._new_bin_arrays(lower, upper)
            open_cost = fees.open_cost() + POSITION_RENT + len(new_arrays) * (
                BIN_ARRAY_RENT + fees.bin_array_cost()
            )
        if self.gas + refund < close_cost + open_cost:
            return False
        if has_position:
            self._close_position()
        if a_type == 2:
            return has_position
        frac = SIDE_FRACTIONS[a_side]
        alloc = float(allocation)
        if not 0.0 <= alloc <= 1.0:
            raise ValueError(f"allocation doit etre dans [0, 1], recu {allocation!r}")
        dx = int(self.wallet_x * alloc) if frac < 1.0 else 0
        dy = int(self.wallet_y * alloc) if frac > 0.0 else 0
        if dx == 0 and dy == 0:
            return has_position
        position = Position.open(lower, width)
        used_x, used_y = position.deposit(self.pool, dx, dy, SHAPES[a_shape])
        if used_x == 0 and used_y == 0:
            return has_position
        self.wallet_x -= used_x
        self.wallet_y -= used_y
        self.position = position
        self.rent_locked += POSITION_RENT
        self.gas -= open_cost
        self.bin_arrays_init.update(new_arrays)
        self.repositions += 1
        self.since_reposition = 0
        self._last_entry_cost_sol = open_cost / LAMPORTS_PER_SOL
        return True

    def _apply_action_execution(self, a_type: int, a_width: int, a_side: int, a_shape: int) -> bool:
        """Applique une action en tarifant l'execution reelle.

        Le bundle est traite comme atomique : en cas d'echec, aucun changement de
        position n'est conserve, mais les frais des tentatives restent dus si
        `execution_charge_fee_on_failure=True`. Un reposition est tarife comme un
        bundle unique (`simulate_reposition`), ce qui modelise le claim des frais
        puis leur redepot (claim-compound). Un withdraw ferme la position et
        reclame les frais (`simulate_withdraw`).
        """
        if a_type == 0:
            return False
        exec_cfg = self.exec_cfg
        if exec_cfg is None:  # pragma: no cover - appele uniquement si configure
            return self._apply_action(a_type, a_width, a_side, a_shape)
        cfg = self.cfg
        has_position = self.position is not None
        minute = self.decision * cfg.minutes_per_decision
        timestamp = float(minute * 60)
        width = lower = upper = 0
        new_arrays: list[int] = []
        if a_type == 1:
            width = self._width_bins(a_width)
            lower, upper = self._range_bounds(width, SIDE_FRACTIONS[a_side])
            new_arrays = self._new_bin_arrays(lower, upper)

        # Estimation deterministe avant de consommer le RNG d'execution. Avec des
        # echecs possibles, on provisionne la priority fee du dernier retry.
        retry_factor = (
            exec_cfg.retry_priority_multiplier ** exec_cfg.retry_attempts
            if exec_cfg.failure_probability > 0.0
            else 1.0
        )
        if a_type == 2:
            estimated = estimate_fee_lamports(
                exec_cfg,
                ExecutionAction.WITHDRAW,
                priority_multiplier=retry_factor,
            ) - POSITION_RENT
        elif has_position:
            estimated = (
                estimate_fee_lamports(
                    exec_cfg,
                    ExecutionAction.REPOSITION,
                    len(new_arrays),
                    priority_multiplier=retry_factor,
                )
                + len(new_arrays) * BIN_ARRAY_RENT
            )
        else:
            estimated = (
                estimate_fee_lamports(
                    exec_cfg,
                    ExecutionAction.OPEN,
                    len(new_arrays),
                    priority_multiplier=retry_factor,
                )
                + POSITION_RENT
                + len(new_arrays) * BIN_ARRAY_RENT
            )
        if self.gas < estimated:
            return False

        if a_type == 2:
            if not has_position or self.position is None:
                return False
            result = simulate_withdraw(
                exec_cfg,
                position_notional_lamports(self.position, self.pool),
                rng=self.exec_rng,
                timestamp=timestamp,
            )
            self.last_exec = result
            if not result.success:
                self.gas -= result.cost_lamports
                return False
            gas_before, rent_before = self.gas, self.rent_locked
            self._close_position()
            self.gas = gas_before - result.cash_cost_lamports
            self.rent_locked = rent_before - result.rent_refunded_lamports
            return True

        if has_position and self.position is not None:
            result = simulate_reposition(
                exec_cfg,
                position_notional_lamports(self.position, self.pool),
                len(new_arrays),
                rng=self.exec_rng,
                timestamp=timestamp,
            )
        else:
            frac = SIDE_FRACTIONS[a_side]
            dx = self.wallet_x if frac < 1.0 else 0
            dy = self.wallet_y if frac > 0.0 else 0
            notional = int(dx * self._p_ext_raw(minute)) + dy
            result = simulate_open(
                exec_cfg,
                notional,
                len(new_arrays),
                rng=self.exec_rng,
                timestamp=timestamp,
            )
        self.last_exec = result
        if not result.success:
            self.gas -= result.cost_lamports
            return False

        gas_before, rent_before = self.gas, self.rent_locked
        if has_position:
            self._close_position()
        frac = SIDE_FRACTIONS[a_side]
        dx = self.wallet_x if frac < 1.0 else 0
        dy = self.wallet_y if frac > 0.0 else 0
        if dx == 0 and dy == 0:
            # Aucun montant a deposer : le reposition a quand meme ferme le slot.
            close_only = estimate_fee_lamports(exec_cfg, ExecutionAction.WITHDRAW) - POSITION_RENT
            self.gas = gas_before - close_only
            self.rent_locked = rent_before - (POSITION_RENT if has_position else 0)
            return has_position
        position = Position.open(lower, width)
        used_x, used_y = position.deposit(self.pool, dx, dy, SHAPES[a_shape])
        if used_x == 0 and used_y == 0:
            close_only = estimate_fee_lamports(exec_cfg, ExecutionAction.WITHDRAW) - POSITION_RENT
            self.gas = gas_before - close_only
            self.rent_locked = rent_before - (POSITION_RENT if has_position else 0)
            return has_position
        self.wallet_x -= used_x
        self.wallet_y -= used_y
        self.position = position
        self.rent_locked = (
            rent_before
            + result.rent_paid_lamports
            - result.rent_refunded_lamports
            - result.sunken_rent_lamports
        )
        self.gas = gas_before - result.cash_cost_lamports - result.slippage_lamports
        self.bin_arrays_init.update(new_arrays)
        self.repositions += 1
        self.since_reposition = 0
        self._last_entry_cost_sol = result.cost_lamports / LAMPORTS_PER_SOL
        return True

    def _apply_execution_claim(self, amount_lamports: int, timestamp: float = 0.0) -> bool:
        """Tarife un claim de frais externes ; retourne True si le claim reussit."""
        if self.exec_cfg is None or amount_lamports <= 0:
            return True
        result = simulate_claim(
            self.exec_cfg,
            int(amount_lamports),
            rng=self.exec_rng,
            timestamp=float(timestamp),
        )
        self.last_claim_exec = result
        if not result.success:
            self.gas -= result.cost_lamports
            return False
        self.gas -= result.cash_cost_lamports + result.slippage_lamports
        return True

    def _execution_info(self) -> dict:
        """Champs d'execution exposes dans `info` (vide si mode desactive)."""
        result = self.last_exec
        info: dict = {}
        if result is not None:
            info.update({
                "exec_action": result.action.value,
                "exec_success": result.success,
                "exec_cost_sol": result.cost_lamports / LAMPORTS_PER_SOL,
                "exec_tx_fee_sol": result.tx_fee_lamports / LAMPORTS_PER_SOL,
                "exec_slippage_sol": result.slippage_lamports / LAMPORTS_PER_SOL,
                "exec_sunken_rent_sol": result.sunken_rent_lamports / LAMPORTS_PER_SOL,
                "exec_attempts": result.attempts,
                "exec_failed_attempts": result.failed_attempts,
                "exec_latency_ms": result.latency_ms,
                "exec_error": result.error,
            })
        claim = self.last_claim_exec
        if claim is not None:
            info.update({
                "claim_exec_success": claim.success,
                "claim_exec_cost_sol": claim.cost_lamports / LAMPORTS_PER_SOL,
                "claim_exec_tx_fee_sol": claim.tx_fee_lamports / LAMPORTS_PER_SOL,
                "claim_exec_error": claim.error,
            })
        return info

    def _close_position(self) -> None:
        position = self.position
        ox, oy = position.withdraw_all(self.pool)
        fx, fy = position.claim_fees(self.pool)
        self.wallet_x += ox + fx
        self.wallet_y += oy + fy
        self.closed_fee_x += position.claimed_x
        self.closed_fee_y += position.claimed_y
        self.gas += POSITION_RENT - self.fees.close_cost()
        self.rent_locked -= POSITION_RENT
        self.position = None
        self._last_entry_cost_sol = 0.0

    def _recenter_background(self) -> None:
        pool = self.pool
        if self.bg is not None:
            ox, oy = self.bg.withdraw_all(pool)
            fx, fy = self.bg.claim_fees(pool)
            self.bg_x += ox + fx
            self.bg_y += oy + fy
        lower = pool.active_id - BG_LOWER_OFFSET
        background = Position.open(lower, BG_WIDTH)
        used_x, used_y = background.deposit(pool, self.bg_x, self.bg_y, BG_SHAPE)
        self.bg = background
        self.bg_x -= used_x
        self.bg_y -= used_y
        self.bin_arrays_init.update(self._new_bin_arrays(lower, lower + BG_WIDTH - 1))

    def _simulate_interval(self) -> tuple[float, int]:
        cfg = self.cfg
        per = cfg.minutes_per_decision
        start = self.decision * per
        volume = 0
        swaps = 0
        sim_vol = cfg.sim_volume_sol
        sim_sw = cfg.sim_swaps
        for minute in range(start, start + per):
            base_ts = minute * 60
            if minute > 0 and minute % self.bg_refresh == 0:
                self._recenter_background()
            if sim_vol is not None and sim_sw is not None:
                # Rejoue le nombre de swaps et le volume reels de la barre 5 min.
                bar5 = minute // 5
                total = int(sim_sw[bar5]) if bar5 < len(sim_sw) else 0
                if total > 0:
                    base = total // 5
                    rem = total % 5
                    offset = minute % 5
                    count = base + (1 if offset < rem else 0)
                    vol5 = float(sim_vol[bar5]) if bar5 < len(sim_vol) else 0.0
                    minute_volume = vol5 * (count / total) if total else 0.0
                    if count:
                        avg = max(1.0, minute_volume / count) * LAMPORTS_PER_SOL
                        sizes = avg * np.exp(self.rng.normal(0.0, 0.5, count))
                        buys = self.rng.random(count) < 0.5
                        for j in range(count):
                            sol_amount = max(1, int(sizes[j]))
                            ts = base_ts + int(self.rng.integers(0, 60))
                            if buys[j]:
                                result = self.pool.swap(sol_amount, False, ts)
                                volume += result.amount_in
                            else:
                                tokens = shl_div(sol_amount, self.pool.price(self.pool.active_id), 64)
                                result = self.pool.swap(tokens, True, ts)
                                volume += result.amount_out
                            swaps += 1
            else:
                count = int(self.rng.poisson(self.retail_rate * self.market.activity[minute]))
                if count:
                    offsets = np.sort(self.rng.integers(0, 60, size=count))
                    sizes = self.size_median * np.exp(self.rng.standard_normal(count)) * LAMPORTS_PER_SOL
                    buys = self.rng.random(count) < 0.5
                    for j in range(count):
                        sol_amount = max(1, int(sizes[j]))
                        ts = base_ts + int(offsets[j])
                        if buys[j]:
                            result = self.pool.swap(sol_amount, False, ts)
                            volume += result.amount_in
                        else:
                            tokens = shl_div(sol_amount, self.pool.price(self.pool.active_id), 64)
                            result = self.pool.swap(tokens, True, ts)
                            volume += result.amount_out
                        swaps += 1
            self._arbitrage(self._p_ext_raw(minute + 1), base_ts + 59)
        return volume / LAMPORTS_PER_SOL, swaps

    def _arbitrage(self, p_ext_raw: float, ts: int) -> None:
        pool = self.pool
        gap = math.log(p_ext_raw / pool.price_float())
        fee_fraction = pool.total_fee_rate() / FEE_PRECISION
        if abs(gap) <= fee_fraction:
            return
        target = bin_of_price(p_ext_raw, self.params.bin_step)
        if target == pool.active_id:
            return
        pool.swap(HUGE_AMOUNT, target < pool.active_id, ts, stop_bin_id=target)

    def _features_v2_block(
        self,
        *,
        p_ext: float,
        flow_sol: float,
        active: int,
        in_range: bool,
        pos_x: int,
        pos_y: int,
        pend_x: int,
        pend_y: int,
        claimed_x: int,
        claimed_y: int,
        equity_raw: float,
        pnl_pct: float,
        minute: int,
    ) -> np.ndarray:
        """Calcule et normalise les 46 features de `features_v2.py`."""
        extractor = self.feature_extractor_v2
        if extractor is None:
            return np.zeros(N_FEATURES_V2, dtype=np.float32)
        cfg = self.cfg
        pool = self.pool
        scale_token = 10.0 ** cfg.token_decimals
        price_sol = p_ext * scale_token / LAMPORTS_PER_SOL
        fee_rate = (
            cfg.observed_fee_rate
            if cfg.observed_fee_rate is not None
            else pool.total_fee_rate() / FEE_PRECISION
        )
        low = active - FEATURES_V2_BIN_RADIUS
        high = active + FEATURES_V2_BIN_RADIUS
        bins_sol = {
            int(bin_id): (bin_state.liquidity_supply >> 64) / LAMPORTS_PER_SOL
            for bin_id, bin_state in pool.bins.items()
            if bin_state.liquidity_supply > 0 and low <= int(bin_id) <= high
        }
        position = self.position
        position_state = PositionState(
            lower_bin=position.lower_bin_id if position is not None else None,
            upper_bin=position.upper_bin_id if position is not None else None,
            width=position.width if position is not None else None,
            token_amount=pos_x / scale_token,
            sol_amount=pos_y / LAMPORTS_PER_SOL,
            pending_fee_token=pend_x / scale_token,
            pending_fee_sol=pend_y / LAMPORTS_PER_SOL,
            claimed_fee_token=claimed_x / scale_token,
            claimed_fee_sol=claimed_y / LAMPORTS_PER_SOL,
            wallet_token=self.wallet_x / scale_token,
            wallet_sol=self.wallet_y / LAMPORTS_PER_SOL,
            equity_sol=equity_raw / LAMPORTS_PER_SOL,
            entry_cost_sol=self._last_entry_cost_sol,
            capital_sol=self.capital_sol,
            pnl_pct=float(pnl_pct),
            opened_bars=float(self.since_reposition) if position is not None else 0.0,
            in_range=bool(in_range),
        )
        vector = extractor.update(
            MarketState(
                price=price_sol,
                volume_sol=float(flow_sol),
                tvl_sol=self.tvl_sol,
                fee_rate=float(fee_rate),
                bin_step=self.params.bin_step,
                active_bin=active,
                bins=bins_sol,
                high=price_sol,
                timestamp=float(minute * 60),
            ),
            pool=PoolState(
                active_bin=active,
                bin_step=self.params.bin_step,
                bins=bins_sol,
                tvl_sol=self.tvl_sol,
                fee_rate=float(fee_rate),
                price=price_sol,
            ),
            position=position_state,
        )
        return normalize_features(vector).astype(np.float32)

    def _measure(self, volume_sol: float, swaps: int, flow_sol: float | None = None, flow_swaps: int | None = None) -> np.ndarray:
        cfg = self.cfg
        pool = self.pool
        minute = self.decision * cfg.minutes_per_decision
        p_ext = self._p_ext_raw(minute)
        p_pool = pool.price_float()
        log_pool = math.log(p_pool)
        ret = log_pool - self.prev_pool_log
        self.prev_pool_log = log_pool
        self.vol_fast_var = self.alpha_fast * self.vol_fast_var + (1 - self.alpha_fast) * ret * ret
        self.vol_slow_var = self.alpha_slow * self.vol_slow_var + (1 - self.alpha_slow) * ret * ret
        vol_fast = math.sqrt(self.vol_fast_var)
        vol_slow = math.sqrt(self.vol_slow_var)
        ext_dev = math.log(p_ext / p_pool)

        position = self.position
        active = pool.active_id
        in_range = False
        dist_low = dist_high = width_pct = 0.0
        pos_x = pos_y = pend_x = pend_y = 0
        if position is not None:
            in_range = position.lower_bin_id <= active <= position.upper_bin_id
            dist_low = _clip((active - position.lower_bin_id) / position.width, -3.0, 3.0)
            dist_high = _clip((position.upper_bin_id - active) / position.width, -3.0, 3.0)
            width_pct = math.expm1(position.width * math.log1p(self.params.bin_step / 1e4)) / 0.2
            pos_x, pos_y = position.amounts(pool)
            pend_x, pend_y = position.peek_pending_fees(pool)
        claimed_x = self.closed_fee_x + (position.claimed_x if position else 0)
        claimed_y = self.closed_fee_y + (position.claimed_y if position else 0)

        pos_value = pos_x * p_ext + pos_y
        token_value = self.wallet_x * p_ext
        pending_value = pend_x * p_ext + pend_y
        external_fee_y = getattr(self, "external_fee_y", 0)
        pending_feature = pending_value + external_fee_y
        equity_raw = token_value + self.wallet_y + self.gas + self.rent_locked + pos_value + pending_value
        equity = max(equity_raw, 1.0)
        self.wallet_peak = max(self.wallet_peak, equity_raw)
        self.wallet_dd = 100.0 * (self.wallet_peak - equity_raw) / max(self.wallet_peak, 1.0)
        hodl = self.x0 * p_ext + self.y0 + self.gas0
        D = (equity_raw - hodl) / self.h0
        tokens = float(self.wallet_x + pos_x + pend_x)
        self.snapshot = (equity_raw, tokens, p_ext, D)

        earned_x = claimed_x + pend_x
        earned_y = claimed_y + pend_y + external_fee_y
        fees_interval = (earned_x - self.prev_earned_x) * p_ext + (earned_y - self.prev_earned_y)
        self.prev_earned_x, self.prev_earned_y = earned_x, earned_y
        fee_total = earned_x * p_ext + earned_y
        # Couts irrecoverables : frais de transaction et loyers de BinArray crees. Les
        # loyers de position sont remboursables et s'annulent dans gas + rent_locked.
        gas_rent = self.gas + self.rent_locked
        costs_interval = max(0, self._prev_gas_rent - gas_rent)
        self._prev_gas_rent = gas_rent
        self._fees_flow = float(fees_interval)
        self._costs_flow = float(costs_interval)

        self.since_reposition += 1

        self.last_info = {
            "D": D,
            "equity_sol": equity / LAMPORTS_PER_SOL,
            "hodl_sol": hodl / LAMPORTS_PER_SOL,
            "in_range": bool(in_range),
            "has_position": position is not None,
            "vol_fast": vol_fast,
            "vol_slow": vol_slow,
            "fees_interval_sol": fees_interval / LAMPORTS_PER_SOL,
            "costs_interval_sol": costs_interval / LAMPORTS_PER_SOL,
            "fee_total_sol": fee_total / LAMPORTS_PER_SOL,
            "repositions": self.repositions,
            "fee_rate": pool.total_fee_rate() / FEE_PRECISION,
            # Taux economique utilise par les labels predictifs : dans
            # HardTokenEnv, les frais du pool sont portes par `observed_fee_rate`
            # et `fee_scale` rend `pool.total_fee_rate()` quasi nul.
            "economic_fee_rate": (
                cfg.observed_fee_rate
                if cfg.observed_fee_rate is not None
                else pool.total_fee_rate() / FEE_PRECISION
            ),
            "volume_sol": volume_sol,
            "swaps": swaps,
            "ext_dev": ext_dev,
            "active_id": active,
            # Instrumentation pour les labels predictifs (prix externe en SOL par
            # token humain). Toujours exposee : cout negligeable, aucun effet sur
            # les features ni sur la recompense.
            "price": p_ext * (10.0 ** cfg.token_decimals) / LAMPORTS_PER_SOL,
            "tvl_sol": self.tvl_sol,
            "bin_step": self.params.bin_step,
        }
        self.last_info.update(self._execution_info())

        flow_sol = volume_sol if flow_sol is None else flow_sol
        flow_swaps = swaps if flow_swaps is None else flow_swaps
        # Volume "actif" (observe dans HardTokenEnv, simule sinon) : c'est celui
        # qui pilote les features et les frais, donc la bonne serie pour les
        # labels predictifs. `volume_sol` reste le volume interne simule.
        self.last_info["flow_sol"] = float(flow_sol)
        self.last_info["flow_swaps"] = int(flow_swaps)
        if cfg.observed_fee_rate is not None:
            fee_rate_feature = cfg.observed_fee_rate * 100.0
        else:
            fee_rate_feature = pool.total_fee_rate() / 1e7
        features = [
            abs(ret) * 100.0 / 3.0,
            vol_fast * 100.0 / 3.0,
            vol_slow * 100.0 / 3.0,
            math.log1p(flow_sol / self.tvl_sol * 100.0) / 2.0,
            math.log1p(flow_swaps) / 2.0,
            fee_rate_feature,
            math.log10(self.fees.priority_micro_lamports_per_cu) / 3.0 - 1.0,
            self.params.bin_step / 100.0,
            math.log10(self.capital_sol),
            float(in_range),
            float(position is not None),
            dist_low,
            dist_high,
            width_pct,
            min(self.since_reposition, 48) / 48.0,
            pos_value / equity,
            token_value / equity,
            pending_feature / equity * 100.0,
            fees_interval / equity * 1000.0,
        ]
        onehot = np.zeros(sum(self.action_head_sizes), dtype=np.float32)
        offset = 0
        for size, index in zip(self.action_head_sizes, self.last_action):
            onehot[offset + index] = 1.0
            offset += size
        blocks = [np.asarray(features, dtype=np.float32)]
        if cfg.features_v2:
            blocks.append(
                self._features_v2_block(
                    p_ext=p_ext,
                    flow_sol=flow_sol,
                    active=active,
                    in_range=in_range,
                    pos_x=pos_x,
                    pos_y=pos_y,
                    pend_x=pend_x,
                    pend_y=pend_y,
                    claimed_x=claimed_x,
                    claimed_y=claimed_y + external_fee_y,
                    equity_raw=equity_raw,
                    pnl_pct=D,
                    minute=minute,
                )
            )
        blocks.append(onehot)
        return np.concatenate(blocks)
