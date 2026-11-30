"""Execution reelle des actions DLMM sur Solana : frais, slippage, echecs.

Le moteur DLMM (``meteora_lp/dlmm``) et ``meteora_lp/chain.py`` calculent le
comportement du pool et le cout theorique d'une transaction. Ce module ajoute la
couche d'execution :

- priority fee (micro-lamports par unite de calcul), signature et compute units ;
- loyers : position (remboursable) et BinArray (irrecuperable) ;
- slippage adverse, lie a la latence et a la volatilite ;
- transactions echouees, tolerance de slippage et retries avec priority fee
  croissant ;
- actions ``open`` / ``reposition`` / ``withdraw`` / ``claim`` / ``compound``.

Hypotheses explicites
---------------------
- Un ``essai`` correspond a l'envoi du bundle de transactions d'une action.
  En cas d'echec, aucun changement d'etat n'est retenu (atomicite du bundle),
  mais les frais de toutes les transactions sont factures si
  ``charge_fee_on_failure`` est vrai (comportement d'une transaction incluse
  dans un bloc puis rejetee par le runtime).
- La priority fee est calculee sur la limite de compute units demandee
  (``compute_unit_buffer`` >= 1), pas sur les CU reellement consommees.
- Le slippage est une perte de valeur sur le notionnel de l'action, pas un
  impact de prix AMM : un depot DLMM ne traverse pas de bins. Pour un depot,
  il represente la derive de prix pendant la latence (on depose a un prix
  devenu defavorable). Pour un retrait ou un claim, il vaut 0 par defaut car
  le programme rend exactement les montants au prorata.
- Les BinArray crees sont des couts irrecuperables ; le loyer de position est
  rembourse a la fermeture.
- La probabilite d'echec est independante de la priority fee. Un modele de
  congestion ou de competition de landing pourra la faire dependre du prix
  paye (voir ``AGENT_REPORT.md``).

Le module est pur (aucun acces reseau, aucune ecriture) et ne modifie pas
``env.py``. Les hooks d'integration sont documentes dans ``AGENT_REPORT.md``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

from meteora_lp.chain import (
    BIN_ARRAY_RENT,
    INIT_BIN_ARRAY_TX,
    LAMPORTS_PER_SOL,
    CLOSE_POSITION_TXS,
    OPEN_POSITION_TXS,
    POSITION_RENT,
    SIGNATURE_FEE_LAMPORTS,
    FeeModel,
    Transaction,
)
from meteora_lp.dlmm.pool import LbPool
from meteora_lp.dlmm.position import Position

PRIORITY_FEE_DENOMINATOR = 1_000_000
BPS_DENOMINATOR = 10_000

# Bornes de securite : au-dela, la configuration est presque certainement une
# erreur (prix/CU > 100 lamports, slippage > 100 %, 10 retries, etc.).
MAX_PRIORITY_MICRO_LAMPORTS_PER_CU = 100_000_000
MAX_SLIPPAGE_BPS = BPS_DENOMINATOR
MAX_RETRY_ATTEMPTS = 10
MAX_NEW_BIN_ARRAYS = 256
MAX_COMPUTE_UNIT_BUFFER = 10.0

# Transactions mesurees on-chain (voir chain.py).
CLAIM_TXS: tuple[Transaction, ...] = (Transaction("claim_fee", 79_334),)
COMPOUND_TXS: tuple[Transaction, ...] = (
    Transaction("claim_fee", 79_334),
    Transaction("add_liquidity_by_strategy", 261_575),
)
WITHDRAW_ONLY_TXS: tuple[Transaction, ...] = (Transaction("remove_liquidity", 189_086),)


class ExecutionAction(str, Enum):
    """Actions dont le cout d'execution est modelise."""

    OPEN = "open"
    REPOSITION = "reposition"
    WITHDRAW = "withdraw"
    CLAIM = "claim"
    COMPOUND = "compound"


class _RngLike(Protocol):
    """Sous-ensemble de ``numpy.random.Generator`` utilise par le module."""

    def random(self) -> float: ...

    def normal(self, loc: float = 0.0, scale: float = 1.0) -> float: ...


RandomSource = _RngLike | int | np.integer | None


def _coerce_rng(rng: RandomSource) -> _RngLike:
    """Accepte un Generator, une graine entiere, None ou un generateur maison."""
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if hasattr(rng, "random") and hasattr(rng, "normal"):
        return rng  # type: ignore[return-value]
    raise TypeError("rng doit etre un numpy.random.Generator, une graine entiere ou None")


def _check_non_negative(name: str, value: float) -> None:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} doit etre fini et >= 0 (recu: {value!r})") from exc
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} doit etre fini et >= 0 (recu: {value!r})")


def _check_range(name: str, value: float, low: float, high: float) -> None:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} doit etre dans [{low}, {high}] (recu: {value!r})") from exc
    if not math.isfinite(numeric) or not (low <= numeric <= high):
        raise ValueError(f"{name} doit etre dans [{low}, {high}] (recu: {value!r})")


def _as_int(name: str, value: object, low: int | None = None, high: int | None = None) -> int:
    """Valide un entier (y compris numpy) et le convertit en int Python."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} doit etre un entier (recu: {value!r})")
    result = int(value)
    if low is not None and result < low:
        raise ValueError(f"{name} doit etre >= {low} (recu: {result})")
    if high is not None and result > high:
        raise ValueError(f"{name} doit etre <= {high} (recu: {result})")
    return result


@dataclass(frozen=True)
class ExecutionConfig:
    """Parametres d'execution d'une action DLMM.

    Les couts sont exprimes en lamports, sauf les prix de priority fee en
    micro-lamports par unite de calcul. ``slippage_bps`` s'applique aux depots
    (open, reposition, compound) ; les surcharges ``withdraw`` et ``claim``
    permettent de modeliser un swap ulterieur sans changer le defaut.
    """

    priority_micro_lamports_per_cu: float = 100_000.0
    slippage_bps: float = 10.0
    slippage_sigma_bps: float = 0.0
    slippage_bps_per_second: float = 0.0
    max_slippage_bps: float = 100.0
    withdraw_slippage_bps: float = 0.0
    claim_slippage_bps: float = 0.0
    compound_slippage_bps: float | None = None
    failure_probability: float = 0.02
    retry_attempts: int = 2
    retry_priority_multiplier: float = 1.5
    latency_ms: float = 400.0
    latency_jitter_ms: float = 100.0
    max_latency_ms: float = 5_000.0
    compute_unit_buffer: float = 1.0
    signature_fee_lamports: int = SIGNATURE_FEE_LAMPORTS
    rent_position_lamports: int = POSITION_RENT
    rent_bin_array_lamports: int = BIN_ARRAY_RENT
    charge_fee_on_failure: bool = True

    def __post_init__(self) -> None:
        _check_range(
            "priority_micro_lamports_per_cu",
            self.priority_micro_lamports_per_cu,
            0.0,
            MAX_PRIORITY_MICRO_LAMPORTS_PER_CU,
        )
        _check_range("slippage_bps", self.slippage_bps, 0.0, MAX_SLIPPAGE_BPS)
        _check_non_negative("slippage_sigma_bps", self.slippage_sigma_bps)
        _check_non_negative("slippage_bps_per_second", self.slippage_bps_per_second)
        _check_range("max_slippage_bps", self.max_slippage_bps, self.slippage_bps, MAX_SLIPPAGE_BPS)
        _check_range("withdraw_slippage_bps", self.withdraw_slippage_bps, 0.0, self.max_slippage_bps)
        _check_range("claim_slippage_bps", self.claim_slippage_bps, 0.0, self.max_slippage_bps)
        if self.compound_slippage_bps is not None:
            _check_range(
                "compound_slippage_bps",
                self.compound_slippage_bps,
                0.0,
                self.max_slippage_bps,
            )
        _check_range("failure_probability", self.failure_probability, 0.0, 1.0)
        retry_attempts = _as_int("retry_attempts", self.retry_attempts, 0, MAX_RETRY_ATTEMPTS)
        object.__setattr__(self, "retry_attempts", retry_attempts)
        _check_range("retry_priority_multiplier", self.retry_priority_multiplier, 1.0, 100.0)
        _check_non_negative("latency_ms", self.latency_ms)
        _check_non_negative("latency_jitter_ms", self.latency_jitter_ms)
        if self.max_latency_ms < self.latency_ms or self.max_latency_ms <= 0.0:
            raise ValueError("max_latency_ms doit etre >= latency_ms et > 0")
        _check_range("max_latency_ms", self.max_latency_ms, 0.0, 3_600_000.0)
        _check_range("compute_unit_buffer", self.compute_unit_buffer, 1.0, MAX_COMPUTE_UNIT_BUFFER)
        for name in ("signature_fee_lamports", "rent_position_lamports", "rent_bin_array_lamports"):
            value = _as_int(name, getattr(self, name), 0)
            object.__setattr__(self, name, value)
        top_priority = self.priority_micro_lamports_per_cu * (
            self.retry_priority_multiplier ** retry_attempts
        )
        if top_priority > MAX_PRIORITY_MICRO_LAMPORTS_PER_CU:
            raise ValueError(
                "la priority fee du dernier retry depasse "
                f"{MAX_PRIORITY_MICRO_LAMPORTS_PER_CU} micro-lamports/CU"
            )

    @classmethod
    def from_env(cls, env: object) -> ExecutionConfig:
        """Construit une config depuis un ``LPEnv`` sans importer ``env.py``.

        Le hook ne lit que ``env.cfg`` et ``env.fees`` (duck typing). Les autres
        parametres restent aux valeurs par defaut et peuvent etre surcharges par
        ``dataclasses.replace``.
        """
        fees = getattr(env, "fees", None)
        cfg = getattr(env, "cfg", None)
        if fees is None or cfg is None:
            raise TypeError("env doit exposer .cfg et .fees (instance de LPEnv)")
        priority = getattr(fees, "priority_micro_lamports_per_cu", None)
        if priority is None:
            raise TypeError("env.fees doit exposer priority_micro_lamports_per_cu")
        signature = int(getattr(fees, "signature_fee", SIGNATURE_FEE_LAMPORTS))
        return cls(
            priority_micro_lamports_per_cu=float(priority),
            signature_fee_lamports=signature,
        )

    def to_fee_model(self) -> FeeModel:
        """``FeeModel`` equivalent, pour alimenter ``env.fees`` et ses features."""
        return FeeModel(
            priority_micro_lamports_per_cu=int(self.priority_micro_lamports_per_cu),
            signature_fee=self.signature_fee_lamports,
        )

    def slippage_bps_for(self, action: ExecutionAction) -> float:
        """Slippage de base (avant latence et bruit) pour une action."""
        if action in (ExecutionAction.OPEN, ExecutionAction.REPOSITION):
            return self.slippage_bps
        if action is ExecutionAction.WITHDRAW:
            return self.withdraw_slippage_bps
        if action is ExecutionAction.CLAIM:
            return self.claim_slippage_bps
        if action is ExecutionAction.COMPOUND:
            return self.slippage_bps if self.compound_slippage_bps is None else self.compound_slippage_bps
        raise ValueError(f"action inconnue: {action!r}")


@dataclass(frozen=True)
class CostBreakdown:
    """Detail du cout d'un bundle de transactions pour un essai."""

    transactions: int
    compute_units: int
    requested_compute_units: int
    priority_lamports: int
    signature_lamports: int
    total_lamports: int


@dataclass(frozen=True)
class ExecutionResult:
    """Resultat d'une action d'execution.

    ``cost_lamports`` est le cout economique de l'action :

    ``tx_fee_lamports + sunken_rent_lamports + slippage_lamports``.

    Le loyer de position est un depot remboursable : il n'entre pas dans le
    cout economique, mais il est immobilise a l'ouverture. ``rent_paid`` et
    ``rent_refunded`` permettent de suivre ce cash, et ``cash_cost_lamports``
    donne l'impact net sur le budget d'execution :

    ``tx_fee_lamports + rent_paid - rent_refunded`` (hors slippage).

    Les frais de transaction incluent toutes les tentatives facturees (echecs
    compris si ``charge_fee_on_failure``). Les loyers et le slippage ne
    s'appliquent qu'en cas de succes.

    ``priority_micro_lamports_per_cu`` est le prix de la derniere tentative
    (celle qui a reussi, ou la derniere echouee) ; ``compute_units`` est le total
    du bundle pour une tentative. Les champs de frais sont cumules sur toutes
    les tentatives.
    """

    action: ExecutionAction
    success: bool
    attempts: int
    failed_attempts: int
    priority_micro_lamports_per_cu: float
    compute_units: int
    tx_fee_lamports: int
    priority_lamports: int
    signature_lamports: int
    rent_paid_lamports: int
    rent_refunded_lamports: int
    sunken_rent_lamports: int
    slippage_lamports: int
    cost_lamports: int
    notional_lamports: int
    slippage_bps: float
    latency_ms: float
    timestamp: float
    new_bin_arrays: int = 0
    error: str | None = None

    @property
    def total_fee_lamports(self) -> int:
        """Frais de transaction payes (priority + signatures)."""
        return self.tx_fee_lamports

    @property
    def net_rent_lamports(self) -> int:
        """Loyers netlement immobilises (BinArray seulement sur un cycle complet)."""
        return self.rent_paid_lamports - self.rent_refunded_lamports

    @property
    def cash_cost_lamports(self) -> int:
        """Impact net sur le budget d'execution : frais + loyers, hors slippage.

        Peut etre negatif a la fermeture d'une position, lorsque le loyer
        rembourse depasse les frais de transaction.
        """
        return self.tx_fee_lamports + self.net_rent_lamports

    @property
    def all_in_lamports(self) -> int:
        """Cout cash complet : frais + loyers nets + slippage."""
        return self.cash_cost_lamports + self.slippage_lamports

    @property
    def cost_sol(self) -> float:
        return self.cost_lamports / LAMPORTS_PER_SOL

    @property
    def slippage_sol(self) -> float:
        return self.slippage_lamports / LAMPORTS_PER_SOL

    @property
    def completion_timestamp(self) -> float:
        """Instant de fin estime, en secondes."""
        return self.timestamp + self.latency_ms / 1_000.0

    def to_dict(self) -> dict[str, object]:
        """Representation serialisable en JSON."""
        return {
            "action": self.action.value,
            "success": self.success,
            "attempts": self.attempts,
            "failed_attempts": self.failed_attempts,
            "priority_micro_lamports_per_cu": self.priority_micro_lamports_per_cu,
            "compute_units": self.compute_units,
            "tx_fee_lamports": self.tx_fee_lamports,
            "priority_lamports": self.priority_lamports,
            "signature_lamports": self.signature_lamports,
            "rent_paid_lamports": self.rent_paid_lamports,
            "rent_refunded_lamports": self.rent_refunded_lamports,
            "net_rent_lamports": self.net_rent_lamports,
            "sunken_rent_lamports": self.sunken_rent_lamports,
            "slippage_lamports": self.slippage_lamports,
            "cost_lamports": self.cost_lamports,
            "cost_sol": self.cost_sol,
            "cash_cost_lamports": self.cash_cost_lamports,
            "all_in_lamports": self.all_in_lamports,
            "notional_lamports": self.notional_lamports,
            "slippage_bps": self.slippage_bps,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
            "completion_timestamp": self.completion_timestamp,
            "new_bin_arrays": self.new_bin_arrays,
            "error": self.error,
        }


def priority_fee_lamports(compute_units: int, micro_lamports_per_cu: float) -> int:
    """Priority fee : ``ceil(compute_units x prix / 1e6)``.

    Le resultat est en lamports. La formule est identique a
    ``chain.FeeModel.tx_cost`` sans le plancher de signature.
    """
    compute_units = _as_int("compute_units", compute_units, 0)
    _check_range(
        "micro_lamports_per_cu",
        micro_lamports_per_cu,
        0.0,
        MAX_PRIORITY_MICRO_LAMPORTS_PER_CU,
    )
    if compute_units == 0 or micro_lamports_per_cu == 0.0:
        return 0
    return int(math.ceil(compute_units * float(micro_lamports_per_cu) / PRIORITY_FEE_DENOMINATOR))


def requested_compute_units(tx: Transaction, compute_unit_buffer: float = 1.0) -> int:
    """Limite de CU demandee : CU mesures x marge (>= 1.0)."""
    _check_range("compute_unit_buffer", compute_unit_buffer, 1.0, MAX_COMPUTE_UNIT_BUFFER)
    return int(math.ceil(tx.compute_units * float(compute_unit_buffer)))


def transaction_cost_lamports(
    tx: Transaction,
    priority_micro_lamports_per_cu: float,
    *,
    signature_fee_lamports: int = SIGNATURE_FEE_LAMPORTS,
    compute_unit_buffer: float = 1.0,
) -> int:
    """Cout d'une transaction : signatures + priority fee sur la limite de CU."""
    signature_fee_lamports = _as_int("signature_fee_lamports", signature_fee_lamports, 0)
    limit = requested_compute_units(tx, compute_unit_buffer)
    return tx.signatures * signature_fee_lamports + priority_fee_lamports(
        limit, priority_micro_lamports_per_cu
    )


def compute_bundle_cost(
    txs: Sequence[Transaction],
    config: ExecutionConfig,
    priority_multiplier: float = 1.0,
) -> CostBreakdown:
    """Detail du cout d'un bundle pour une priority fee donnee."""
    if not txs:
        raise ValueError("le bundle doit contenir au moins une transaction")
    _check_range("priority_multiplier", priority_multiplier, 0.0, 1e6)
    priority_price = config.priority_micro_lamports_per_cu * priority_multiplier
    if priority_price > MAX_PRIORITY_MICRO_LAMPORTS_PER_CU:
        raise ValueError(
            f"priority fee {priority_price:.1f} > {MAX_PRIORITY_MICRO_LAMPORTS_PER_CU} micro-lamports/CU"
        )
    priority_total = 0
    signature_total = 0
    raw_cu = 0
    requested_cu = 0
    for tx in txs:
        limit = requested_compute_units(tx, config.compute_unit_buffer)
        raw_cu += tx.compute_units
        requested_cu += limit
        priority_total += priority_fee_lamports(limit, priority_price)
        signature_total += tx.signatures * config.signature_fee_lamports
    return CostBreakdown(
        transactions=len(txs),
        compute_units=raw_cu,
        requested_compute_units=requested_cu,
        priority_lamports=priority_total,
        signature_lamports=signature_total,
        total_lamports=priority_total + signature_total,
    )


def action_transactions(
    action: ExecutionAction,
    new_bin_arrays: int = 0,
    close_position: bool = True,
) -> tuple[Transaction, ...]:
    """Bundle de transactions d'une action.

    ``OPEN`` initialise la position puis ajoute la liquidite ; ``REPOSITION``
    ferme l'ancienne position, initialise les BinArray manquants puis ouvre.
    ``WITHDRAW`` ferme la position si ``close_position`` est vrai ; sinon il ne
    retire que la liquidite (les frais restent reclamables).
    """
    new_bin_arrays = _as_int("new_bin_arrays", new_bin_arrays, 0, MAX_NEW_BIN_ARRAYS)
    try:
        action = ExecutionAction(action)
    except ValueError as exc:
        raise ValueError(f"action inconnue: {action!r}") from exc
    if action in (ExecutionAction.WITHDRAW, ExecutionAction.CLAIM, ExecutionAction.COMPOUND):
        if new_bin_arrays:
            raise ValueError(f"{action.value} ne cree pas de BinArray")
    if action is ExecutionAction.OPEN:
        return (OPEN_POSITION_TXS[0],) + (INIT_BIN_ARRAY_TX,) * new_bin_arrays + (OPEN_POSITION_TXS[1],)
    if action is ExecutionAction.REPOSITION:
        return (
            CLOSE_POSITION_TXS
            + (OPEN_POSITION_TXS[0],)
            + (INIT_BIN_ARRAY_TX,) * new_bin_arrays
            + (OPEN_POSITION_TXS[1],)
        )
    if action is ExecutionAction.WITHDRAW:
        return CLOSE_POSITION_TXS if close_position else WITHDRAW_ONLY_TXS
    if action is ExecutionAction.CLAIM:
        return CLAIM_TXS
    return COMPOUND_TXS


def estimate_fee_lamports(
    config: ExecutionConfig,
    action: ExecutionAction,
    new_bin_arrays: int = 0,
    *,
    close_position: bool = True,
    priority_multiplier: float = 1.0,
) -> int:
    """Frais de transaction deterministes (hors slippage et loyers) d'une action."""
    txs = action_transactions(action, new_bin_arrays, close_position)
    return compute_bundle_cost(txs, config, priority_multiplier).total_lamports


def _rents_for(
    config: ExecutionConfig,
    action: ExecutionAction,
    new_bin_arrays: int,
    close_position: bool,
) -> tuple[int, int, int]:
    """Loyers (payes, rembourses, irrecuperables) d'une action reussie."""
    if action is ExecutionAction.OPEN:
        return (
            config.rent_position_lamports + new_bin_arrays * config.rent_bin_array_lamports,
            0,
            new_bin_arrays * config.rent_bin_array_lamports,
        )
    if action is ExecutionAction.REPOSITION:
        return (
            config.rent_position_lamports + new_bin_arrays * config.rent_bin_array_lamports,
            config.rent_position_lamports,
            new_bin_arrays * config.rent_bin_array_lamports,
        )
    if action is ExecutionAction.WITHDRAW:
        return (0, config.rent_position_lamports, 0) if close_position else (0, 0, 0)
    if action in (ExecutionAction.CLAIM, ExecutionAction.COMPOUND):
        return 0, 0, 0
    raise ValueError(f"action inconnue: {action!r}")


def _sample_latency(config: ExecutionConfig, rng: _RngLike) -> float:
    if config.latency_jitter_ms > 0.0:
        latency = float(rng.normal(config.latency_ms, config.latency_jitter_ms))
    else:
        latency = config.latency_ms
    return float(min(max(latency, 0.0), config.max_latency_ms))


def _sample_slippage_bps(
    config: ExecutionConfig,
    action: ExecutionAction,
    latency_ms: float,
    rng: _RngLike,
) -> float:
    base = config.slippage_bps_for(action)
    bps = base + config.slippage_bps_per_second * latency_ms / 1_000.0
    if config.slippage_sigma_bps > 0.0:
        bps += float(rng.normal(0.0, config.slippage_sigma_bps))
    return float(bps)


def simulate_action(
    config: ExecutionConfig,
    action: ExecutionAction,
    notional_lamports: int = 0,
    new_bin_arrays: int = 0,
    *,
    rng: RandomSource = None,
    timestamp: float = 0.0,
    close_position: bool = True,
) -> ExecutionResult:
    """Simule une action avec echecs, retries, latence et slippage.

    Chaque tentative :

    1. tire une latence ``N(latency_ms, latency_jitter_ms)``, bornee ;
    2. echoue avec ``failure_probability`` ;
    3. sinon tire un slippage ``slippage_bps_for(action) + latence x taux +
       N(0, slippage_sigma_bps)`` ; un slippage superieur a
       ``max_slippage_bps`` fait echouer la transaction (tolerance depassee) ;
    4. en cas de succes, les loyers et le slippage sont appliques et la boucle
       s'arrete.

    Les tentatives echouees sont facturees selon ``charge_fee_on_failure`` et
    la priority fee est multipliee par ``retry_priority_multiplier`` a chaque
    retry. En cas d'echec definitif, aucun loyer ni slippage n'est applique.
    """
    try:
        action = ExecutionAction(action)
    except ValueError as exc:
        raise ValueError(f"action inconnue: {action!r}") from exc
    notional_lamports = _as_int("notional_lamports", notional_lamports, 0)
    try:
        timestamp_value = float(timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timestamp doit etre fini (recu: {timestamp!r})") from exc
    if not math.isfinite(timestamp_value) or timestamp_value < 0.0:
        raise ValueError(f"timestamp doit etre fini et >= 0 (recu: {timestamp!r})")
    if not isinstance(close_position, bool):
        raise ValueError("close_position doit etre un bool")
    new_bin_arrays = _as_int("new_bin_arrays", new_bin_arrays, 0, MAX_NEW_BIN_ARRAYS)
    txs = action_transactions(action, new_bin_arrays, close_position)
    rng = _coerce_rng(rng)
    base_priority = config.priority_micro_lamports_per_cu
    max_attempts = config.retry_attempts + 1
    priority_total = 0
    signature_total = 0
    total_latency = 0.0
    compute_units = sum(tx.compute_units for tx in txs)
    last_priority = base_priority
    last_error: str | None = None

    for attempt in range(max_attempts):
        multiplier = config.retry_priority_multiplier ** attempt
        priority_price = base_priority * multiplier
        last_priority = priority_price
        cost = compute_bundle_cost(txs, config, priority_multiplier=multiplier)
        latency = _sample_latency(config, rng)
        total_latency += latency

        failed = bool(rng.random() < config.failure_probability)
        if failed:
            last_error = f"transaction rejetee (tentative {attempt + 1}/{max_attempts})"
        else:
            slippage_bps = _sample_slippage_bps(config, action, latency, rng)
            if notional_lamports > 0 and slippage_bps > config.max_slippage_bps:
                failed = True
                last_error = (
                    f"slippage {slippage_bps:.1f} bps > tolerance "
                    f"{config.max_slippage_bps:.1f} bps (tentative {attempt + 1}/{max_attempts})"
                )

        if failed:
            if config.charge_fee_on_failure:
                priority_total += cost.priority_lamports
                signature_total += cost.signature_lamports
            continue

        priority_total += cost.priority_lamports
        signature_total += cost.signature_lamports
        rent_paid, rent_refunded, sunken_rent = _rents_for(
            config, action, new_bin_arrays, close_position
        )
        effective_bps = max(0.0, slippage_bps)
        slippage_lamports = (
            int(math.ceil(notional_lamports * effective_bps / BPS_DENOMINATOR))
            if notional_lamports > 0
            else 0
        )
        tx_fee = priority_total + signature_total
        cost_lamports = tx_fee + sunken_rent + slippage_lamports
        return ExecutionResult(
            action=action,
            success=True,
            attempts=attempt + 1,
            failed_attempts=attempt,
            priority_micro_lamports_per_cu=priority_price,
            compute_units=compute_units,
            tx_fee_lamports=tx_fee,
            priority_lamports=priority_total,
            signature_lamports=signature_total,
            rent_paid_lamports=rent_paid,
            rent_refunded_lamports=rent_refunded,
            sunken_rent_lamports=sunken_rent,
            slippage_lamports=slippage_lamports,
            cost_lamports=cost_lamports,
            notional_lamports=notional_lamports,
            slippage_bps=effective_bps,
            latency_ms=total_latency,
            timestamp=timestamp_value,
            new_bin_arrays=new_bin_arrays,
            error=None,
        )

    tx_fee = priority_total + signature_total
    return ExecutionResult(
        action=action,
        success=False,
        attempts=max_attempts,
        failed_attempts=max_attempts,
        priority_micro_lamports_per_cu=last_priority,
        compute_units=compute_units,
        tx_fee_lamports=tx_fee,
        priority_lamports=priority_total,
        signature_lamports=signature_total,
        rent_paid_lamports=0,
        rent_refunded_lamports=0,
        sunken_rent_lamports=0,
        slippage_lamports=0,
        cost_lamports=tx_fee,
        notional_lamports=notional_lamports,
        slippage_bps=0.0,
        latency_ms=total_latency,
        timestamp=timestamp_value,
        new_bin_arrays=new_bin_arrays,
        error=last_error or "echec de la transaction",
    )


def simulate_open(
    config: ExecutionConfig,
    notional_lamports: int,
    new_bin_arrays: int = 0,
    *,
    rng: RandomSource = None,
    timestamp: float = 0.0,
) -> ExecutionResult:
    """Ouvre une position : init position + depots + init BinArray manquants."""
    return simulate_action(
        config,
        ExecutionAction.OPEN,
        notional_lamports,
        new_bin_arrays,
        rng=rng,
        timestamp=timestamp,
    )


def simulate_reposition(
    config: ExecutionConfig,
    notional_lamports: int,
    new_bin_arrays: int = 0,
    *,
    rng: RandomSource = None,
    timestamp: float = 0.0,
) -> ExecutionResult:
    """Ferme puis rouvre une position ; le loyer de position s'annule."""
    return simulate_action(
        config,
        ExecutionAction.REPOSITION,
        notional_lamports,
        new_bin_arrays,
        rng=rng,
        timestamp=timestamp,
    )


def simulate_withdraw(
    config: ExecutionConfig,
    notional_lamports: int,
    *,
    close_position: bool = True,
    rng: RandomSource = None,
    timestamp: float = 0.0,
) -> ExecutionResult:
    """Retire la liquidite ; ferme la position (et rembourse son loyer) si demande.

    Avec ``close_position=True``, le bundle inclut ``claim_fee`` et
    ``close_position``, comme ``LPEnv._close_position``. Avec
    ``close_position=False``, seul ``remove_liquidity`` est envoye et les frais
    restent reclamables.
    """
    return simulate_action(
        config,
        ExecutionAction.WITHDRAW,
        notional_lamports,
        0,
        rng=rng,
        timestamp=timestamp,
        close_position=close_position,
    )


def simulate_claim(
    config: ExecutionConfig,
    claimed_lamports: int,
    *,
    rng: RandomSource = None,
    timestamp: float = 0.0,
) -> ExecutionResult:
    """Reclame les frais sans toucher a la liquidite."""
    return simulate_action(
        config,
        ExecutionAction.CLAIM,
        claimed_lamports,
        rng=rng,
        timestamp=timestamp,
    )


def simulate_compound(
    config: ExecutionConfig,
    claimed_lamports: int,
    *,
    rng: RandomSource = None,
    timestamp: float = 0.0,
) -> ExecutionResult:
    """Reclame les frais et les redepose dans la meme position."""
    return simulate_action(
        config,
        ExecutionAction.COMPOUND,
        claimed_lamports,
        rng=rng,
        timestamp=timestamp,
    )


def position_notional_lamports(position: Position, pool: LbPool) -> int:
    """Valeur en lamports Y de la position, frais pendants inclus.

    Les montants X sont valorises au prix du bin actif du pool (Q64.64). Cette
    valeur sert de notionnel au slippage et au suivi de PnL ; elle differe
    legerement d'une valorisation au prix externe en cas de desalignement.
    """
    amount_x, amount_y = position.amounts(pool)
    pending_x, pending_y = position.peek_pending_fees(pool)
    price = pool.price(pool.active_id)
    return ((amount_x + pending_x) * price >> 64) + amount_y + pending_y
