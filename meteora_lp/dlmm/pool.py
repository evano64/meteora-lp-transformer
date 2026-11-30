"""Pool DLMM : bins, swaps exacts, frais dynamiques et accrual des frais LP.

Reproduit commons/src/quote.rs, commons/src/extensions/lb_pair.rs et bin.rs.
Hypotheses a valider sur un pool reel (non visibles dans le depot public) :
- last_update_timestamp est l'instant de la derniere mise a jour de reference (pas de chaque swap) :
  c'est la seule convention compatible avec les frais dynamiques observes on-chain
  (dynamic_fee_pct ~ 0,0009 % sur SOL-USDC, soit un accumulateur de ~2 bins et non le plafond) ;
- les frais LP sont accumules par part de liquidite (fee_per_share, Q64.64).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from meteora_lp.dlmm.qmath import (
    BASIS_POINT_MAX,
    FEE_PRECISION,
    MAX_BIN_ID,
    MIN_BIN_ID,
    SCALE_OFFSET,
    get_amount_in,
    get_amount_out,
    price_from_id,
)

MAX_FEE_RATE = 100_000_000
MAX_PROTOCOL_SHARE = 2_500


@dataclass(frozen=True)
class PoolParams:
    bin_step: int
    base_factor: int
    filter_period: int = 30
    decay_period: int = 600
    reduction_factor: int = 5000
    variable_fee_control: int = 40000
    max_volatility_accumulator: int = 350000
    protocol_share: int = 1000
    base_fee_power_factor: int = 0
    collect_fee_mode: int = 0
    fee_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.bin_step <= 400:
            raise ValueError("bin_step doit etre dans ]0, 400]")
        if not 0 <= self.protocol_share <= MAX_PROTOCOL_SHARE:
            raise ValueError("protocol_share hors bornes")
        if self.collect_fee_mode not in (0, 1):
            raise ValueError("collect_fee_mode doit valoir 0 ou 1")
        if self.fee_scale <= 0:
            raise ValueError("fee_scale doit etre positif")

    @property
    def base_fee_rate(self) -> int:
        """Frais de base en unites de 1e-9 (base_factor x bin_step x 10 x 10^power)."""
        return self.base_factor * self.bin_step * 10 * 10**self.base_fee_power_factor

    def variable_fee_rate(self, volatility_accumulator: int) -> int:
        if self.variable_fee_control <= 0:
            return 0
        square = (volatility_accumulator * self.bin_step) ** 2
        return (self.variable_fee_control * square + 99_999_999_999) // 100_000_000_000

    def total_fee_rate(self, volatility_accumulator: int) -> int:
        rate = self.base_fee_rate + self.variable_fee_rate(volatility_accumulator)
        return min(rate, MAX_FEE_RATE)

    def fee_on_input(self, swap_for_y: bool) -> bool:
        return self.collect_fee_mode == 0 or not swap_for_y


def compute_fee(amount: int, rate: int) -> int:
    """Frais sur un montant net : ceil(amount x rate / (1e9 - rate))."""
    denominator = FEE_PRECISION - rate
    return (amount * rate + denominator - 1) // denominator


def compute_fee_from_amount(amount_with_fees: int, rate: int) -> int:
    """Frais sur un montant brut : ceil(amount x rate / 1e9)."""
    return (amount_with_fees * rate + FEE_PRECISION - 1) // FEE_PRECISION


@dataclass
class Bin:
    amount_x: int = 0
    amount_y: int = 0
    liquidity_supply: int = 0
    fee_x_per_share: int = 0
    fee_y_per_share: int = 0


@dataclass(frozen=True)
class SwapResult:
    amount_in: int
    amount_out: int
    lp_fee: int
    protocol_fee: int
    bins_crossed: int
    active_id: int


def _quote_bin(
    amount_in: int,
    max_out: int,
    price: int,
    swap_for_y: bool,
    rate: int,
    fee_on_input: bool,
) -> tuple[int, int, int, int]:
    """Quote d'un swap exact-in sur une bin. Retourne (user_in, bin_in, bin_out, user_out, fee)."""
    if fee_on_input:
        fee = compute_fee_from_amount(amount_in, rate)
        excluded = amount_in - fee
    else:
        fee = 0
        excluded = amount_in
    max_in = get_amount_in(max_out, price, swap_for_y, round_up=True)
    if excluded >= max_in:
        bin_in, out, left = max_in, max_out, excluded - max_in
    else:
        bin_in, out, left = excluded, get_amount_out(excluded, price, swap_for_y, round_up=False), 0
    user_in = amount_in
    if left > 0:
        if fee_on_input:
            fee = compute_fee(bin_in, rate)
            user_in = bin_in + fee
        else:
            user_in = bin_in
    if fee_on_input:
        user_out = out
    else:
        fee = compute_fee_from_amount(out, rate)
        user_out = out - fee
    return user_in, bin_in, out, user_out, fee


class LbPool:
    def __init__(self, params: PoolParams, active_id: int, now: int = 0) -> None:
        self.params = params
        self.active_id = active_id
        self.bins: dict[int, Bin] = {}
        self._ids: list[int] = []
        self.volatility_accumulator = 0
        self.volatility_reference = 0
        self.index_reference = active_id
        self.last_update_timestamp = now
        self.reserve_x = 0
        self.reserve_y = 0
        self.protocol_fee_x = 0
        self.protocol_fee_y = 0
        self.lp_fee_x = 0
        self.lp_fee_y = 0
        self.claimed_fee_x = 0
        self.claimed_fee_y = 0
        self._prices: dict[int, int] = {}

    def price(self, bin_id: int) -> int:
        cached = self._prices.get(bin_id)
        if cached is None:
            cached = price_from_id(bin_id, self.params.bin_step)
            self._prices[bin_id] = cached
        return cached

    def bin(self, bin_id: int) -> Bin:
        existing = self.bins.get(bin_id)
        if existing is None:
            existing = Bin()
            self.bins[bin_id] = existing
            bisect.insort(self._ids, bin_id)
        return existing

    def retire_bin(self, bin_id: int) -> None:
        """Supprime une bin sans liquidite ; la poussiere residuelle part au protocole."""
        current = self.bins.get(bin_id)
        if current is None or current.liquidity_supply != 0:
            return
        self.protocol_fee_x += current.amount_x
        self.protocol_fee_y += current.amount_y
        del self.bins[bin_id]
        index = bisect.bisect_left(self._ids, bin_id)
        del self._ids[index]

    def _next_liquid_bin(self, active: int, swap_for_y: bool) -> int | None:
        """Bin la plus proche dans le sens du swap (strictement) qui contient du token de sortie."""
        ids = self._ids
        if swap_for_y:
            index = bisect.bisect_left(ids, active) - 1
            step = -1
        else:
            index = bisect.bisect_right(ids, active)
            step = 1
        while 0 <= index < len(ids):
            bin_id = ids[index]
            candidate = self.bins[bin_id]
            if (candidate.amount_y if swap_for_y else candidate.amount_x) > 0:
                return bin_id
            index += step
        return None

    def swap(
        self,
        amount_in: int,
        swap_for_y: bool,
        now: int,
        stop_bin_id: int | None = None,
    ) -> SwapResult:
        """Swap exact-in qui traverse les bins. swap_for_y=True : token X vendu contre Y.

        Si la liquidite manque, le swap est partiel (le programme le rejetterait).
        Si stop_bin_id est fourni, le prix s'arrete sur cette bin sans la consommer.
        """
        if amount_in <= 0:
            return SwapResult(0, 0, 0, 0, 0, self.active_id)
        params = self.params
        self._update_references(now)
        fee_on_input = params.fee_on_input(swap_for_y)
        token_is_x = fee_on_input == swap_for_y
        direction = -1 if swap_for_y else 1
        left = amount_in
        total_in = total_out = total_lp = total_protocol = crossed = 0
        active = self.active_id
        initial_active = self.active_id
        while left > 0 and MIN_BIN_ID <= active <= MAX_BIN_ID:
            if stop_bin_id is not None and active == stop_bin_id:
                break
            current = self.bins.get(active)
            max_out = 0
            if current is not None:
                max_out = current.amount_y if swap_for_y else current.amount_x
            if max_out > 0:
                self._update_volatility_accumulator(active)
                rate = params.total_fee_rate(self.volatility_accumulator)
                user_in, bin_in, bin_out, user_out, fee = _quote_bin(
                    left, max_out, self.price(active), swap_for_y, rate, fee_on_input
                )
                protocol = fee * params.protocol_share // BASIS_POINT_MAX
                lp_fee = fee - protocol
                if swap_for_y:
                    current.amount_x += bin_in
                    current.amount_y -= bin_out
                    self.reserve_x += user_in
                    self.reserve_y -= user_out
                else:
                    current.amount_y += bin_in
                    current.amount_x -= bin_out
                    self.reserve_y += user_in
                    self.reserve_x -= user_out
                self._accrue_fee(current, token_is_x, lp_fee, protocol)
                left -= user_in
                total_in += user_in
                total_out += user_out
                total_lp += lp_fee
                total_protocol += protocol
                crossed += 1
            if left <= 0:
                break
            nxt = self._next_liquid_bin(active, swap_for_y)
            if stop_bin_id is not None:
                offset_stop = (stop_bin_id - active) * direction
                offset_next = None if nxt is None else (nxt - active) * direction
                if offset_stop < 0:
                    break
                if offset_next is None or offset_stop <= offset_next:
                    active = stop_bin_id
                    break
            if nxt is None:
                if max_out > 0:
                    edge = active + direction
                    if MIN_BIN_ID <= edge <= MAX_BIN_ID:
                        active = edge
                break
            active = nxt
        self.active_id = active
        if self.active_id != initial_active:
            self.last_update_timestamp = now
        return SwapResult(total_in, total_out, total_lp, total_protocol, crossed, self.active_id)

    def _update_references(self, now: int) -> None:
        """Met a jour les references de volatilite, sans toucher last_update_timestamp.

        Verification on-chain (LiteSVM, pool SOL-USDC) : le timestamp n'est ecrit que
        lorsque la bin active change (fin de swap), jamais sur un swap qui reste dans
        la bin active. Les references, elles, sont recalculees a chaque swap.
        """
        params = self.params
        elapsed = now - self.last_update_timestamp
        if elapsed >= params.filter_period:
            self.index_reference = self.active_id
            if elapsed < params.decay_period:
                self.volatility_reference = (
                    self.volatility_accumulator * params.reduction_factor // BASIS_POINT_MAX
                )
            else:
                self.volatility_reference = 0

    def _update_volatility_accumulator(self, active_id: int) -> None:
        delta = abs(self.index_reference - active_id)
        accumulator = self.volatility_reference + delta * BASIS_POINT_MAX
        self.volatility_accumulator = min(accumulator, self.params.max_volatility_accumulator)

    def _accrue_fee(self, current: Bin, token_is_x: bool, lp_fee: int, protocol: int) -> None:
        if token_is_x:
            self.protocol_fee_x += protocol
        else:
            self.protocol_fee_y += protocol
        if lp_fee == 0:
            return
        supply = current.liquidity_supply >> SCALE_OFFSET
        if supply == 0:
            if token_is_x:
                self.protocol_fee_x += lp_fee
            else:
                self.protocol_fee_y += lp_fee
            return
        delta = (lp_fee << SCALE_OFFSET) // supply
        if token_is_x:
            current.fee_x_per_share += delta
            self.lp_fee_x += lp_fee
        else:
            current.fee_y_per_share += delta
            self.lp_fee_y += lp_fee

    def total_fee_rate(self) -> int:
        rate = self.params.total_fee_rate(self.volatility_accumulator)
        if self.params.fee_scale != 1.0:
            rate = min(int(rate * self.params.fee_scale), MAX_FEE_RATE)
        return rate

    def price_float(self) -> float:
        """Prix du bin actif en Y brut par X brut, en flottant (pour les observations)."""
        return self.price(self.active_id) / float(1 << SCALE_OFFSET)
