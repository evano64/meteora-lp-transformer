"""Modele de frais "champ moyen" partage par le benchmark et le fine-tuning.

La part de l'agent dans les frais est estimee a partir de la valeur de sa position
et de la valeur de la liquidite on-chain dans son range. Les bins absents du
snapshot recoivent une valeur plancher (valeur moyenne d'un bin du pool).
"""

from __future__ import annotations

import bisect
import math

from meteora_lp.dlmm.qmath import price_from_id

SOL_PRICE = 71.9


class PoolLiquidity:
    """Valeur de la liquidite on-chain par bin, avec somme de prefixe."""

    def __init__(self, bins: dict, floor_value: int = 0) -> None:
        values = {int(key): int(value[2]) >> 64 for key, value in bins.items()}
        self.ids = sorted(values)
        self.values = [values[i] for i in self.ids]
        self.prefix = [0]
        for value in self.values:
            self.prefix.append(self.prefix[-1] + value)
        self.floor_value = int(floor_value)

    def range_value(self, lower: int, upper: int) -> int:
        if upper < lower:
            return 0
        left = bisect.bisect_left(self.ids, lower)
        right = bisect.bisect_right(self.ids, upper)
        present = self.prefix[right] - self.prefix[left]
        missing = max(0, (upper - lower + 1) - (right - left))
        return present + missing * self.floor_value


def position_price_bounds(env, bin_step: int) -> tuple[float, float] | None:
    position = getattr(env, "position", None)
    if position is None:
        return None
    try:
        low = price_from_id(position.lower_bin_id, bin_step) / (1 << 64)
        high = price_from_id(position.upper_bin_id + 1, bin_step) / (1 << 64)
    except Exception:
        return None
    if low <= 0 or high <= 0:
        return None
    return low, high


class MeanFieldFeeModel:
    """Attribue a l'agent les frais reels de chaque bougie (volume x taux x part)."""

    def __init__(
        self,
        raw_bins: dict,
        floor_value: int,
        bin_step: int,
        token_decimals: int,
        fee_rate: float,
        lp_share: float,
        bars: list[dict],
        sol_price: float = SOL_PRICE,
    ) -> None:
        self.liquidity = PoolLiquidity(raw_bins, floor_value=floor_value)
        self.bin_step = int(bin_step)
        self.token_decimals = int(token_decimals)
        self.fee_rate = float(fee_rate)
        self.lp_share = float(lp_share)
        self.bars = bars
        self.sol_price = float(sol_price)
        self.raw_factor = 10.0 ** (9 - self.token_decimals)

    def fee(self, env, decision: int) -> int:
        """Frais de la bougie `decision`, en lamports, ajoutes au wallet par l'env."""
        position = getattr(env, "position", None)
        if position is None or decision < 0 or decision >= len(self.bars):
            return 0
        bounds = position_price_bounds(env, self.bin_step)
        if bounds is None:
            return 0
        bar = self.bars[decision]
        low = float(bar["low"]) * self.raw_factor
        high = float(bar["high"]) * self.raw_factor
        close = float(bar["close"]) * self.raw_factor
        if high <= 0 or close <= 0:
            return 0
        if high - low <= 1e-18:
            overlap = 1.0 if bounds[0] <= close <= bounds[1] else 0.0
        else:
            overlap = max(0.0, min(high, bounds[1]) - max(low, bounds[0])) / (high - low)
            overlap = min(1.0, overlap)
        if overlap <= 0:
            return 0
        x, y = position.amounts(env.pool)
        agent_value = x * close + y
        if agent_value <= 0:
            return 0
        real_value = self.liquidity.range_value(position.lower_bin_id, position.upper_bin_id)
        share = agent_value / (real_value + agent_value)
        fee_sol = (
            (float(bar["volume"]) / self.sol_price)
            * self.fee_rate
            * self.lp_share
            * share
            * overlap
        )
        return int(fee_sol * 1_000_000_000)
