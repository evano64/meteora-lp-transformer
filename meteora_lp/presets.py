"""Presets de pools DLMM reels.

Valeurs lues on-chain (comptes PresetParameter2 du programme lb_clmm) : voir
scripts/validate_onchain.py. Chaque preset fixe le bin step, le frais de base
(base_factor x bin_step x 10, en 1e-9) et la courbe de frais dynamiques.
"""

from __future__ import annotations

from dataclasses import dataclass

from meteora_lp.dlmm.pool import PoolParams


@dataclass(frozen=True)
class Preset:
    name: str
    bin_step: int
    base_factor: int
    filter_period: int
    decay_period: int
    reduction_factor: int
    variable_fee_control: int
    max_volatility_accumulator: int
    protocol_share: int
    collect_fee_mode: int

    def params(self) -> PoolParams:
        return PoolParams(
            bin_step=self.bin_step,
            base_factor=self.base_factor,
            filter_period=self.filter_period,
            decay_period=self.decay_period,
            reduction_factor=self.reduction_factor,
            variable_fee_control=self.variable_fee_control,
            max_volatility_accumulator=self.max_volatility_accumulator,
            protocol_share=self.protocol_share,
            collect_fee_mode=self.collect_fee_mode,
        )


PRESETS = (
    Preset("bin100_base0.25_in", 100, 2500, 300, 1200, 5000, 7500, 150000, 1000, 0),
    Preset("bin100_base1.00_in", 100, 10000, 300, 1200, 5000, 7500, 150000, 1000, 0),
    Preset("bin80_base0.25_in", 80, 3125, 300, 1200, 5000, 7500, 150000, 1000, 0),
    Preset("bin125_base0.25_in", 125, 2000, 300, 1200, 5000, 7500, 150000, 1000, 0),
    Preset("bin25_base0.25_fast", 25, 10000, 30, 600, 5000, 15000, 350000, 1000, 0),
    Preset("bin100_base0.25_outY", 100, 2500, 300, 1200, 5000, 7500, 150000, 1000, 1),
)
