"""Politiques de reference (heuristiques) pour comparer le transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from meteora_lp.env import ACTION_TYPES, SIDE_FRACTIONS, WIDTH_PCTS, LPEnv

KEEP = 0
REPOSITION = 1
SPOT = 0
MID_SIDE = SIDE_FRACTIONS.index(0.5)


def nearest_width(target_pct: float) -> int:
    return min(range(len(WIDTH_PCTS)), key=lambda i: abs(WIDTH_PCTS[i] - target_pct))


@dataclass
class FixedRange:
    width_index: int = nearest_width(0.20)

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        if decision == 0:
            return [REPOSITION, self.width_index, MID_SIDE, SPOT]
        return [KEEP, 0, 0, 0]


@dataclass
class Periodic:
    every: int = 12
    coverage: float = 2.0

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        if decision % self.every:
            return [KEEP, 0, 0, 0]
        return [REPOSITION, self._width(info), MID_SIDE, SPOT]

    def _width(self, info: dict) -> int:
        horizon = math.sqrt(self.every)
        target = self.coverage * info["vol_slow"] * horizon
        return nearest_width(float(np.clip(target, 0.02, 0.35)))


@dataclass
class OutOfRange:
    coverage: float = 2.0
    horizon: int = 12

    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        if info["has_position"] and info["in_range"]:
            return [KEEP, 0, 0, 0]
        target = self.coverage * info["vol_slow"] * math.sqrt(self.horizon)
        return [REPOSITION, nearest_width(float(np.clip(target, 0.02, 0.35))), MID_SIDE, SPOT]


@dataclass
class RandomPolicy:
    def act(self, info: dict, decision: int, rng: np.random.Generator) -> list[int]:
        return [int(rng.integers(len(ACTION_TYPES))), int(rng.integers(len(WIDTH_PCTS))),
                int(rng.integers(len(SIDE_FRACTIONS))), int(rng.integers(3))]


def run_episode(policy, env: LPEnv, seed: int) -> dict:
    rng = np.random.default_rng(seed + 7919)
    env.reset(seed=seed)
    info = env.last_info
    hedged = []
    in_range = []
    equities = []
    done = False
    decision = 0
    while not done:
        action = policy.act(info, decision, rng)
        _, reward, done, info = env.step(action)
        hedged.append(reward)
        in_range.append(info["in_range"])
        equities.append(info["equity_sol"])
        decision += 1
    peak = -float("inf")
    drawdown = 0.0
    for value in equities:
        peak = max(peak, value)
        if peak > 0:
            drawdown = min(drawdown, (value - peak) / peak)
    return {
        "return": 100.0 * float(info["D"]),
        "hedged_return": float(sum(hedged)),
        "final_D": float(info["D"]),
        "fees_sol": float(info["fee_total_sol"]),
        "repositions": int(info["repositions"]),
        "equity_sol": float(info["equity_sol"]),
        "hodl_sol": float(info["hodl_sol"]),
        "in_range_pct": float(sum(in_range) / len(in_range)) if in_range else 0.0,
        "max_drawdown_pct": 100.0 * drawdown,
    }
