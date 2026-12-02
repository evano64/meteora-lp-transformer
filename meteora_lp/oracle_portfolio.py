"""Oracle hindsight dynamique pour le portefeuille LP 5 min.

A chaque decision, l'oracle evalue les actions possibles en simulant la
position jusqu'a sa meilleure sortie future (pic de net apres couts, sortie de
range, ou fin d'episode). Les labels servent ensuite de teacher BC.

Ce n'est pas un DP global : c'est un oracle receding-horizon, mais il utilise
les barres futures et une sortie dynamique, contrairement a la regle causale du
modele 800k.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from meteora_lp.portfolio_env import (
    BARS,
    SIDES,
    WARMUP,
    WIDTHS,
    PortfolioEnv,
    _safe,
    _unit_xy,
)

# Sous-grille pour limiter le cout : 4 largeurs x 3 sides.
WIDTH_IDX = (1, 2, 3, 4)   # 5 %, 10 %, 20 %, 35 %
SIDE_IDX = (0, 2, 4)       # 0 %, 50 %, 100 %
COOLDOWN_BARS = 12         # 1 h apres une sortie avant de reouvrir
ENTRY_EDGE = 0.002         # +0.2 % de net minimum pour ouvrir
MIN_HOLD_BARS = 12         # 1 h de tenue minimum avant switch/reposition


def _xy_vec(pa, pb, p):
    """Version vectorisee de _unit_xy."""
    pa = np.asarray(pa, np.float64)
    pb = np.asarray(pb, np.float64)
    p = np.asarray(p, np.float64)
    x_low = 1.0 / np.sqrt(pa) - 1.0 / np.sqrt(pb)
    y_high = np.sqrt(pb) - np.sqrt(pa)
    x_mid = 1.0 / np.sqrt(p) - 1.0 / np.sqrt(pb)
    y_mid = np.sqrt(p) - np.sqrt(pa)
    x = np.where(p <= pa, x_low, np.where(p >= pb, 0.0, x_mid))
    y = np.where(p <= pa, 0.0, np.where(p >= pb, y_high, y_mid))
    return x, y


def open_exit_curve(close, fees, tvl, tax, width: float, side: float,
                    range_bound: bool = False):
    """Pour chaque t, meilleure equite realisee en ouvrant a t.

    range_bound=True : on sort au dernier bar encore dans le range (LP pur,
    pas d'exposition directionnelle hors range). Le net est garanti >= cash
    si l'oracle choisit cash quand aucun trade n'est positif.
    """
    close = np.asarray(close, np.float64)
    fees = np.asarray(fees, np.float64)
    T = close.size
    p0 = close
    pa = p0 * (1.0 - side * width)
    pb = p0 * (1.0 + (1.0 - side) * width)
    x0, y0 = _xy_vec(pa, pb, p0)
    unit = x0 * p0 + y0
    L = 0.98 / np.maximum(unit, 1e-12)
    open_tax = L * x0 * p0 * tax
    open_cost = 0.98 * 0.002
    cash0 = 1.0 - 0.98 - open_tax - open_cost

    p = p0[None, :]
    x, y = _xy_vec(pa[:, None], pb[:, None], p)
    val = L[:, None] * (x * p + y)
    inr = (p >= pa[:, None]) & (p <= pb[:, None])
    fees_prev = np.concatenate(([0.0], fees[:-1]))
    fee = np.where(inr, val / np.maximum(tvl + val, 1e-12) * fees_prev[None, :], 0.0)
    cum = np.cumsum(fee, axis=1)
    cum_t = cum[np.arange(T), np.arange(T)]
    cash = cash0[:, None] + cum - cum_t[:, None]
    exit_tax = L[:, None] * x * p * tax
    exit_cost = 0.002 * val
    eq = cash + val - exit_tax - exit_cost
    valid = np.triu(np.ones((T, T), dtype=bool), 1)
    eq_masked = np.where(valid, eq, -np.inf)
    if range_bound:
        out = (~inr) & valid
        first_out = np.where(out.any(axis=1), out.argmax(axis=1), T)
        last_in = np.where(first_out == T, T - 1, first_out - 1)
        last_in = np.maximum(last_in, np.arange(T))
        eq_now = cash0 + 0.98 - L * x0 * p0 * tax - 0.002 * 0.98
        rows = np.arange(T)
        exit_eq = np.where(last_in > rows, eq_masked[rows, last_in], eq_now)
        best_u = last_in
        best_eq = np.where(np.isfinite(exit_eq), exit_eq, 0.0)
    else:
        best_u = eq_masked.argmax(axis=1)
        best_eq = eq_masked[np.arange(T), best_u]
        best_eq = np.where(np.isfinite(best_eq), best_eq, 0.0)
    return best_eq.astype(np.float32), best_u.astype(np.int32)


def position_exit_curve(close, fees, tvl, tax, pos, cash, t: int):
    """Meilleure equite realisee en gardant la position courante et en sortant
    au meilleur moment u >= t. Retourne (best_equity, best_u)."""
    p = np.asarray(close[t:], np.float64)
    pa, pb, L = float(pos["pa"]), float(pos["pb"]), float(pos["L"])
    x, y = _xy_vec(pa, pb, p)
    val = L * (x * p + y)
    inr = (p >= pa) & (p <= pb)
    # fees_prev[0] = 0 (pas de nouvelle fee a u=t), puis fees[t], fees[t+1]...
    fees_prev = np.concatenate(([0.0], np.asarray(fees[t:BARS - 1], np.float64)))
    n = p.size
    fees_prev = fees_prev[:n]
    fee = np.where(inr, val / np.maximum(tvl + val, 1e-12) * fees_prev, 0.0)
    cum = np.cumsum(fee)
    exit_tax = L * x * p * tax
    exit_cost = 0.002 * val
    eq = cash + cum + val - exit_tax - exit_cost
    idx = int(eq.argmax())
    return float(eq[idx]), int(t + idx)


@dataclass
class OracleStep:
    cand: np.ndarray
    glob: np.ndarray
    action: tuple[int, int, int, int]


class OracleTeacher:
    """Oracle hindsight pour un panel. Reutilise le meme env pour le rollout."""

    def __init__(self, panel: dict):
        self.env = PortfolioEnv(panel)
        self.close = self.env.close
        self.fees = self.env.fees
        self.tvl = self.env.tvl_sol
        self.tax = self.env.tax
        self.k = self.env.k
        self.last_exit_t = -10**9
        self.best_trade = None
        self.traded = False
        self.curves: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        for pool in range(self.k):
            for wi in WIDTH_IDX:
                for si in SIDE_IDX:
                    self.curves[(pool, wi, si)] = open_exit_curve(
                        self.close[pool], self.fees[pool], float(self.tvl[pool]),
                        float(self.tax[pool]), float(WIDTHS[wi]), float(SIDES[si]),
                        range_bound=True,
                    )
        best_net = -1e9
        best = None
        for (pool, wi, si), (eq, u) in self.curves.items():
            for t in range(WARMUP, BARS):
                v = float(eq[t])
                if v > best_net:
                    best_net = v
                    best = (pool, wi, si, t, int(u[t]))
        if best is not None and best[3] < best[4] and best_net > 1.0 + ENTRY_EDGE:
            pool, wi, si, t0, u0 = best
            self.best_trade = (best_net, t0, u0, pool, wi, si)

    def action(self, env: PortfolioEnv | None = None):
        env = env or self.env
        t = int(env.t)
        if self.best_trade is None:
            return (3, 0, 0, 0)
        _net, t0, u0, pool, wi, si = self.best_trade
        if env.pos is None:
            if (not self.traded) and t == t0:
                self.traded = True
                return (1, int(pool), int(wi), int(si))
            return (3, 0, 0, 0)
        if t >= u0:
            return (3, 0, 0, 0)
        price = float(env.close[env.pool, t])
        if env.pos["pa"] <= price <= env.pos["pb"]:
            return (0, 0, 0, 0)
        return (3, 0, 0, 0)


def run_oracle_episode(panel: dict):
    teacher = OracleTeacher(panel)
    env = teacher.env
    cand, glob = env.reset()
    steps: list[OracleStep] = []
    for _ in range(BARS):
        if env.t >= BARS:
            break
        action = teacher.action(env)
        steps.append(OracleStep(cand.copy(), glob.copy(), action))
        (cand, glob), _, done, _info = env.step(*action)
        if done:
            break
    return steps, env.info()
