"""Trajectoires de prix synthetiques de type memecoin, sans drift directionnel.

Construction classique : log-prix martingale, volatilite stochastique a memoire
longue (AR(1) sur le log-vol), cycle de vie (hype au lancement qui s'eteint),
regimes calme / normal / hype, sauts de Poisson compenses, bruit a queues epaisses
(Student-t). Une part des marches est en range (retour a la moyenne), comme un
coin qui oscille. Les parametres sont retires a chaque episode : il n'y a pas de
trajectoire a apprendre, seulement une gestion de liquidite a adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MINUTES_PER_DAY = 1440
REGIME_MULTIPLIERS = (0.5, 1.0, 1.7)


@dataclass(frozen=True)
class MarketPath:
    log_price: np.ndarray
    activity: np.ndarray
    sigma: np.ndarray
    params: dict = field(default_factory=dict)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_market(rng: np.random.Generator, minutes: int, mean_reversion_prob: float = 0.0) -> MarketPath:
    daily_sd = _log_uniform(rng, 0.2, 0.8)
    sigma_min = daily_sd / math.sqrt(MINUTES_PER_DAY * 1.8)
    p_switch = 1.0 / rng.uniform(200.0, 2000.0)
    phi = float(rng.uniform(0.985, 0.997))
    vol_sd = float(rng.uniform(0.2, 0.5))
    nu = vol_sd * math.sqrt(1.0 - phi * phi)
    life_amp = float(rng.uniform(0.0, 2.0))
    life_tau = _log_uniform(rng, 30.0, 720.0)
    jump_rate = _log_uniform(rng, 1 / 3000, 1 / 300)
    jump_scale = float(rng.uniform(2.0, 5.0)) * sigma_min
    df = float(rng.uniform(3.5, 8.0))
    mean_reverting = bool(rng.random() < mean_reversion_prob)
    kappa = math.log(2.0) / _log_uniform(rng, 60.0, 1440.0)
    jump_comp = jump_rate * (math.exp(0.5 * jump_scale**2) - 1.0)
    t_scale = math.sqrt(df / (df - 2.0))

    z_h = rng.standard_normal(minutes)
    shocks = rng.standard_t(df, size=minutes) / t_scale
    jump_flags = rng.random(minutes) < jump_rate
    jump_sizes = rng.normal(0.0, jump_scale, size=minutes) * jump_flags
    switch_flags = rng.random(minutes) < p_switch
    switch_states = rng.integers(3, size=minutes)

    log_price = np.zeros(minutes + 1)
    activity = np.zeros(minutes)
    sigma = np.zeros(minutes)
    state = int(rng.integers(3))
    h = 0.0
    x = 0.0
    for t in range(minutes):
        if switch_flags[t]:
            state = int(switch_states[t])
        h = phi * h + nu * z_h[t]
        life = 1.0 + life_amp * math.exp(-t / life_tau)
        s = sigma_min * REGIME_MULTIPLIERS[state] * math.exp(h - 0.5 * vol_sd * vol_sd) * life
        jump = float(jump_sizes[t])
        drift = -kappa * x if mean_reverting else -0.5 * s * s - jump_comp
        shock_term = s * float(shocks[t]) + jump
        x += drift + shock_term
        log_price[t + 1] = x
        sigma[t] = s
        activity[t] = math.exp(h) * REGIME_MULTIPLIERS[state] * life * (1.0 + 0.3 * abs(shock_term) / s)

    params = {
        "daily_sd": daily_sd,
        "vol_sd": vol_sd,
        "jump_comp": float(jump_comp),
        "mirrored": False,
        "mean_reverting": mean_reverting,
        "p_switch": float(p_switch),
        "life_amp": life_amp,
        "life_tau": life_tau,
        "jump_rate": jump_rate,
        "jump_scale": jump_scale,
        "student_df": df,
        "phi": phi,
        "nu": nu,
    }
    return MarketPath(log_price=log_price, activity=activity, sigma=sigma, params=params)


def sample_garch(rng: np.random.Generator, minutes: int) -> MarketPath:
    """GARCH(1,1) avec chocs Student-t : famille volontairement differente du SVJ.

    Pas de regimes, pas de cycle de vie, pas de sauts : la volatilite ne provient
    que du clustering GARCH. Sert de test de transfert (la politique a-t-elle appris
    une technique de LP ou les specificites du generateur d'entrainement ?).
    """
    daily_sd = _log_uniform(rng, 0.2, 0.8)
    target_var = daily_sd * daily_sd / (MINUTES_PER_DAY * 1.8)
    alpha = float(rng.uniform(0.03, 0.12))
    persistence = float(rng.uniform(0.85, 0.97))
    beta = max(0.0, persistence - alpha)
    omega = target_var * (1.0 - alpha - beta)
    df = float(rng.uniform(3.5, 8.0))
    t_scale = math.sqrt(df / (df - 2.0))
    shocks = rng.standard_t(df, size=minutes) / t_scale

    log_price = np.zeros(minutes + 1)
    activity = np.zeros(minutes)
    sigma = np.zeros(minutes)
    variance = target_var
    x = 0.0
    for t in range(minutes):
        s = math.sqrt(variance)
        shock = s * float(shocks[t])
        x += -0.5 * s * s + shock
        log_price[t + 1] = x
        sigma[t] = s
        activity[t] = s / math.sqrt(target_var)
        variance = omega + alpha * shock * shock + beta * variance

    params = {
        "daily_sd": daily_sd,
        "vol_sd": 0.0,
        "jump_comp": 0.0,
        "mirrored": False,
        "mean_reverting": False,
        "generator": "garch",
        "alpha": alpha,
        "beta": beta,
        "persistence": alpha + beta,
        "student_df": df,
    }
    return MarketPath(log_price=log_price, activity=activity, sigma=sigma, params=params)


def mirror_path(path: MarketPath) -> MarketPath:
    """Le meme marche retourne (x -> -x), qui reste une martingale en prix.

    Marche GBM : x = A + N avec A = somme(-1/2 sigma^2 - compensation) et N le terme de chocs.
    Le miroir garde la derive et inverse les chocs : x' = A - N = -x + 2A.
    Marche en range (Ornstein-Uhlenbeck centre sur 0) : x' = -x, symetrie exacte.
    """
    if path.params.get("mean_reverting", False):
        mirrored = -path.log_price
    else:
        drift = np.concatenate([[0.0], np.cumsum(-0.5 * path.sigma**2 - path.params["jump_comp"])])
        mirrored = -path.log_price + 2.0 * drift
    return MarketPath(
        log_price=mirrored,
        activity=path.activity,
        sigma=path.sigma,
        params={**path.params, "mirrored": True},
    )
