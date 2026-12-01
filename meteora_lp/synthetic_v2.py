"""Generateur synthetique v2 — episodes 5 min realistes pour LP memecoin.

Objectif : produire des episodes varies mais plausibles, avec :
- un facteur marche commun (correlation entre pools) + idio ;
- volatilite stochastique, regimes, sauts, tendance/range, cycle de vie ;
- volume et swaps autocorreles, spikes, pools morts ;
- fees variables (base + composante vol + spikes) ;
- TVL, bin step, taxe de transfert, launchpad, rug ;
- format compatible `real_bars` (bars.jsonl + index.pkl) et panneaux top-K.

Le generateur est calibre sur les distributions reelles observees dans
`real_bars_full` (vol 5 min, jumps, kurtosis, volume, fee/volume, bin steps).
Il ne remplace pas le reel 2026 ; il sert a la robustesse et aux stress tests.
"""
from __future__ import annotations

import json
import math
import pathlib
import pickle
import zlib
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np

SOL_PRICE = 71.9
BARS = 288
BIN_STEPS = [1, 2, 4, 5, 8, 10, 15, 16, 20, 25, 30, 50, 75, 80, 100, 125, 150, 160, 200, 250]
BIN_WEIGHTS = [2, 1, 2, 1, 1, 2, 1, 1, 4, 2, 1, 3, 1, 8, 20, 8, 1, 1, 9, 10]
BASE_FEES_BPS = [15, 25, 40, 60, 100, 200, 300]
BASE_FEE_WEIGHTS = [10, 15, 15, 15, 20, 15, 10]


@dataclass
class PoolSpec:
    pool: str
    name: str
    bin_step: int
    decimals: int
    base_fee_bps: float
    tvl_usd: float
    turnover: float          # volume / TVL / day
    vol_daily: float         # log-return std / day
    jump_rate: float         # per bar
    jump_scale: float        # in sigma units
    trend: float             # total drift over the day
    mean_revert: float       # 0 = martingale, >0 = OU speed
    lifecycle_amp: float
    lifecycle_tau: float     # bars
    fee_spike_prob: float
    fee_spike_mult: float
    tax_bps: int
    launchpad: bool
    rug_prob: float
    avg_trade_sol: float
    dead: bool


def _log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_pool_spec(rng, idx: int, *, dead_prob: float = 0.78) -> PoolSpec:
    dead = bool(rng.random() < dead_prob)
    bin_step = int(rng.choice(BIN_STEPS, p=np.asarray(BIN_WEIGHTS) / sum(BIN_WEIGHTS)))
    base_fee = float(rng.choice(BASE_FEES_BPS, p=np.asarray(BASE_FEE_WEIGHTS) / sum(BASE_FEE_WEIGHTS)))
    # TVL : melange petits pools actifs / gros pools / pools morts
    u = rng.random()
    if dead:
        tvl = _log_uniform(rng, 200, 8_000)
    elif u < 0.55:
        tvl = _log_uniform(rng, 8_000, 80_000)
    elif u < 0.90:
        tvl = _log_uniform(rng, 80_000, 500_000)
    else:
        tvl = _log_uniform(rng, 500_000, 3_000_000)
    turnover = _log_uniform(rng, 0.005, 0.08) if dead else _log_uniform(rng, 0.08, 2.2)
    if dead:
        vol_daily = _log_uniform(rng, 0.03, 0.15)
    elif rng.random() < 0.25:
        vol_daily = _log_uniform(rng, 0.80, 2.20)
    else:
        vol_daily = _log_uniform(rng, 0.12, 0.55)
    # 30 % range / 20 % pump / 20 % dump / 30 % normal
    regime = rng.random()
    if regime < 0.30:
        trend = 0.0
        mr = _log_uniform(rng, 0.02, 0.25)
    elif regime < 0.50:
        trend = float(rng.uniform(0.15, 0.65))
        mr = 0.0
    elif regime < 0.70:
        trend = float(rng.uniform(-0.65, -0.15))
        mr = 0.0
    else:
        trend = float(rng.uniform(-0.25, 0.25))
        mr = 0.0
    jump_rate = _log_uniform(rng, 1 / 500, 1 / 60) if not dead else _log_uniform(rng, 1 / 6000, 1 / 2000)
    jump_scale = float(rng.uniform(4.0, 10.0))
    life_amp = float(rng.uniform(0.0, 2.5)) if rng.random() < 0.45 else 0.0
    life_tau = _log_uniform(rng, 12, 180)
    fee_spike_prob = _log_uniform(rng, 0.0005, 0.02) if not dead else 0.0
    fee_spike_mult = float(rng.uniform(1.5, 8.0))
    tax_bps = 0
    if rng.random() < 0.18:
        tax_bps = int(rng.choice([100, 200, 300, 500], p=[0.25, 0.35, 0.25, 0.15]))
    launchpad = bool(rng.random() < 0.35)
    rug_prob = 0.06 if launchpad else 0.02
    avg_trade = _log_uniform(rng, 0.2, 6.0)
    return PoolSpec(
        pool=f"SYN{idx:08d}" + "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ123456789"), size=32)),
        name=f"SYN{idx}-SOL",
        bin_step=bin_step, decimals=6, base_fee_bps=base_fee,
        tvl_usd=tvl, turnover=turnover, vol_daily=vol_daily,
        jump_rate=jump_rate, jump_scale=jump_scale, trend=trend,
        mean_revert=mr, lifecycle_amp=life_amp, lifecycle_tau=life_tau,
        fee_spike_prob=fee_spike_prob, fee_spike_mult=fee_spike_mult,
        tax_bps=tax_bps, launchpad=launchpad, rug_prob=rug_prob,
        avg_trade_sol=avg_trade, dead=dead,
    )


def market_factor(rng, n=BARS):
    """Facteur marche commun : vol stochastique, regimes, sauts."""
    daily_sd = _log_uniform(rng, 0.15, 0.75)
    sigma0 = daily_sd / math.sqrt(n)
    phi = float(rng.uniform(0.995, 0.9995))
    vol_sd = float(rng.uniform(0.30, 0.60))
    nu = vol_sd * math.sqrt(1 - phi * phi)
    p_switch = 1.0 / rng.uniform(120, 1200)
    jump_rate = _log_uniform(rng, 1 / 3000, 1 / 400)
    jump_scale = float(rng.uniform(2.0, 5.0)) * sigma0
    df = float(rng.uniform(2.5, 5.5))
    t_scale = math.sqrt(df / (df - 2.0))
    z = rng.standard_t(df, size=n) / t_scale
    zh = rng.standard_normal(n)
    jump = rng.normal(0, jump_scale, n) * (rng.random(n) < jump_rate)
    switch = rng.random(n) < p_switch
    states = rng.integers(3, size=n)
    mult = np.array([0.5, 1.0, 1.7])
    logret = np.zeros(n)
    sigma = np.zeros(n)
    activity = np.zeros(n)
    h = 0.0
    state = int(rng.integers(3))
    x = 0.0
    for t in range(n):
        if switch[t]:
            state = int(states[t])
        h = phi * h + nu * zh[t]
        s = sigma0 * mult[state] * math.exp(h - 0.5 * vol_sd * vol_sd)
        shock = s * float(z[t]) + float(jump[t])
        x += -0.5 * s * s + shock
        logret[t] = shock
        sigma[t] = s
        activity[t] = math.exp(h) * mult[state] * (1 + 0.5 * abs(shock) / max(s, 1e-12))
    return logret, sigma, activity


def pool_path(spec: PoolSpec, market_ret, market_sigma, market_activity, rng):
    n = len(market_ret)
    beta = float(rng.uniform(0.15, 0.70))
    idio_sd = spec.vol_daily / math.sqrt(n) * float(rng.uniform(0.35, 0.95))
    phi = float(rng.uniform(0.995, 0.9995))
    vol_sd = float(rng.uniform(0.30, 0.60))
    nu = vol_sd * math.sqrt(1 - phi * phi)
    df = float(rng.uniform(2.5, 5.5))
    t_scale = math.sqrt(df / (df - 2.0))
    z = rng.standard_t(df, size=n) / t_scale
    zh = rng.standard_normal(n)
    idio = np.zeros(n)
    idio_sigma = np.zeros(n)
    h = 0.0
    x = 0.0
    anchor = 0.0
    life = 1.0 + spec.lifecycle_amp * np.exp(-np.arange(n) / max(spec.lifecycle_tau, 1))
    for t in range(n):
        h = phi * h + nu * zh[t]
        s = idio_sd * math.exp(h - 0.5 * vol_sd * vol_sd) * life[t]
        shock = s * float(z[t])
        drift = spec.trend / n - 0.5 * s * s
        if spec.mean_revert > 0:
            drift += -spec.mean_revert * x
        x += drift + shock
        idio[t] = shock
        idio_sigma[t] = s
    ret = beta * market_ret + idio
    log_price = np.cumsum(ret)
    price = np.exp(log_price)
    return price, ret, idio_sigma, life, market_activity


def generate_bars(spec: PoolSpec, rng, start_ts: int, epoch: int, market=None):
    if market is None:
        market = market_factor(rng)
    mret, msig, mact = market
    price, ret, isig, life, mact = pool_path(spec, mret, msig, mact, rng)
    n = len(price)
    open_ = np.empty(n)
    close = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)
    prev = 1.0
    sigma_bar = spec.vol_daily / math.sqrt(n)
    for t in range(n):
        o = prev
        c = price[t]
        u = abs(rng.normal(0, max(sigma_bar * 0.60, 1e-4)))
        hi = max(o, c) * math.exp(u)
        lo = min(o, c) * math.exp(-u)
        open_[t] = o
        close[t] = c
        high[t] = hi
        low[t] = lo
        prev = c
    # Rug : crash brutal + volume spike puis mort
    rug_at = None
    if rng.random() < spec.rug_prob and not spec.dead:
        rug_at = int(rng.integers(36, n - 12))
        drop = float(rng.uniform(0.45, 0.9))
        close[rug_at:] *= (1 - drop)
        open_[rug_at:] = np.concatenate(([close[rug_at - 1]], close[rug_at:-1]))
        high[rug_at:] = np.maximum(open_[rug_at:], close[rug_at:]) * (1 + 0.02)
        low[rug_at:] = np.minimum(open_[rug_at:], close[rug_at:]) * (1 - 0.02)
    # Volume : base * activite autoregressee * vol * spikes
    base_vol = spec.tvl_usd / SOL_PRICE * spec.turnover / n
    av = np.zeros(n)
    h = 0.0
    for t in range(n):
        h = 0.94 * h + rng.normal(0, 0.35)
        av[t] = math.exp(h)
    av = np.clip(av, 0.1, 8.0)
    vol_noise = rng.lognormal(0, 0.35, n)
    act = av * vol_noise * (0.7 + 1.6 * np.abs(ret) / max(sigma_bar, 1e-9)) * life
    if spec.dead:
        act *= 0.04
    if rug_at is not None:
        act[rug_at] *= 8.0
        act[rug_at + 1:] *= 0.15
    # spikes de volume
    spike = rng.random(n) < (spec.fee_spike_prob * 2.0)
    act[spike] *= rng.uniform(2.0, 10.0, spike.sum())
    volume = np.maximum(0.0, base_vol * act)
    zero_p = 0.85 if spec.dead else 0.02
    zero_mask = rng.random(n) < zero_p
    volume[zero_mask] = 0.0
    # swaps
    avg_trade = max(spec.avg_trade_sol, 1.0)
    swaps = np.maximum(0, rng.poisson(np.maximum(volume / avg_trade, 0.0))).astype(int)
    # fees : base + variable + spikes
    sigma_bar = spec.vol_daily / math.sqrt(n)
    fee_rate = spec.base_fee_bps / 10_000.0 + 0.0020 * (sigma_bar / 0.01)
    fee_rate = np.full(n, fee_rate)
    fee_spike = rng.random(n) < spec.fee_spike_prob
    fee_rate[fee_spike] *= spec.fee_spike_mult
    fee_rate = np.clip(fee_rate, 0.0001, 0.08)
    fees = volume * fee_rate * rng.lognormal(0, 0.15, n)
    fees[zero_mask] = 0.0
    if spec.dead:
        fees *= 0.3
    # TVL peut bouger lentement ; le meta garde le niveau de depart
    bars = []
    for t in range(n):
        bars.append({
            "pool": spec.pool, "name": spec.name, "epoch": epoch,
            "timestamp": start_ts + t * 300,
            "open": float(open_[t]), "high": float(high[t]),
            "low": float(low[t]), "close": float(close[t]),
            "volume_sol": float(volume[t]), "fees_sol": float(fees[t]),
            "swaps": int(swaps[t]), "bin_step": spec.bin_step, "decimals": spec.decimals,
        })
    meta = {
        "name": spec.name, "bin_step": spec.bin_step, "decimals": spec.decimals,
        "tvl": spec.tvl_usd, "tax_bps": spec.tax_bps, "launchpad": spec.launchpad,
        "rug": rug_at is not None, "dead": spec.dead,
        "vol_daily": spec.vol_daily, "turnover": spec.turnover,
        "base_fee_bps": spec.base_fee_bps, "mean_revert": spec.mean_revert,
        "trend": spec.trend,
    }
    return bars, meta


def generate_dataset(out_dir, n_groups=500, k=5, seed=0, start_ts=1767225600, shard=0):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bars_path = out / "bars.jsonl"
    panels_path = out / "panels.jsonl"
    episodes = []
    pool_meta = {}
    offset = 0
    idx = 0
    with bars_path.open("w") as fb, panels_path.open("w") as fp:
        for g in range(n_groups):
            start = int(start_ts + g * 86400)
            market = market_factor(rng)
            group_pools = []
            for j in range(k):
                spec = sample_pool_spec(rng, idx)
                idx += 1
                spec.pool = f"SYN{shard:03d}{idx:08d}" + spec.pool[-32:]
                spec.name = f"SYN{shard:03d}{idx}-SOL"
                bars, meta = generate_bars(spec, rng, start, g, market=market)
                first = offset
                for b in bars:
                    line = json.dumps(b, separators=(",", ":")) + "\n"
                    fb.write(line)
                    offset += len(line)
                last = offset
                ep = {"pool": spec.pool, "epoch": g, "half": 0, "start": first, "end": last,
                      "bars": len(bars), "name": spec.name, "bin_step": spec.bin_step,
                      "decimals": spec.decimals}
                episodes.append(ep)
                group_pools.append({"episode": len(episodes) - 1, "pool": spec.pool,
                                    "name": spec.name, "meta": meta})
                pool_meta[spec.pool] = meta
            fp.write(json.dumps({"group": g, "start_ts": start, "pools": group_pools}, separators=(",", ":")) + "\n")
    index = {"bars_file": str(bars_path), "episodes": episodes, "meta": {"generator": "synthetic_v2", "n_groups": n_groups, "k": k, "shard": shard}}
    (out / "index.pkl").write_bytes(pickle.dumps(index))
    (out / "meta.json").write_text(json.dumps({"pools": pool_meta}, separators=(",", ":")))
    return out, len(episodes)
