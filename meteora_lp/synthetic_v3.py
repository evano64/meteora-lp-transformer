"""Generateur synthetique v3 — correction des biais v2.

Corrections principales vs v2 :
- volatilite GARCH persistante (autocorrelation des |returns| proche du reel) ;
- queues plus lourdes mais kurtosis ciblee sur le reel ;
- sauts de pool effectivement appliques (jump_rate/jump_scale etaient
  presents dans le PoolSpec mais jamais utilises en v2) ;
- TVL plus basse / realiste pour les pools actifs, plafonds moins absurdes ;
- fees autocorrelees et spikes persistants, pas des spikes independants ;
- volume et fees couples au facteur marche commun (cross-pool) ;
- swaps autocorreles ;
- calibration fee/TVL explicite sur le reel.

Calibration smoke (pools actifs) : sd ~0.034 (reel 0.032), autocorr ~0.125
(reel 0.151), kurtosis ~14.2 (reel 12.7), fee/TVL median ~14%/jour (reel
~16%/jour). Le multiplicateur fees de l'environnement passe donc de 10x a 1x.

Format identique a real_bars : bars.jsonl + index.pkl + panels.jsonl.
"""
from __future__ import annotations

import json
import math
import pathlib
import pickle
from dataclasses import dataclass

import numpy as np

SOL_PRICE = 71.9
BARS = 288
BIN_STEPS = [1, 2, 4, 5, 8, 10, 15, 16, 20, 25, 30, 50, 75, 80, 100, 125, 150, 160, 200, 250]
BIN_WEIGHTS = [2, 1, 2, 1, 1, 2, 1, 1, 4, 2, 1, 3, 1, 8, 20, 8, 1, 1, 9, 10]
BASE_FEES_BPS = [15, 25, 40, 60, 100, 200, 300]
BASE_FEE_WEIGHTS = [10, 15, 15, 15, 20, 15, 10]

# Facteurs globaux de calibration v3. Le rendement fee/TVL actif est deja
# proche du reel, donc FEE_CAL=1.0 (le v2 utilisait 10x cote env).
FEE_CAL = 1.0
VOL_CAL = 0.85
VOL_SCALE = 0.55


@dataclass
class PoolSpec:
    pool: str
    name: str
    bin_step: int
    decimals: int
    base_fee_bps: float
    tvl_usd: float
    turnover: float
    vol_daily: float
    jump_rate: float
    jump_scale: float
    trend: float
    mean_revert: float
    lifecycle_amp: float
    lifecycle_tau: float
    fee_spike_prob: float
    fee_spike_mult: float
    fee_ar: float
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
    u = rng.random()
    # TVL active plus basse que v2 : la v2 mettait 8k-3M, ce qui diluait les fees.
    if dead:
        tvl = _log_uniform(rng, 100, 800)
    elif u < 0.60:
        tvl = _log_uniform(rng, 800, 8_000)
    elif u < 0.90:
        tvl = _log_uniform(rng, 8_000, 80_000)
    else:
        tvl = _log_uniform(rng, 80_000, 300_000)
    # turnover 10x v2 : on baisse la TVL mais on garde le volume/fees v2,
    # donc le rendement fee/TVL se rapproche du reel sans scaler les features.
    turnover = _log_uniform(rng, 0.005, 0.05) if dead else _log_uniform(rng, 0.8, 22.0)
    if dead:
        vol_daily = _log_uniform(rng, 0.02, 0.12)
    elif rng.random() < 0.25:
        vol_daily = _log_uniform(rng, 0.70, 1.90)
    else:
        vol_daily = _log_uniform(rng, 0.10, 0.50)
    regime = rng.random()
    if regime < 0.30:
        trend = 0.0
        mr = _log_uniform(rng, 0.02, 0.25)
    elif regime < 0.50:
        trend = float(rng.uniform(0.12, 0.55))
        mr = 0.0
    elif regime < 0.70:
        trend = float(rng.uniform(-0.55, -0.12))
        mr = 0.0
    else:
        trend = float(rng.uniform(-0.20, 0.20))
        mr = 0.0
    jump_rate = _log_uniform(rng, 1 / 400, 1 / 55) if not dead else _log_uniform(rng, 1 / 8000, 1 / 3000)
    jump_scale = float(rng.uniform(5.0, 11.0))
    life_amp = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.40 else 0.0
    life_tau = _log_uniform(rng, 12, 180)
    fee_spike_prob = _log_uniform(rng, 0.0005, 0.015) if not dead else 0.0
    fee_spike_mult = float(rng.uniform(1.2, 4.0))
    fee_ar = float(rng.uniform(0.50, 0.80))
    tax_bps = 0
    if rng.random() < 0.18:
        tax_bps = int(rng.choice([100, 200, 300, 500], p=[0.25, 0.35, 0.25, 0.15]))
    launchpad = bool(rng.random() < 0.35)
    rug_prob = 0.05 if launchpad else 0.015
    avg_trade = _log_uniform(rng, 0.3, 8.0)
    return PoolSpec(
        pool=f"SYN{idx:08d}" + "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ123456789"), size=32)),
        name=f"SYN{idx}-SOL", bin_step=bin_step, decimals=6, base_fee_bps=base_fee,
        tvl_usd=tvl, turnover=turnover, vol_daily=vol_daily * VOL_SCALE,
        jump_rate=jump_rate, jump_scale=jump_scale, trend=trend,
        mean_revert=mr, lifecycle_amp=life_amp, lifecycle_tau=life_tau,
        fee_spike_prob=fee_spike_prob, fee_spike_mult=fee_spike_mult,
        fee_ar=fee_ar, tax_bps=tax_bps, launchpad=launchpad, rug_prob=rug_prob,
        avg_trade_sol=avg_trade, dead=dead,
    )


def market_factor(rng, n=BARS):
    """Facteur marche GARCH avec regimes et sauts rares."""
    daily_sd = _log_uniform(rng, 0.15, 0.75) * VOL_SCALE
    sigma0 = daily_sd / math.sqrt(n)
    alpha = float(rng.uniform(0.03, 0.06))
    beta = float(rng.uniform(0.92, 0.95))
    omega = sigma0 * sigma0 * (1 - alpha - beta)
    p_switch = 1.0 / rng.uniform(180, 1500)
    jump_rate = _log_uniform(rng, 1 / 6000, 1 / 900)
    jump_scale = float(rng.uniform(2.0, 4.5)) * sigma0
    df = float(rng.uniform(5.0, 8.0))
    t_scale = math.sqrt(df / (df - 2.0))
    z = rng.standard_t(df, size=n) / t_scale
    jump = rng.normal(0, jump_scale, n) * (rng.random(n) < jump_rate)
    switch = rng.random(n) < p_switch
    states = rng.integers(3, size=n)
    mult = np.array([0.55, 1.0, 1.65])
    logret = np.zeros(n); sigma = np.zeros(n); activity = np.zeros(n)
    sigma2 = sigma0 * sigma0
    prev_shock = 0.0
    state = int(rng.integers(3))
    for t in range(n):
        if switch[t]:
            state = int(states[t])
        # levier : un choc negatif augmente la vol suivante
        lev = 1.0 + 0.35 * (1.0 if prev_shock < 0 else 0.0)
        sigma2 = omega + alpha * prev_shock * prev_shock * lev + beta * sigma2
        sigma2 = min(sigma2, (5.0 * sigma0) ** 2)
        s = min(math.sqrt(max(sigma2, 1e-12)) * mult[state], 8.0 * sigma0)
        shock = float(np.clip(s * float(z[t]) + float(jump[t]), -0.7, 0.7))
        prev_shock = shock
        logret[t] = shock
        sigma[t] = s
        activity[t] = s / max(sigma0, 1e-12)
    return logret, sigma, activity


def pool_path(spec: PoolSpec, market_ret, market_sigma, market_activity, rng):
    n = len(market_ret)
    beta_m = float(rng.uniform(0.15, 0.70))
    idio_sd = spec.vol_daily / math.sqrt(n) * float(rng.uniform(0.35, 0.95))
    alpha = float(rng.uniform(0.05, 0.08))
    beta = float(rng.uniform(0.90, 0.94))
    omega = idio_sd * idio_sd * (1 - alpha - beta)
    df = float(rng.uniform(6.0, 9.0))
    t_scale = math.sqrt(df / (df - 2.0))
    z = rng.standard_t(df, size=n) / t_scale
    life = 1.0 + spec.lifecycle_amp * np.exp(-np.arange(n) / max(spec.lifecycle_tau, 1))
    idio = np.zeros(n); idio_sigma = np.zeros(n)
    sigma2 = idio_sd * idio_sd
    prev = 0.0
    x = 0.0
    pool_jump = rng.normal(0.0, spec.jump_scale * idio_sd, n) * (rng.random(n) < spec.jump_rate)
    for t in range(n):
        lev = 1.0 + 0.30 * (1.0 if prev < 0 else 0.0)
        sigma2 = omega + alpha * prev * prev * lev + beta * sigma2
        sigma2 = min(sigma2, (5.0 * idio_sd) ** 2)
        s = min(math.sqrt(max(sigma2, 1e-12)), 8.0 * idio_sd) * life[t]
        shock = float(np.clip(s * float(z[t]) + float(pool_jump[t]), -0.7, 0.7))
        drift = spec.trend / n
        if spec.mean_revert > 0:
            drift += -spec.mean_revert * x
        x += drift + shock
        prev = shock
        idio[t] = shock
        idio_sigma[t] = s
    ret = beta_m * market_ret + idio
    log_price = np.clip(np.cumsum(ret), -4.0, 4.0)
    price = np.exp(log_price)
    return price, ret, idio_sigma, life, market_activity


def generate_bars(spec: PoolSpec, rng, start_ts: int, epoch: int, market=None):
    if market is None:
        market = market_factor(rng)
    mret, msig, mact = market
    price, ret, isig, life, mact = pool_path(spec, mret, msig, mact, rng)
    n = len(price)
    open_ = np.empty(n); close = np.empty(n); high = np.empty(n); low = np.empty(n)
    prev = 1.0
    sigma_bar = spec.vol_daily / math.sqrt(n)
    for t in range(n):
        o = prev; c = price[t]
        u = abs(rng.normal(0, max(sigma_bar * 0.55, 1e-4)))
        open_[t] = o; close[t] = c
        high[t] = max(o, c) * math.exp(u)
        low[t] = min(o, c) * math.exp(-u)
        prev = c
    rug_at = None
    if rng.random() < spec.rug_prob and not spec.dead:
        rug_at = int(rng.integers(36, n - 12))
        drop = float(rng.uniform(0.45, 0.9))
        close[rug_at:] *= (1 - drop)
        open_[rug_at:] = np.concatenate(([close[rug_at - 1]], close[rug_at:-1]))
        high[rug_at:] = np.maximum(open_[rug_at:], close[rug_at:]) * (1 + 0.02)
        low[rug_at:] = np.minimum(open_[rug_at:], close[rug_at:]) * (1 - 0.02)
    # Volume : AR(1) + activite marche + vol + spikes
    base_vol = spec.tvl_usd / SOL_PRICE * spec.turnover / n
    av = np.zeros(n); h = 0.0
    for t in range(n):
        h = 0.92 * h + rng.normal(0, 0.25)
        av[t] = math.exp(h)
    av = np.clip(av, 0.15, 6.0)
    vol_noise = rng.lognormal(0, 0.32, n)
    act = av * vol_noise * (0.7 + 1.5 * np.abs(ret) / max(sigma_bar, 1e-9)) * life
    act *= (0.55 + 0.65 * np.clip(mact, 0.2, 3.0)) * VOL_CAL
    if spec.dead:
        act *= 0.04
    if rug_at is not None:
        act[rug_at] *= 7.0
        act[rug_at + 1:] *= 0.12
    spike = rng.random(n) < (spec.fee_spike_prob * 2.0)
    act[spike] *= rng.uniform(2.0, 9.0, spike.sum())
    volume = np.maximum(0.0, base_vol * act)
    zero_p = 0.85 if spec.dead else 0.20
    zero_mask = rng.random(n) < zero_p
    volume[zero_mask] = 0.0
    # Swaps : intensite autocorrelee
    avg_trade = max(spec.avg_trade_sol, 0.5)
    swap_noise = np.zeros(n); sh = 0.0
    for t in range(n):
        sh = 0.85 * sh + rng.normal(0, 0.25)
        swap_noise[t] = math.exp(sh)
    swaps = np.maximum(0, rng.poisson(np.maximum(volume / avg_trade * swap_noise, 0.0))).astype(int)
    # Fees : base + vol + etat AR(1) + spikes persistants
    fee_rate = spec.base_fee_bps / 10_000.0 + 0.0020 * (sigma_bar / 0.01)
    fee_state = np.zeros(n); fh = 0.0
    for t in range(n):
        fh = spec.fee_ar * fh + rng.normal(0, 0.22)
        fee_state[t] = fh
    spike_state = np.zeros(n); ss = 0.0
    for t in range(n):
        ss = 0.65 * ss
        if rng.random() < spec.fee_spike_prob:
            ss += spec.fee_spike_mult * rng.uniform(0.5, 1.5)
        spike_state[t] = ss
    fee_rate = fee_rate * np.exp(0.25 * fee_state) * (1.0 + spike_state)
    fee_rate = np.clip(fee_rate, 0.0001, 0.20)
    fees = volume * fee_rate * rng.lognormal(0, 0.18, n) * FEE_CAL
    fees[zero_mask] = 0.0
    if spec.dead:
        fees *= 0.3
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
        "trend": spec.trend, "generator": "synthetic_v3",
    }
    return bars, meta


def generate_dataset(out_dir, n_groups=500, k=5, seed=0, start_ts=1767225600, shard=0):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bars_path = out / "bars.jsonl"; panels_path = out / "panels.jsonl"
    episodes = []; pool_meta = {}; offset = 0; idx = 0
    with bars_path.open("w") as fb, panels_path.open("w") as fp:
        for g in range(n_groups):
            start = int(start_ts + g * 86400)
            market = market_factor(rng)
            group_pools = []
            for j in range(k):
                spec = sample_pool_spec(rng, idx); idx += 1
                spec.pool = f"SYN{shard:03d}{idx:08d}" + spec.pool[-32:]
                spec.name = f"SYN{shard:03d}{idx}-SOL"
                bars, meta = generate_bars(spec, rng, start, g, market=market)
                first = offset
                for b in bars:
                    line = json.dumps(b, separators=(",", ":")) + "\n"
                    fb.write(line); offset += len(line)
                last = offset
                ep = {"pool": spec.pool, "epoch": g, "half": 0, "start": first, "end": last,
                      "bars": len(bars), "name": spec.name, "bin_step": spec.bin_step,
                      "decimals": spec.decimals}
                episodes.append(ep)
                group_pools.append({"episode": len(episodes) - 1, "pool": spec.pool,
                                    "name": spec.name, "meta": meta})
                pool_meta[spec.pool] = meta
            fp.write(json.dumps({"group": g, "start_ts": start, "pools": group_pools},
                                separators=(",", ":")) + "\n")
    index = {"bars_file": str(bars_path), "episodes": episodes,
             "meta": {"generator": "synthetic_v3", "n_groups": n_groups, "k": k, "shard": shard}}
    (out / "index.pkl").write_bytes(pickle.dumps(index))
    (out / "meta.json").write_text(json.dumps({"pools": pool_meta}, separators=(",", ":")))
    return out, len(episodes)
