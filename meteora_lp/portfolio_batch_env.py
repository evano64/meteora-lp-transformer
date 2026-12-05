"""Env portefeuille vectorise (NumPy) sur un batch de panels.

Reproduit la semantique de `PortfolioEnv` (keep / open / reposition / switch /
withdraw, frais in-range, reward hedged ou capital) mais step B panels d'un
coup. Destine aux workers CPU/PPO pour eviter la boucle Python par env.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import defaultdict

import numpy as np

from meteora_lp.portfolio_env import (
    BARS, SIDES, TVL_FLOOR_SOL, WARMUP, WIDTHS,
    ROBUST_REWARD_CLIP, ROBUST_REWARD_SCALE, _robust_step_reward,
)


def _xy_vec(pa, pb, p):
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


def stack_panels(panels: list[dict]):
    B = len(panels)
    if B == 0:
        raise ValueError("batch vide")
    K = len(panels[0]["pools"]) if "pools" in panels[0] else len(panels[0]["meta"])
    T = BARS
    keys = ("open", "high", "low", "close", "volume", "fees")
    arrays = {k: np.zeros((B, K, T), np.float64) for k in keys}
    tvl = np.full((B, K), TVL_FLOOR_SOL, np.float64)
    tax = np.zeros((B, K), np.float64)
    launch = np.zeros((B, K), np.float64)
    dead = np.zeros((B, K), np.float64)
    bin_step = np.full((B, K), 20.0, np.float64)
    for b, panel in enumerate(panels):
        k = len(panel["meta"])
        for key in keys:
            arrays[key][b, :k] = np.asarray(panel[key], np.float64)
        fs = float(panel.get("fee_scale", 1.0))
        arrays["fees"][b] *= fs
        for j, m in enumerate(panel["meta"]):
            t = float(m.get("tvl") or 0.0)
            tvl[b, j] = max(t / 70.0, TVL_FLOOR_SOL) if t > 0 else TVL_FLOOR_SOL
            tax[b, j] = float(m.get("tax_bps", 0.0)) / 10_000.0
            launch[b, j] = 1.0 if m.get("launchpad") else 0.0
            dead[b, j] = 1.0 if m.get("dead") else 0.0
            bin_step[b, j] = float(m.get("bin_step", 20.0))
    return arrays, tvl, tax, launch, dead, bin_step


class BatchedPortfolioEnv:
    def __init__(self, panels: list[dict], reward_mode: str = "capital",
                 fee_lag: int = 0):
        self.reward_mode = reward_mode
        # Voir PortfolioEnv : 0 = fees de la barre suivante, 1 = ancien lookahead.
        self.fee_lag = int(fee_lag)
        self.panels = panels
        self._load(panels)

    def _load(self, panels):
        self.panels = panels
        self.B = len(panels)
        (self.arrays, self.tvl, self.tax, self.launch, self.dead, self.bin_step) = stack_panels(panels)
        self.open = self.arrays["open"]; self.high = self.arrays["high"]
        self.low = self.arrays["low"]; self.close = self.arrays["close"]
        self.volume = self.arrays["volume"]; self.fees = self.arrays["fees"]
        self.K = self.close.shape[1]; self.T = BARS
        self.rows = np.arange(self.B)
        self.reset()

    def reset(self, panels: list[dict] | None = None):
        if panels is not None:
            self._load(panels)
        B = self.B
        self.t = WARMUP
        self.cash = np.ones(B, np.float64)
        self.equity = np.ones(B, np.float64)
        self.prev_equity = np.ones(B, np.float64)
        self.prev_price = self.close[:, 0, WARMUP].copy()
        self.prev_tokens = np.zeros(B, np.float64)
        self.pending_action_cost = np.zeros(B, np.float64)
        self.peak = np.ones(B, np.float64)
        self.max_dd = np.zeros(B, np.float64)
        self.turnover = np.zeros(B, np.float64)
        self.fees_earned = np.zeros(B, np.float64)
        self.hedged_total = np.zeros(B, np.float64)
        self.has = np.zeros(B, bool)
        self.pool = np.full(B, -1, np.int64)
        self.pa = np.ones(B, np.float64)
        self.pb = np.ones(B, np.float64)
        self.L = np.zeros(B, np.float64)
        self.width = np.zeros(B, np.float64)
        self.side = np.full(B, 0.5, np.float64)
        self.open_t = np.zeros(B, np.int64)
        self.reps = np.zeros(B, np.int64)
        self.switches = np.zeros(B, np.int64)
        self.out_steps = np.zeros(B, np.int64)
        return self.observe()

    def _pos_value(self, price):
        safe_pa = np.where(self.has, self.pa, 1.0)
        safe_pb = np.where(self.has, self.pb, 1.0)
        p = np.where(self.has, price, 1.0)
        x, y = _xy_vec(safe_pa, safe_pb, p)
        val = np.where(self.has, self.L * (x * price + y), 0.0)
        return val, x

    def _pool_safe(self):
        return np.maximum(self.pool, 0)

    def observe(self):
        B, K, T = self.B, self.K, self.T
        t = min(self.t, T - 1)
        close = self.close
        p = close[:, :, t]
        ret5 = p / np.maximum(close[:, :, max(0, t - 1)], 1e-12) - 1.0
        ret1 = p / np.maximum(close[:, :, max(0, t - 12)], 1e-12) - 1.0
        ret4 = p / np.maximum(close[:, :, max(0, t - 48)], 1e-12) - 1.0
        lr = np.diff(np.log(np.maximum(close[:, :, max(0, t - 12):t + 1], 1e-12)), axis=2)
        vol1 = lr.std(axis=2) if lr.shape[2] >= 2 else np.zeros((B, K))
        lr4 = np.diff(np.log(np.maximum(close[:, :, max(0, t - 48):t + 1], 1e-12)), axis=2)
        vol4 = lr4.std(axis=2) if lr4.shape[2] >= 2 else np.zeros((B, K))
        v = np.maximum(self.volume[:, :, max(0, t - 12):t + 1].mean(axis=2), 1e-9)
        logv = np.log1p(v)
        fee_rate = self.fees[:, :, max(0, t - 1)] / np.maximum(self.volume[:, :, max(0, t - 1)], 1e-9)
        fee_tvl = self.fees[:, :, max(0, t - 12):t + 1].sum(axis=2) / np.maximum(self.tvl, 1e-9)
        hi = close[:, :, :t + 1].max(axis=2)
        lo = close[:, :, :t + 1].min(axis=2)
        dd = p / np.maximum(hi, 1e-12) - 1.0
        ru = p / np.maximum(lo, 1e-12) - 1.0
        expected = fee_rate * v / np.maximum(self.tvl, 1e-9)

        is_cur = (np.arange(K)[None, :] == self.pool[:, None]) & self.has[:, None]
        dist = np.zeros((B, K), np.float64)
        rows = np.where(self.has)[0]
        if rows.size:
            price = close[rows, self.pool[rows], t]
            mid = 0.5 * (self.pa[rows] + self.pb[rows])
            dist[rows, self.pool[rows]] = (price - mid) / np.maximum(mid, 1e-12)
        cand = np.stack([
            np.clip(ret5, -0.5, 0.5), np.clip(ret1, -1, 1), np.clip(ret4, -2, 2),
            np.clip(vol1, 0, 0.2), np.clip(vol4, 0, 0.3),
            np.clip(logv / 10.0, 0, 2), np.clip(fee_rate, 0, 0.1),
            np.clip(fee_tvl, 0, 0.2), np.clip(np.log1p(self.tvl) / 10.0, 0, 2),
            np.clip(self.bin_step / 100.0, 0, 4), np.clip(self.tax * 100, 0, 1),
            self.launch,
            self.dead,
            np.clip(dd, -1, 0), np.clip(ru, 0, 5), np.clip(expected, 0, 0.1),
            is_cur.astype(np.float64), np.clip(dist, -1, 1),
        ], axis=2).astype(np.float32)

        price = np.zeros(B, np.float64)
        if rows.size:
            price[rows] = close[rows, self.pool[rows], t]
        val, x = self._pos_value(price)
        x_val = np.where(self.has, self.L * x * price, 0.0)
        x_frac = np.where(self.has & (val > 1e-12), x_val / np.maximum(val, 1e-12), 0.0)
        inr = self.has & (price >= self.pa) & (price <= self.pb)
        dist_low = np.where(self.has, price / np.maximum(self.pa, 1e-12) - 1.0, 0.0)
        dist_hi = np.where(self.has, price / np.maximum(self.pb, 1e-12) - 1.0, 0.0)
        pnl = np.where(self.has, self.equity - 1.0, self.cash - 1.0)
        age = np.where(self.has, t / BARS, 0.0)
        width = np.where(self.has, self.width, 0.0)
        side = np.where(self.has, self.side, 0.5)
        pos_frac = np.where(self.has, val / np.maximum(self.equity, 1e-12), 0.0)
        glob = np.stack([
            self.has.astype(np.float64), inr.astype(np.float64),
            np.clip(dist_low, -1, 1), np.clip(dist_hi, -1, 1), x_frac,
            np.clip(pnl, -1, 2), np.clip(self.fees_earned, 0, 2), age, width, side,
            np.clip(self.cash, 0, 2), np.clip(self.equity, 0, 3),
            np.clip(self.max_dd, 0, 1), np.full(B, t / BARS),
            np.clip(self.turnover / 20.0, 0, 2), pos_frac,
            np.clip(0.05 - self.max_dd, -1, 1), (~self.has).astype(np.float64),
        ], axis=1).astype(np.float32)
        return cand, glob

    def _close_mask(self, mask, t):
        if not mask.any():
            return
        price = np.zeros(self.B, np.float64)
        # renseigner tous les has, pas seulement ceux qui closent : _pos_value
        # utilise self.has pour savoir quelles positions valoriser.
        price[self.has] = self.close[self.has, self.pool[self.has], t]
        val, x = self._pos_value(price)
        tax = np.where(mask, self.L * x * price * self.tax[self.rows, self._pool_safe()], 0.0)
        cost = np.where(mask, val * 0.002, 0.0)
        self.cash += np.where(mask, np.maximum(0.0, val - tax - cost), 0.0)
        self.has[mask] = False
        self.pool[mask] = -1
        self.pa[mask] = 1.0; self.pb[mask] = 1.0; self.L[mask] = 0.0

    def _open_mask(self, mask, t, target, width_idx, side_idx):
        if not mask.any():
            return
        tgt = np.clip(target, 0, self.K - 1)
        price = np.zeros(self.B, np.float64)
        price[mask] = self.close[mask, tgt[mask], t]
        w = WIDTHS[np.clip(width_idx, 0, len(WIDTHS) - 1)]
        s = SIDES[np.clip(side_idx, 0, len(SIDES) - 1)]
        pa = np.maximum(price * (1.0 - s * w), 1e-12)
        pb = np.maximum(price * (1.0 + (1.0 - s) * w), pa * 1.0001)
        x0, y0 = _xy_vec(np.where(mask, pa, 1.0), np.where(mask, pb, 1.0),
                         np.where(mask, price, 1.0))
        unit = np.where(mask, x0 * price + y0, 1.0)
        capital = self.cash * 0.98
        L = np.where(mask, capital / np.maximum(unit, 1e-12), 0.0)
        tax = np.where(mask, L * x0 * price * self.tax[self.rows, tgt], 0.0)
        cost = np.where(mask, capital * 0.002, 0.0)
        self.cash -= np.where(mask, capital + tax + cost, 0.0)
        self.has[mask] = True
        self.pool[mask] = tgt[mask]
        self.pa[mask] = pa[mask]; self.pb[mask] = pb[mask]; self.L[mask] = L[mask]
        self.width[mask] = w[mask]; self.side[mask] = s[mask]; self.open_t[mask] = t
        self.turnover[mask] += 1.0

    def _update(self):
        B = self.B
        t = self.t
        price = np.zeros(B, np.float64)
        m = self.has
        if m.any():
            price[m] = self.close[m, self.pool[m], t]
        inr = m & (price >= self.pa) & (price <= self.pb)
        val, x = self._pos_value(price)
        pool_safe = self._pool_safe()
        fee_rate = np.minimum(0.2, val / np.maximum(self.tvl[self.rows, pool_safe] + val, 1e-12))
        fee_idx = np.clip(t - self.fee_lag, 0, self.T - 1)
        fees = np.where(m & inr, fee_rate * self.fees[self.rows, pool_safe, fee_idx], 0.0)
        self.cash += fees
        self.fees_earned += fees
        self.equity = self.cash + np.where(m, val, 0.0)
        self.peak = np.maximum(self.peak, self.equity)
        self.max_dd = np.maximum(self.max_dd, 1.0 - self.equity / np.maximum(self.peak, 1e-9))
        if self.reward_mode == "hedged":
            hedged = self.equity - self.prev_equity
            hedged -= np.where(self.prev_tokens > 0, self.prev_tokens * (price - self.prev_price), 0.0)
            reward = 100.0 * hedged + 100.0 * self.pending_action_cost
            self.hedged_total += reward
        elif self.reward_mode == "hedged_robust":
            hedged = self.equity - self.prev_equity
            hedged -= np.where(self.prev_tokens > 0, self.prev_tokens * (price - self.prev_price), 0.0)
            base = np.maximum(self.prev_equity, 1e-6)
            r = ROBUST_REWARD_SCALE * np.log1p(np.maximum(hedged, -0.999 * base) / base)
            c = ROBUST_REWARD_SCALE * np.log1p(np.maximum(self.pending_action_cost, -0.999 * base) / base)
            reward = np.clip(r + c, -ROBUST_REWARD_CLIP, ROBUST_REWARD_CLIP)
            self.hedged_total += reward
        else:
            reward = 100.0 * (self.equity / np.maximum(self.prev_equity, 1e-9) - 1.0)
            reward += np.where(m, np.where(inr, 0.002, -0.004), 0.0)
        self.pending_action_cost[:] = 0.0
        self.prev_equity = self.equity
        self.prev_price = price
        self.prev_tokens = np.where(m, self.L * x, 0.0)
        self.out_steps += (m & ~inr).astype(np.int64)
        return reward

    def info(self):
        return {"equity": self.equity.copy(), "max_dd": self.max_dd.copy(),
                "reps": self.reps.copy(), "switches": self.switches.copy(),
                "out_steps": self.out_steps.copy(), "fees": self.fees_earned.copy(),
                "hedged": self.hedged_total.copy()}

    def step(self, a_type, cand, width, side):
        a_type = np.asarray(a_type, np.int64)
        cand = np.asarray(cand, np.int64)
        width = np.asarray(width, np.int64)
        side = np.asarray(side, np.int64)
        B = self.B
        t = self.t
        rows = self.rows
        price_cur = np.zeros(B, np.float64)
        m = self.has
        if m.any():
            price_cur[m] = self.close[m, self.pool[m], t]
        pre_val, _ = self._pos_value(price_cur)
        pre_eq = self.cash + np.where(m, pre_val, 0.0)
        current_pool = self.pool.copy()
        was_has = self.has.copy()

        close_mask = was_has & ((a_type == 3) | (a_type == 1) | (a_type == 2))
        self._close_mask(close_mask, t)
        open_mask = (a_type == 1) | (a_type == 2)
        target = np.where(a_type == 2, cand, np.where(was_has, current_pool, cand))
        self._open_mask(open_mask, t, target, width, side)
        self.switches += (a_type == 2).astype(np.int64)

        price_post = np.zeros(B, np.float64)
        if self.has.any():
            price_post[self.has] = self.close[self.has, self.pool[self.has], t]
        post_val, post_x = self._pos_value(price_post)
        post_eq = self.cash + np.where(self.has, post_val, 0.0)
        self.pending_action_cost += post_eq - pre_eq
        self.prev_equity = post_eq
        self.prev_price = price_post
        self.prev_tokens = np.where(self.has, self.L * post_x, 0.0)
        self.t += 1

        if self.t >= self.T:
            if self.has.any():
                final_price = self.close[self.rows, self._pool_safe(), self.T - 1]
                final_val, _ = self._pos_value(final_price)
                self.equity = self.cash + np.where(self.has, final_val, 0.0)
            else:
                self.equity = self.cash.copy()
            price_now = np.zeros(B, np.float64)
            if self.has.any():
                price_now[self.has] = self.close[self.has, self.pool[self.has], self.T - 1]
            if self.reward_mode == "hedged":
                hedged = self.equity - self.prev_equity
                hedged -= np.where(self.prev_tokens > 0, self.prev_tokens * (price_now - self.prev_price), 0.0)
                reward = 100.0 * hedged + 100.0 * self.pending_action_cost
                self.hedged_total += reward
            elif self.reward_mode == "hedged_robust":
                hedged = self.equity - self.prev_equity
                hedged -= np.where(self.prev_tokens > 0, self.prev_tokens * (price_now - self.prev_price), 0.0)
                base = np.maximum(self.prev_equity, 1e-6)
                r = 100.0 * np.log1p(np.maximum(hedged, -0.999 * base) / base)
                c = 100.0 * np.log1p(np.maximum(self.pending_action_cost, -0.999 * base) / base)
                reward = np.clip(r + c, -ROBUST_REWARD_CLIP, ROBUST_REWARD_CLIP)
                self.hedged_total += reward
            else:
                reward = 100.0 * (self.equity / np.maximum(self.prev_equity, 1e-9) - 1.0)
            self.pending_action_cost[:] = 0.0
            return self.observe()[0], self.observe()[1], reward.astype(np.float32), np.ones(B, bool), self.info()

        reward = self._update()
        if self.reward_mode == "capital":
            reward = reward - np.where(a_type != 0, 0.01, 0.0)
        self.reps += (((a_type == 1) | (a_type == 2)) & self.has).astype(np.int64)
        cand_obs, glob_obs = self.observe()
        return cand_obs, glob_obs, reward.astype(np.float32), np.zeros(B, bool), self.info()


class SubprocBatchedPortfolioEnv:
    def __init__(self, panels: list[dict], reward_mode: str = "capital", n_workers: int = 8):
        self.reward_mode = reward_mode
        self.n_workers = max(1, int(n_workers))
        self.ctx = mp.get_context("spawn")
        self.pipes = []; self.procs = []; self.chunks = []
        self._start(panels)

    def _start(self, panels):
        self.panels = panels
        self.n = len(panels)
        chunks = np.array_split(np.arange(self.n), self.n_workers)
        self.chunks = [c for c in chunks if len(c)]
        obs = []
        for chunk in self.chunks:
            parent, child = self.ctx.Pipe()
            sub = [panels[int(i)] for i in chunk]
            proc = self.ctx.Process(target=_batch_worker, args=(child, sub, self.reward_mode), daemon=True)
            proc.start(); child.close()
            self.pipes.append(parent); self.procs.append(proc)
            msg = parent.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"batch worker init failed: {msg[0]}")
            obs.append(msg[1])
        self._cand = np.concatenate([o[0] for o in obs], axis=0)
        self._glob = np.concatenate([o[1] for o in obs], axis=0)

    def reset(self, panels=None):
        if panels is not None:
            if len(panels) != self.n:
                self.close(); self._start(panels); return self._cand, self._glob
            self.panels = panels
        obs = []
        for pipe, chunk in zip(self.pipes, self.chunks):
            sub = None if panels is None else [panels[int(i)] for i in chunk]
            pipe.send(("reset", sub))
            msg = pipe.recv()
            if msg[0] != "ok":
                raise RuntimeError(f"batch worker reset failed: {msg[0]}")
            obs.append(msg[1])
        self._cand = np.concatenate([o[0] for o in obs], axis=0)
        self._glob = np.concatenate([o[1] for o in obs], axis=0)
        return self._cand, self._glob

    def observe(self):
        return self._cand, self._glob

    def step(self, a_type, cand, width, side):
        rewards = []; dones = []; infos = defaultdict(list); obs = []
        start = 0
        for pipe, chunk in zip(self.pipes, self.chunks):
            n = len(chunk); sl = slice(start, start + n)
            pipe.send(("step", (np.asarray(a_type[sl]), np.asarray(cand[sl]),
                                np.asarray(width[sl]), np.asarray(side[sl]))))
            msg = pipe.recv()
            if msg[0] != "ok":
                raise RuntimeError(f"batch worker step failed: {msg[0]}")
            c, g, r, d, info = msg[1]
            obs.append((c, g)); rewards.append(r); dones.append(d)
            for k, v in info.items():
                infos[k].append(v)
            start += n
        self._cand = np.concatenate([o[0] for o in obs], axis=0)
        self._glob = np.concatenate([o[1] for o in obs], axis=0)
        out_info = {k: np.concatenate(v, axis=0) for k, v in infos.items()}
        return (self._cand, self._glob, np.concatenate(rewards, axis=0),
                np.concatenate(dones, axis=0), out_info)

    def close(self):
        for p in self.pipes:
            try: p.send(("close",))
            except Exception: pass
        for proc in self.procs:
            proc.join(timeout=2)
            if proc.is_alive(): proc.terminate()
        self.pipes.clear(); self.procs.clear(); self.chunks.clear()

    def __del__(self):
        try: self.close()
        except Exception: pass


def _batch_worker(conn, panels, reward_mode):
    env = BatchedPortfolioEnv(panels, reward_mode=reward_mode)
    conn.send(("ready", env.observe()))
    while True:
        try:
            cmd = conn.recv()
        except EOFError:
            break
        if cmd[0] == "close":
            break
        if cmd[0] == "reset":
            conn.send(("ok", env.reset(cmd[1])))
        elif cmd[0] == "step":
            conn.send(("ok", env.step(*cmd[1])))
        else:
            conn.send(("error", f"unknown {cmd[0]}"))
