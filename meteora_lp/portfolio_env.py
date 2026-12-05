"""Environnement de portefeuille multi-pool 5 min (version simplifiee mais coherente).

Un seul slot de capital, une position active a la fois. Le modele peut :
- garder ;
- repositionner le range dans le pool courant ;
- switcher vers un autre pool candidat ;
- retirer.

Le simulateur utilise les barres 5 min (OHLC, volume, fees) et une approximation
CL standard pour la valeur de la position. Les couts (pool fee, taxe token,
slippage) sont deduits. Pas de TP/SL dans l'environnement d'entrainement.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import pathlib
from collections import defaultdict

import numpy as np

from meteora_lp.real_bars import RealBarsDataset

WIDTHS = np.asarray([0.02, 0.05, 0.10, 0.20, 0.35], dtype=np.float32)
SIDES = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
F = 18
P = 18
BARS = 288
WARMUP = 48  # barres d'historique avant la premiere decision
TVL_FLOOR_SOL = 50.0
# Calibration fees synthetiques : le generateur v3 est calibre sur le reel
# (rendement fees/TVL actif median ~14%/jour vs ~16%/jour reel), donc pas de
# multiplicateur. Le ancien v2 utilisait 10x car sa TVL etait trop haute.
SYNTH_FEE_SCALE = 1.0
TRADE_COST_BPS = 20.0
TURNOVER_PENALTY = 0.01
# Mode "hedged_robust" : reward hedgé relative (en fraction de l'equite de
# depart du pas), compressee par log1p puis bornée. Voir `_robust_step_reward`.
# Sans compression, 100 x 0.05 = 5 : un pas de +5 % d'equite vaudrait deja plus
# que la borne. Le facteur 0.1 ramene ce pas a ~0.49, ce qui laisse de la marge
# sous la borne pour distinguer un petit gain d'un gain enorme.
ROBUST_REWARD_SCALE = 3.0
ROBUST_REWARD_CLIP = 3.0


def _safe(x, eps=1e-12):
    return max(float(x), eps)


def _unit_xy(pa, pb, p):
    """Montants X/Y pour L=1, range [pa,pb], prix p."""
    if p <= pa:
        return 1.0 / math.sqrt(pa) - 1.0 / math.sqrt(pb), 0.0
    if p >= pb:
        return 0.0, math.sqrt(pb) - math.sqrt(pa)
    return 1.0 / math.sqrt(p) - 1.0 / math.sqrt(pb), math.sqrt(p) - math.sqrt(pa)


def _robust_step_reward(hedged: float, prev_equity: float, cost: float) -> float:
    """Reward de pas du mode `hedged_robust`.

    Le mode `hedged` renvoie 100 x delta_equite. Quand l'equite passe de 1 a 50
    (pool a tres haut fee/TVL), un seul pas vaut plusieurs centaines et domine
    l'avantage de tout le batch. Ici :
    - le delta est exprime en fraction de l'equite de depart du pas ;
    - il est compresse par log1p, puis borne a +/- ROBUST_REWARD_CLIP ;
    - le cout immediat de l'action (frais, taxe, slippage) est ajoute de la
      meme facon, pour garder la coherence "action payee tout de suite".
    """
    base = max(float(prev_equity), 1e-6)
    r = ROBUST_REWARD_SCALE * math.log1p(max(float(hedged), -0.999 * base) / base)
    c = ROBUST_REWARD_SCALE * math.log1p(max(float(cost), -0.999 * base) / base)
    return float(np.clip(r + c, -ROBUST_REWARD_CLIP, ROBUST_REWARD_CLIP))


class PanelDataset:
    """Lit les panels synthetiques shardes et retourne K episodes alignes."""

    def __init__(self, root: str | pathlib.Path, max_panels: int | None = None,
                 fee_scale: float = SYNTH_FEE_SCALE):
        self.root = pathlib.Path(root)
        self.fee_scale = float(fee_scale)
        self.shards = sorted([s for s in self.root.glob("shard_*") if s.is_dir()])
        self.datasets = [RealBarsDataset(s / "bars.jsonl", s / "index.pkl") for s in self.shards]
        self.items: list[tuple[int, dict]] = []
        for si, s in enumerate(self.shards):
            p = s / "panels.jsonl"
            if not p.exists():
                continue
            for line in p.open():
                if not line.strip():
                    continue
                try:
                    panel = json.loads(line)
                except ValueError:
                    continue
                self.items.append((si, panel))
                if max_panels is not None and len(self.items) >= max_panels:
                    break
            if max_panels is not None and len(self.items) >= max_panels:
                break
        if not self.items:
            raise RuntimeError(f"aucun panel dans {root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        si, panel = self.items[int(idx) % len(self.items)]
        ds = self.datasets[si]
        opens, highs, lows, closes, vols, fees, metas = [], [], [], [], [], [], []
        for item in panel["pools"]:
            bars, meta = ds.read_episode(int(item["episode"]))
            opens.append([float(b["open"]) for b in bars])
            highs.append([float(b["high"]) for b in bars])
            lows.append([float(b["low"]) for b in bars])
            closes.append([float(b["close"]) for b in bars])
            vols.append([float(b["volume_sol"]) for b in bars])
            fees.append([float(b["fees_sol"]) for b in bars])
            m = dict(item.get("meta") or {})
            m.update({k: meta.get(k) for k in ("bin_step", "decimals") if k in meta})
            metas.append(m)
        return {
            "open": np.asarray(opens, np.float32), "high": np.asarray(highs, np.float32),
            "low": np.asarray(lows, np.float32), "close": np.asarray(closes, np.float32),
            "volume": np.asarray(vols, np.float32), "fees": np.asarray(fees, np.float32),
            "meta": metas, "start_ts": panel.get("start_ts"),
            "fee_scale": self.fee_scale,
        }


class PortfolioEnv:
    def __init__(self, panel: dict, seed: int = 0, reward_mode: str = "capital",
                 fee_lag: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reward_mode = reward_mode
        # fee_lag=0 : on encaisse les fees de la barre SUIVANTE (pas de
        # lookahead). fee_lag=1 reproduit l'ancien comportement (barre courante
        # deja observee), qui gonflait les rendements.
        self.fee_lag = int(fee_lag)
        self.open = np.asarray(panel["open"], np.float32)
        self.high = np.asarray(panel["high"], np.float32)
        self.low = np.asarray(panel["low"], np.float32)
        self.close = np.asarray(panel["close"], np.float32)
        self.volume = np.asarray(panel["volume"], np.float32)
        self.fee_scale = float(panel.get("fee_scale", 1.0))
        self.fees = np.asarray(panel["fees"], np.float32) * self.fee_scale
        self.meta = panel["meta"]
        self.k = self.close.shape[0]
        self.tvl_sol = np.asarray([_safe(float(m.get("tvl", 0)) / 70.0, TVL_FLOOR_SOL) if float(m.get("tvl", 0)) > 0 else TVL_FLOOR_SOL for m in self.meta], np.float32)
        self.tax = np.asarray([float(m.get("tax_bps", 0)) / 10_000.0 for m in self.meta], np.float32)
        self.bin_step = np.asarray([float(m.get("bin_step", 20)) for m in self.meta], np.float32)
        self.launchpad = np.asarray([1.0 if m.get("launchpad") else 0.0 for m in self.meta], np.float32)
        self.dead = np.asarray([1.0 if m.get("dead") else 0.0 for m in self.meta], np.float32)
        self.reset()

    def reset(self):
        # On demarre apres WARMUP barres pour donner un historique de vol/ret.
        self.t = WARMUP
        self.cash = 1.0
        self.equity = 1.0
        self.prev_equity = 1.0
        self.peak = 1.0
        self.max_dd = 0.0
        self.turnover = 0.0
        self.pool = -1
        self.pos = None
        self.reps = 0
        self.switches = 0
        self.out_steps = 0
        self.fees_earned = 0.0
        self.prev_price = float(self.close[0, min(WARMUP, BARS - 1)])
        self.prev_tokens = 0.0
        self.pending_action_cost = 0.0
        self.hedged_total = 0.0
        return self.observe()

    def _pos_value(self, price):
        if self.pos is None:
            return 0.0
        L = self.pos["L"]
        x, y = _unit_xy(self.pos["pa"], self.pos["pb"], price)
        return L * (x * price + y)

    def _close(self, price):
        if self.pos is None:
            return
        L = self.pos["L"]
        x, y = _unit_xy(self.pos["pa"], self.pos["pb"], price)
        val = L * (x * price + y)
        tax = L * x * price * self.tax[self.pool]
        cost = val * TRADE_COST_BPS / 10_000.0
        self.cash += max(0.0, val - tax - cost)
        self.pos = None
        self.pool = -1

    def _open(self, pool, price, width_idx, side_idx):
        width = float(WIDTHS[int(np.clip(width_idx, 0, 4))])
        side = float(SIDES[int(np.clip(side_idx, 0, 4))])
        pa = price * (1.0 - side * width)
        pb = price * (1.0 + (1.0 - side) * width)
        pa = max(pa, 1e-12)
        pb = max(pb, pa * 1.0001)
        unit_x, unit_y = _unit_xy(pa, pb, price)
        unit_val = unit_x * price + unit_y
        if unit_val <= 0:
            return
        capital = self.cash * 0.98
        if capital <= 1e-6:
            return
        L = capital / unit_val
        tax = L * unit_x * price * self.tax[pool]
        cost = capital * TRADE_COST_BPS / 10_000.0
        self.cash -= capital + tax + cost
        self.pos = {"pool": pool, "pa": pa, "pb": pb, "L": L, "width": width,
                    "side": side, "open_t": self.t}
        self.pool = pool
        self.turnover += 1.0

    def _apply_action(self, a_type, cand, width, side):
        current_pool = self.pool
        price = float(self.close[current_pool, self.t]) if current_pool >= 0 else float(self.close[0, self.t])
        if a_type == 0:  # keep
            return
        if a_type == 3:  # withdraw
            if self.pos is not None:
                self._close(price)
            return
        if self.pos is not None:
            self._close(price)
        if a_type == 1:  # reposition dans le pool courant
            target = current_pool if current_pool >= 0 else int(cand)
        else:            # switch vers le candidat
            target = int(cand)
        target = int(np.clip(target, 0, self.k - 1))
        p = float(self.close[target, self.t])
        self._open(target, p, width, side)
        if a_type == 2:
            self.switches += 1

    def _update(self):
        if self.t >= BARS:
            return 0.0
        inr = False
        price = float(self.close[self.pool, self.t]) if self.pos is not None else 0.0
        if self.pos is not None:
            inr = self.pos["pa"] <= price <= self.pos["pb"]
            val = self._pos_value(price)
            # Une position hors range ne gagne plus de fees : elle est 100 %
            # dans un seul token. C'est le comportement CL standard.
            if inr:
                fee_rate = min(0.2, val / _safe(self.tvl_sol[self.pool] + val, 1.0))
                fee_idx = min(BARS - 1, max(0, self.t - self.fee_lag))
                fees = fee_rate * float(self.fees[self.pool, fee_idx])
                self.cash += fees
                self.fees_earned += fees
        self.equity = self.cash + (self._pos_value(price) if self.pos is not None else 0.0)
        self.peak = max(self.peak, self.equity)
        self.max_dd = max(self.max_dd, 1.0 - self.equity / max(self.peak, 1e-9))

        if self.reward_mode == "hedged":
            hedged = self.equity - self.prev_equity
            if self.prev_tokens:
                hedged -= self.prev_tokens * (price - self.prev_price)
            reward = 100.0 * hedged + 100.0 * self.pending_action_cost
            self.hedged_total += reward
        elif self.reward_mode == "hedged_robust":
            hedged = self.equity - self.prev_equity
            if self.prev_tokens:
                hedged -= self.prev_tokens * (price - self.prev_price)
            reward = _robust_step_reward(hedged, self.prev_equity, self.pending_action_cost)
            self.hedged_total += reward
        else:
            reward = 100.0 * (self.equity / max(self.prev_equity, 1e-9) - 1.0)
            if self.pos is not None:
                reward += 0.002 if inr else -0.004
        self.pending_action_cost = 0.0
        self.prev_equity = self.equity
        self.prev_price = price
        if self.pos is not None:
            x, _ = _unit_xy(self.pos["pa"], self.pos["pb"], price)
            self.prev_tokens = self.pos["L"] * x
        else:
            self.prev_tokens = 0.0
        if self.pos is not None and not inr:
            self.out_steps += 1
        return reward

    def step(self, a_type, cand, width, side):
        # action au temps t, puis on avance d'une barre
        pre_eq = self.cash + (self._pos_value(float(self.close[self.pool, self.t])) if self.pos is not None else 0.0)
        self._apply_action(int(a_type), int(cand), int(width), int(side))
        price = float(self.close[self.pool if self.pos is not None else 0, self.t])
        post_eq = self.cash + (self._pos_value(price) if self.pos is not None else 0.0)
        if self.pos is not None:
            x, _ = _unit_xy(self.pos["pa"], self.pos["pb"], price)
            post_tokens = self.pos["L"] * x
        else:
            post_tokens = 0.0
        self.pending_action_cost += post_eq - pre_eq
        self.prev_equity = post_eq
        self.prev_price = price
        self.prev_tokens = post_tokens
        self.t += 1
        if self.t >= BARS:
            done = True
            self.equity = self.cash + (self._pos_value(float(self.close[self.pool, self.t - 1])) if self.pos is not None else 0.0)
            price_now = float(self.close[self.pool, self.t - 1]) if self.pos is not None else 0.0
            if self.reward_mode == "hedged":
                hedged = self.equity - self.prev_equity
                if self.prev_tokens:
                    hedged -= self.prev_tokens * (price_now - self.prev_price)
                reward = 100.0 * hedged + 100.0 * self.pending_action_cost
                self.hedged_total += reward
            elif self.reward_mode == "hedged_robust":
                hedged = self.equity - self.prev_equity
                if self.prev_tokens:
                    hedged -= self.prev_tokens * (price_now - self.prev_price)
                reward = _robust_step_reward(hedged, self.prev_equity, self.pending_action_cost)
                self.hedged_total += reward
            else:
                reward = 100.0 * (self.equity / max(self.prev_equity, 1e-9) - 1.0)
            self.pending_action_cost = 0.0
            return self.observe(), float(reward), True, self.info()
        reward = self._update()
        if self.reward_mode == "capital" and int(a_type) != 0:
            reward -= TURNOVER_PENALTY
        if self.pos is not None:
            self.reps += 1 if int(a_type) in (1, 2) else 0
        return self.observe(), float(reward), False, self.info()

    def observe(self):
        t = min(self.t, BARS - 1)
        p = self.close[:, t]
        ret5 = np.zeros(self.k, np.float32)
        ret1 = np.zeros(self.k, np.float32)
        ret4 = np.zeros(self.k, np.float32)
        vol1 = np.zeros(self.k, np.float32)
        vol4 = np.zeros(self.k, np.float32)
        if t >= 1:
            ret5 = p / np.maximum(self.close[:, t - 1], 1e-12) - 1.0
        if t >= 12:
            ret1 = p / np.maximum(self.close[:, t - 12], 1e-12) - 1.0
        if t >= 48:
            ret4 = p / np.maximum(self.close[:, t - 48], 1e-12) - 1.0
        lr = np.diff(np.log(np.maximum(self.close[:, max(0, t - 12):t + 1], 1e-12)), axis=1)
        if lr.shape[1] >= 2:
            vol1 = lr.std(axis=1)
        lr4 = np.diff(np.log(np.maximum(self.close[:, max(0, t - 48):t + 1], 1e-12)), axis=1)
        if lr4.shape[1] >= 2:
            vol4 = lr4.std(axis=1)
        v = np.maximum(self.volume[:, max(0, t - 12):t + 1].mean(axis=1), 1e-9)
        logv = np.log1p(v)
        fee_rate = self.fees[:, max(0, t - 1)] / np.maximum(self.volume[:, max(0, t - 1)], 1e-9)
        fee_tvl = self.fees[:, max(0, t - 12):t + 1].sum(axis=1) / np.maximum(self.tvl_sol, 1.0)
        hi = self.close[:, :t + 1].max(axis=1)
        lo = self.close[:, :t + 1].min(axis=1)
        dd = p / np.maximum(hi, 1e-12) - 1.0
        ru = p / np.maximum(lo, 1e-12) - 1.0
        expected = fee_rate * v / np.maximum(self.tvl_sol, 1.0)
        in_range = np.zeros(self.k, np.float32)
        dist = np.zeros(self.k, np.float32)
        is_cur = np.zeros(self.k, np.float32)
        if self.pos is not None:
            is_cur[self.pool] = 1.0
            in_range[self.pool] = 1.0 if self.pos["pa"] <= p[self.pool] <= self.pos["pb"] else 0.0
            mid = 0.5 * (self.pos["pa"] + self.pos["pb"])
            dist[self.pool] = (p[self.pool] - mid) / max(mid, 1e-12)
        cand = np.stack([
            np.clip(ret5, -0.5, 0.5), np.clip(ret1, -1, 1), np.clip(ret4, -2, 2),
            np.clip(vol1, 0, 0.2), np.clip(vol4, 0, 0.3),
            np.clip(logv / 10.0, 0, 2), np.clip(fee_rate, 0, 0.1),
            np.clip(fee_tvl, 0, 0.2), np.clip(np.log1p(self.tvl_sol) / 10.0, 0, 2),
            np.clip(self.bin_step / 100.0, 0, 4), np.clip(self.tax * 100, 0, 1),
            self.launchpad, self.dead, np.clip(dd, -1, 0), np.clip(ru, 0, 5),
            np.clip(expected, 0, 0.1), is_cur, np.clip(dist, -1, 1),
        ], axis=1).astype(np.float32)
        if self.pos is not None:
            price = float(p[self.pool])
            val = self._pos_value(price)
            x, _ = _unit_xy(self.pos["pa"], self.pos["pb"], price)
            x_val = self.pos["L"] * x * price
            x_frac = x_val / max(val, 1e-9)
            pnl = self.equity - 1.0
            fees_pct = self.fees_earned
            age = self.t / BARS
            width = self.pos["width"]
            side = self.pos["side"]
            dist_low = price / max(self.pos["pa"], 1e-12) - 1.0
            dist_hi = price / max(self.pos["pb"], 1e-12) - 1.0
            inr = 1.0 if self.pos["pa"] <= price <= self.pos["pb"] else 0.0
            pos_frac = val / max(self.equity, 1e-9)
        else:
            x_frac = 0.0; pnl = self.cash - 1.0; fees_pct = self.fees_earned
            age = 0.0; width = 0.0; side = 0.5; dist_low = 0.0; dist_hi = 0.0
            inr = 0.0; pos_frac = 0.0
        glob = np.asarray([
            1.0 if self.pos is not None else 0.0, inr,
            np.clip(dist_low, -1, 1), np.clip(dist_hi, -1, 1), x_frac,
            np.clip(pnl, -1, 2), np.clip(fees_pct, 0, 2), age, width, side,
            np.clip(self.cash, 0, 2), np.clip(self.equity, 0, 3), np.clip(self.max_dd, 0, 1),
            self.t / BARS, np.clip(self.turnover / 20.0, 0, 2), pos_frac,
            np.clip(0.05 - self.max_dd, -1, 1), 1.0 if self.pos is None else 0.0,
        ], dtype=np.float32)
        return cand, glob

    def info(self):
        return {"equity": float(self.equity), "max_dd": float(self.max_dd),
                "reps": int(self.reps), "switches": int(self.switches),
                "out_steps": int(self.out_steps), "fees": float(self.fees_earned),
                "hedged": float(self.hedged_total)}


class VecPortfolioEnv:
    def __init__(self, panels: list[dict], reward_mode: str = "capital"):
        self.reward_mode = reward_mode
        self.envs = [PortfolioEnv(p, seed=i, reward_mode=reward_mode) for i, p in enumerate(panels)]
        self.n = len(self.envs)

    def reset(self, panels: list[dict] | None = None):
        if panels is not None:
            self.envs = [PortfolioEnv(p, seed=i, reward_mode=self.reward_mode)
                         for i, p in enumerate(panels)]
            self.n = len(self.envs)
        obs = [e.reset() for e in self.envs]
        return (np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs]))

    def observe(self):
        obs = [e.observe() for e in self.envs]
        return np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs])

    def step(self, types, cands, widths, sides):
        obs, rews, dones, infos = [], [], [], []
        for i, e in enumerate(self.envs):
            o, r, d, info = e.step(int(types[i]), int(cands[i]), int(widths[i]), int(sides[i]))
            obs.append(o); rews.append(r); dones.append(d); infos.append(info)
        return (np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs]),
                np.asarray(rews, np.float32), np.asarray(dones, bool), infos)


class SubprocPortfolioEnv:
    """VecPortfolioEnv distribue sur plusieurs process CPU.

    Le main process garde le modele/PPO sur GPU ; les workers ne font que
    stepper les environnements NumPy. Les panels sont envoyes au reset.
    """

    def __init__(self, panels: list[dict], reward_mode: str = "capital",
                 n_workers: int = 8):
        self.reward_mode = reward_mode
        self.n_workers = max(1, int(n_workers))
        self.ctx = mp.get_context("spawn")
        self.pipes: list = []
        self.procs: list = []
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self._start(panels)

    def _start(self, panels: list[dict]):
        self.panels = panels
        self.n = len(panels)
        chunks = np.array_split(np.arange(self.n), self.n_workers)
        self.chunks = [c for c in chunks if len(c) > 0]
        obs = []
        for chunk in self.chunks:
            parent, child = self.ctx.Pipe()
            sub = [panels[int(i)] for i in chunk]
            proc = self.ctx.Process(target=_portfolio_worker,
                                    args=(child, sub, self.reward_mode), daemon=True)
            proc.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(proc)
            msg = parent.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"worker init failed: {msg[0]}")
            obs.append(msg[1])
        self._obs = (np.concatenate([o[0] for o in obs], axis=0),
                     np.concatenate([o[1] for o in obs], axis=0))

    def reset(self, panels: list[dict] | None = None):
        if panels is not None:
            if len(panels) != self.n:
                self.close()
                self._start(panels)
                return self._obs
            self.panels = panels
        obs = []
        for pipe, chunk in zip(self.pipes, self.chunks):
            sub = None if panels is None else [panels[int(i)] for i in chunk]
            pipe.send(("reset", sub))
            msg = pipe.recv()
            if msg[0] != "ok":
                raise RuntimeError(f"worker reset failed: {msg[0]}")
            obs.append(msg[1])
        self._obs = (np.concatenate([o[0] for o in obs], axis=0),
                     np.concatenate([o[1] for o in obs], axis=0))
        return self._obs

    def observe(self):
        return self._obs

    def step(self, types, cands, widths, sides):
        obs, rews, dones, infos = [], [], [], []
        start = 0
        for pipe, chunk in zip(self.pipes, self.chunks):
            n = len(chunk)
            sl = slice(start, start + n)
            pipe.send(("step", (np.asarray(types[sl]), np.asarray(cands[sl]),
                                np.asarray(widths[sl]), np.asarray(sides[sl]))))
            msg = pipe.recv()
            if msg[0] != "ok":
                raise RuntimeError(f"worker step failed: {msg[0]}")
            c, g, r, d, i = msg[1]
            obs.append((c, g)); rews.append(r); dones.append(d); infos.extend(i)
            start += n
        self._obs = (np.concatenate([o[0] for o in obs], axis=0),
                     np.concatenate([o[1] for o in obs], axis=0))
        return (self._obs[0], self._obs[1],
                np.concatenate(rews, axis=0), np.concatenate(dones, axis=0), infos)

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close",))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
        self.pipes.clear(); self.procs.clear(); self.chunks.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _portfolio_worker(conn, panels: list[dict], reward_mode: str):
    env = VecPortfolioEnv(panels, reward_mode=reward_mode)
    conn.send(("ready", env.observe()))
    while True:
        try:
            cmd = conn.recv()
        except EOFError:
            break
        if cmd[0] == "close":
            break
        if cmd[0] == "reset":
            obs = env.reset(cmd[1])
            conn.send(("ok", obs))
        elif cmd[0] == "step":
            out = env.step(*cmd[1])
            conn.send(("ok", out))
        else:
            conn.send(("error", f"unknown {cmd[0]}"))


class RealPanelDataset:
    """Panels de K pools reels, alignes par index de barre (0..287)."""

    def __init__(self, bars_file, index_file, k: int = 5, exclude: set[str] | None = None):
        self.ds = RealBarsDataset(bars_file, index_file)
        self.k = int(k)
        exclude = exclude or set()
        by_pool: dict[str, list[int]] = defaultdict(list)
        for i, ep in enumerate(self.ds.episodes):
            p = str(ep["pool"])
            if p not in exclude:
                by_pool[p].append(i)
        self.by_pool = dict(by_pool)
        self.pools = sorted(self.by_pool)
        if not self.pools:
            raise RuntimeError("aucun pool reel apres exclusion")

    def __len__(self):
        return len(self.pools)

    def __getitem__(self, idx):
        rng = np.random.default_rng((int(idx) * 1_000_003 + 17) % (2**31))
        n = min(self.k, len(self.pools))
        chosen = rng.choice(self.pools, size=n, replace=False)
        arrays = {"open": [], "high": [], "low": [], "close": [], "volume": [], "fees": []}
        metas = []
        for p in chosen:
            i = int(rng.choice(self.by_pool[p]))
            bars, meta = self.ds.read_episode(i)
            for key, bkey in (("open", "open"), ("high", "high"), ("low", "low"),
                              ("close", "close"), ("volume", "volume_sol"), ("fees", "fees_sol")):
                arrays[key].append([float(b[bkey]) for b in bars])
            metas.append(meta)
        panel = {k: np.asarray(v, np.float32) for k, v in arrays.items()}
        panel["meta"] = metas
        panel["start_ts"] = None
        panel["fee_scale"] = 1.0
        return panel


class PanelSubset:
    """Sous-ensemble d'un PanelDataset sans recharger les shards."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return int(self.indices.size)

    def __getitem__(self, idx):
        return self.dataset[int(self.indices[int(idx)])]


class MixedPanelDataset:
    """Mix synthetique + reel, selection deterministe par index."""

    def __init__(self, synthetic, real, real_fraction: float = 0.35):
        self.synthetic = synthetic
        self.real = real
        self.real_fraction = float(max(0.0, min(1.0, real_fraction)))
        self._cut = int(round(self.real_fraction * 1000))

    def __len__(self):
        return len(self.synthetic)

    def __getitem__(self, idx):
        h = (int(idx) * 2654435761) & 0xFFFFFFFF
        if self.real is not None and (h % 1000) < self._cut:
            return self.real[int(idx) % len(self.real)]
        return self.synthetic[int(idx) % len(self.synthetic)]
