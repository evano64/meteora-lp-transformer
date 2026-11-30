#!/usr/bin/env python3
"""Interface d'inference live pour le modele BC 95 features.

- choisit un episode aleatoire d'un pool test (ou train) ;
- rejoue l'episode avec la politique argmax du modele ;
- expose les 288 bougies 5 min, les 24 decisions, le range, le PnL en $ ;
- la page anime les bougies a 500 ms/bougie (throttle cote client).

Le modele est `runs/fidelity/model.pt` (BC full 95 features). L'env est le meme
que l'entrainement : TVL reelle, vrais swaps/volumes, features_v2.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.actions_v2 import (  # noqa: E402
    ActionKind,
    WIDTH_PCTS,
    action_from_heads,
    describe_action,
    open_reposition,
    withdraw_total,
)
from meteora_lp.dlmm.qmath import SCALE_OFFSET, price_from_id  # noqa: E402
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.real_bars import (  # noqa: E402
    RealBarsDataset,
    make_env,
    split_indices,
    stable_seed,
)

LAMPORTS_PER_SOL = 1_000_000_000
Q64 = float(1 << SCALE_OFFSET)
SOL_PRICE = 71.9
BARS_FILE = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX_FILE = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
MODEL_FILE = ROOT / "runs" / "fidelity" / "model.pt"


class InferenceEngine:
    def __init__(
        self,
        model_path: pathlib.Path,
        bars_file: pathlib.Path,
        index_file: pathlib.Path,
        device: str = "cpu",
        label: str | None = None,
        decisions: int = 24,
        minutes_per_decision: int = 60,
        auto_width: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.decisions = int(decisions)
        self.minutes_per_decision = int(minutes_per_decision)
        self.auto_width = bool(auto_width)
        self.timeout_s = max(20.0, float(self.decisions) * 0.5)
        self._lock = threading.Lock()
        self.label = label or model_path.stem
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.n_features = int(checkpoint.get("n_features", 95))
        self.model = LPTransformer(
            n_features=self.n_features,
            max_len=289,
            d_model=128,
            n_heads=4,
            n_layers=4,
            ff_dim=512,
            width_mask=checkpoint.get("width_mask"),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.params = sum(parameter.numel() for parameter in self.model.parameters())
        self.checkpoint = str(model_path)
        self.dataset = RealBarsDataset(bars_file, index_file)
        self.episodes = self.dataset.episodes
        split = split_indices(self.episodes, test_fraction=0.10, val_fraction=0.10)
        self.train_indices = split["train"]
        self.val_indices = split["val"]
        self.test_indices = split["test"]
        self.train_set = set(self.train_indices)
        self.val_set = set(self.val_indices)
        self.test_set = set(self.test_indices)

    def split_of(self, index: int) -> str:
        if index in self.test_set:
            return "test"
        if index in self.val_set:
            return "val"
        return "train"

    def random_index(self, split: str) -> int:
        if split == "train":
            return int(random.choice(self.train_indices))
        if split == "val":
            return int(random.choice(self.val_indices))
        return int(random.choice(self.test_indices))

    def safe_random_episode(self, split: str, attempts: int = 6) -> dict:
        last_error: Exception | None = None
        for _ in range(attempts):
            index = self.random_index(split)
            try:
                return self.build_episode(index)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(
                    f"inference fail index={index} split={split}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        raise RuntimeError(
            f"aucun episode {split} valide apres {attempts} essais: {last_error}"
        )

    def build_episode(self, index: int) -> dict:
        with self._lock:
            return self._build_episode(int(index))

    def _build_episode(self, index: int) -> dict:
        episode = self.episodes[index]
        bars, meta = self.dataset.read_episode(index)
        # Meme seed que l'oracle/BC (`bc_full`) : l'env rejoue les memes swaps
        # simules que pendant l'entrainement, pas un tirage different.
        env = make_env(
            bars,
            meta,
            seed=stable_seed(episode["pool"], episode["epoch"], episode["half"], "bc_full"),
            features_v2=True,
            decisions=self.decisions,
            minutes_per_decision=self.minutes_per_decision,
        )
        env.capture_after_action = True
        h0 = env.h0
        h0_sol = h0 / LAMPORTS_PER_SOL
        capital_sol = float(env.capital_sol)
        bin_step = int(env.params.bin_step)
        decimals = int(meta.get("decimals", 6))
        stride = max(1, self.minutes_per_decision // 5)
        decisions: list[dict] = []
        pnl_series: list[dict] = []
        equity_peak = h0
        prev_net = prev_fees = prev_costs = prev_il = 0.0
        prev_wallet_pnl = prev_capital_pct = prev_net_dd = prev_wallet_dd = 0.0
        last_info = env.last_info
        started = time.monotonic()
        self.model.eval()
        for step in range(self.decisions):
            if time.monotonic() - started > self.timeout_s:
                raise TimeoutError(f"episode {index} trop lent (>{self.timeout_s:.0f} s)")
            state = env.window()
            x = torch.from_numpy(state[None]).float().to(self.device)
            with torch.no_grad():
                logits, _ = self.model(x)
            heads = [int(head[0, -1, :].argmax().item()) for head in logits]
            action = action_from_heads(heads)
            # Premier open : meme prior que l'entrainement (centre, spot, 100%).
            if step == 0 and action.kind is ActionKind.OPEN_REPOSITION:
                plan = action.plan
                action = open_reposition(
                    slot=action.slot, width=plan.width, side=0.5,
                    shape="spot", allocation=1.0,
                )
            # Auto-width : largeur = clip(4 * vol_fast, 0.5 %, 35 %).
            if self.auto_width and action.kind is ActionKind.OPEN_REPOSITION:
                plan = action.plan
                vol = float(state[-1, 1])
                target = max(0.005, min(0.35, 4.0 * vol))
                opts = [(i, pct) for i, pct in enumerate(WIDTH_PCTS) if pct is not None and i <= 6]
                bw = min(opts, key=lambda item: abs(item[1] - target))[0]
                action = open_reposition(
                    slot=action.slot, width=bw, side=plan.side,
                    shape=plan.shape, allocation=plan.allocation,
                )
            # Regle de placement : sur un nouvel open, centrer si les deux
            # inventaires sont disponibles, sinon utiliser le cote disponible.
            if action.kind is ActionKind.OPEN_REPOSITION and env.position is None:
                plan = action.plan
                price = float(env.pool.price_float())
                token_val = int(env.wallet_x) * price
                sol_val = int(env.wallet_y)
                total_val = token_val + sol_val
                if total_val > 0:
                    if token_val / total_val >= 0.01 and sol_val / total_val >= 0.01:
                        side = 0.5
                    elif token_val / total_val < 0.01:
                        side = 1.0
                    else:
                        side = 0.0
                    if side != plan.side:
                        action = open_reposition(
                            slot=action.slot, width=plan.width, side=side,
                            shape=plan.shape, allocation=plan.allocation,
                        )
            # Regle d'execution du benchmark : un retrait partiel devient un
            # retrait total. Evite les "withdraw 50 %" repetes hors range.
            if action.kind is ActionKind.WITHDRAW_PARTIAL:
                action = withdraw_total()
            window, reward, done, info = env.step_v2(action)
            after = info.get("after_action")
            if not isinstance(after, dict):
                after = env.capture_state()
            # Etat au debut de l'heure, apres l'action et avant les swaps simules.
            wallet_x = int(after["wallet_x"])
            wallet_y = int(after["wallet_y"])
            gas = int(after["gas"])
            rent = int(after["rent_locked"])
            pos_x = int(after["pos_x"])
            pos_y = int(after["pos_y"])
            pend_x = int(after["pend_x"])
            pend_y = int(after["pend_y"])
            has_position = bool(after["has_position"])
            # Prix au moment de la decision = open de la premiere bougie de l'heure.
            price = float(bars[step * stride]["open"])
            lower = upper = None
            if after.get("lower_bin") is not None and after.get("upper_bin") is not None:
                try:
                    # L'env travaille dans la meme unite que les bars (SOL par
                    # token), donc price_from_id / Q64 est directement affichable.
                    lower = price_from_id(int(after["lower_bin"]), bin_step) / Q64
                    upper = price_from_id(int(after["upper_bin"]) + 1, bin_step) / Q64
                except Exception:  # noqa: BLE001
                    lower = upper = None
            equity_sol = float(info.get("equity_sol") or 0.0)
            capital_pct = 100.0 * (equity_sol / h0_sol - 1.0) if h0_sol else 0.0
            pnl_usd = (equity_sol - h0_sol) * SOL_PRICE
            net = float(info.get("cum_net_pct") or 0.0)
            fees = float(info.get("cum_fees_pct") or 0.0)
            costs = float(info.get("cum_costs_pct") or 0.0)
            il = float(info.get("cum_il_pct") or 0.0)
            dd = float(info.get("max_drawdown_pct") or 0.0)
            in_range = bool(info.get("in_range") or False)
            plan = action.plan
            requested_open = action.kind.value == "open_reposition"
            open_failed = requested_open and not has_position
            open_failure_reason = None
            if open_failed:
                wallet_sol_after = wallet_y / LAMPORTS_PER_SOL
                wallet_token_after = wallet_x / (10 ** decimals)
                side = plan.side if plan is not None else None
                if wallet_sol_after < 1e-3 and wallet_token_after > 0:
                    if side == 1.0:
                        open_failure_reason = (
                            "wallet 100 % token : aucun SOL pour ouvrir sous le prix"
                        )
                    else:
                        open_failure_reason = (
                            "wallet 100 % token : aucun SOL pour équilibrer le range"
                        )
                elif wallet_token_after < 1e-9 and wallet_sol_after > 0:
                    if side == 0.0:
                        open_failure_reason = (
                            "wallet 100 % SOL : aucun token pour ouvrir au-dessus du prix"
                        )
                    else:
                        open_failure_reason = (
                            "wallet 100 % SOL : aucun token pour équilibrer le range"
                        )
                else:
                    open_failure_reason = "dépôt nul : ouverture impossible"
            decisions.append(
                {
                    "step": step,
                    "bar_index": step * stride,
                    "timestamp": bars[step * stride]["timestamp"],
                    "action": describe_action(action, bin_step=bin_step, active_bin=env.pool.active_id),
                    "kind": action.kind.value,
                    "heads": heads,
                    "width": plan.width if plan else None,
                    "width_label": plan.width_label if plan else None,
                    "side": plan.side if plan else None,
                    "shape": plan.shape if plan else None,
                    "allocation": plan.allocation if plan else None,
                    "fraction": action.fraction if action.kind.value == "withdraw_partial" else None,
                    "slot": action.slot,
                    "price": price,
                    "lower": lower,
                    "upper": upper,
                    "equity_sol": equity_sol,
                    "capital_pct": capital_pct,
                    "pnl_usd": pnl_usd,
                    "net_pct": net,
                    "net_usd": net / 100.0 * h0_sol * SOL_PRICE,
                    "start_net_pct": prev_net,
                    "start_net_usd": prev_net / 100.0 * h0_sol * SOL_PRICE,
                    "start_pnl_usd": prev_wallet_pnl,
                    "start_capital_pct": prev_capital_pct,
                    "start_fees_pct": prev_fees,
                    "start_costs_pct": prev_costs,
                    "start_il_pct": prev_il,
                    "start_drawdown_pct": prev_net_dd,
                    "start_wallet_dd_pct": prev_wallet_dd,
                    "fees_pct": fees,
                    "costs_pct": costs,
                    "il_pct": il,
                    "drawdown_pct": dd,
                    "has_position": has_position,
                    "in_range": in_range,
                    "executed": bool(info.get("executed_v2")),
                    "reward": float(reward),
                    "repositions": int(info.get("repositions") or 0),
                    "position_value": (pos_x * price + pos_y) / LAMPORTS_PER_SOL if has_position else 0.0,
                    "requested_open": requested_open,
                    "position_after": has_position,
                    "open_failed": open_failed,
                    "open_failure_reason": open_failure_reason,
                    "wallet_sol": wallet_y / LAMPORTS_PER_SOL,
                    "wallet_token": wallet_x / (10 ** decimals),
                }
            )
            # Valorisation bougie par bougie : on part de l'etat post-action
            # (debut d'heure), on mark-to-market au close de chaque bougie, puis
            # on repartit le flux de l'heure (frais - couts - IL) lineairement
            # jusqu'a l'equity exacte de fin d'heure.
            end_price = float(bars[step * stride + stride - 1]["close"])
            end_equity_raw = equity_sol * LAMPORTS_PER_SOL
            start_value_at_end = (
                wallet_x * end_price
                + wallet_y
                + gas
                + rent
                + pos_x * end_price
                + pos_y
                + pend_x * end_price
                + pend_y
            )
            hour_flow = end_equity_raw - start_value_at_end
            for j in range(stride):
                bar = bars[step * stride + j]
                close = float(bar["close"])
                start_value = (
                    wallet_x * close
                    + wallet_y
                    + gas
                    + rent
                    + pos_x * close
                    + pos_y
                    + pend_x * close
                    + pend_y
                )
                t = (j + 1) / float(stride)
                equity_raw_bar = start_value + hour_flow * t
                equity_sol_bar = max(equity_raw_bar, 1.0) / LAMPORTS_PER_SOL
                capital_pct_bar = 100.0 * (equity_sol_bar / h0_sol - 1.0) if h0_sol else 0.0
                pnl_bar = (equity_sol_bar - h0_sol) * SOL_PRICE
                equity_peak = max(equity_peak, equity_raw_bar)
                dd_bar = 100.0 * (equity_peak - equity_raw_bar) / h0 if h0 else 0.0
                net_bar = prev_net + (net - prev_net) * t
                fees_bar = prev_fees + (fees - prev_fees) * t
                costs_bar = prev_costs + (costs - prev_costs) * t
                il_bar = prev_il + (il - prev_il) * t
                net_usd_bar = net_bar / 100.0 * h0_sol * SOL_PRICE
                bar_in_range = bool(lower is not None and lower <= close <= upper)
                pnl_series.append(
                    {
                        "bar_index": step * stride + j,
                        "timestamp": bar["timestamp"],
                        "open": float(bar["open"]),
                        "high": float(bar["high"]),
                        "low": float(bar["low"]),
                        "close": close,
                        "volume_sol": float(bar["volume_sol"]),
                        "price": close,
                        "capital_pct": capital_pct_bar,
                        "pnl_usd": pnl_bar,
                        "equity_sol": equity_sol_bar,
                        "net_pct": net_bar,
                        "net_usd": net_usd_bar,
                        "fees_pct": fees_bar,
                        "costs_pct": costs_bar,
                        "il_pct": il_bar,
                        "drawdown_pct": dd_bar,
                        "net_drawdown_pct": dd,
                        "in_range": bar_in_range,
                        "lower": lower,
                        "upper": upper,
                        "has_position": has_position,
                        "decision": step,
                        "action": action.kind.value,
                    }
                )
            prev_net, prev_fees, prev_costs, prev_il = net, fees, costs, il
            prev_wallet_pnl = pnl_usd
            prev_capital_pct = capital_pct
            prev_net_dd = dd
            prev_wallet_dd = pnl_series[-1]["drawdown_pct"] if pnl_series else 0.0
            last_info = info
            if done:
                break
        last_bar = pnl_series[-1] if pnl_series else {}
        return {
            "pool": str(episode["pool"]),
            "name": meta.get("name"),
            "epoch": int(episode["epoch"]),
            "half": int(episode["half"]),
            "split": self.split_of(int(index)),
            "index": int(index),
            "bin_step": int(meta.get("bin_step", 20)),
            "decimals": decimals,
            "tvl": float(meta.get("tvl") or 0.0),
            "capital_sol": capital_sol,
            "sol_price": SOL_PRICE,
            "model_params": self.params,
            "features": self.n_features,
            "model_label": self.label,
            "checkpoint": self.checkpoint,
            "steps": len(decisions),
            "bars_count": len(pnl_series),
            "elapsed_ms": round((time.monotonic() - started) * 1000.0, 1),
            "bars": [
                {
                    "timestamp": bar["timestamp"],
                    "open": float(bar["open"]),
                    "high": float(bar["high"]),
                    "low": float(bar["low"]),
                    "close": float(bar["close"]),
                    "volume_sol": float(bar["volume_sol"]),
                }
                for bar in bars
            ],
            "decisions": decisions,
            "pnl_series": pnl_series,
            "final": {
                "net_pct": float(last_info.get("cum_net_pct") or 0.0),
                "net_usd": float(last_bar.get("net_usd") or 0.0),
                "capital_pct": float(last_bar.get("capital_pct") or 0.0),
                "pnl_usd": float(last_bar.get("pnl_usd") or 0.0),
                "fees_pct": float(last_info.get("cum_fees_pct") or 0.0),
                "costs_pct": float(last_info.get("cum_costs_pct") or 0.0),
                "il_pct": float(last_info.get("cum_il_pct") or 0.0),
                "drawdown_pct": float(last_info.get("max_drawdown_pct") or 0.0),
                "wallet_dd_pct": float(last_bar.get("drawdown_pct") or 0.0),
                "repositions": int(last_info.get("repositions") or 0),
                "failed_opens": sum(1 for dec in decisions if dec.get("open_failed")),
                "has_position": bool(last_bar.get("has_position")),
                "lower": last_bar.get("lower"),
                "upper": last_bar.get("upper"),
                "in_range": bool(last_bar.get("in_range")),
            },
        }


HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meteora LP // Inference Live</title>
<style>
:root{--bg:#060a0f;--panel:#0c141c;--panel2:#091018;--line:#1b2a38;--fg:#d8f8e8;--dim:#7d98ad;--muted:#557084;--green:#39ff9a;--cyan:#49d7ff;--amber:#ffcf5c;--red:#ff5d6c;--violet:#b794ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 600px at 70% -10%,#10202c 0%,var(--bg) 55%);color:var(--fg);font:13px/1.45 "JetBrains Mono","Fira Code",ui-monospace,monospace}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:12px 20px;border-bottom:1px solid var(--line);background:rgba(6,10,15,.85);position:sticky;top:0;backdrop-filter:blur(10px);z-index:5;flex-wrap:wrap}
h1{font-size:15px;letter-spacing:.16em;margin:0;color:var(--cyan)}h1 b{color:var(--green)}
.header-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button,select{background:#0b141d;color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:6px 10px;font:11px/1.4 "JetBrains Mono",monospace;cursor:pointer}
button:hover,select:hover{border-color:var(--cyan)}button.primary{border-color:var(--green);color:var(--green)}
.badge{padding:4px 9px;border:1px solid var(--line);border-radius:999px;color:var(--amber);font-size:10px;letter-spacing:.1em;text-transform:uppercase}
main{padding:14px 18px 30px;max-width:1700px;margin:0 auto;display:grid;gap:12px;grid-template-columns:repeat(12,1fr)}
.panel{background:linear-gradient(180deg,rgba(17,27,38,.92),rgba(9,15,22,.92));border:1px solid var(--line);border-radius:11px;padding:13px;box-shadow:0 10px 30px rgba(0,0,0,.22)}
.panel h2{font-size:10px;letter-spacing:.15em;color:var(--dim);margin:0 0 8px;font-weight:600;display:flex;justify-content:space-between;gap:8px}
.span12{grid-column:span 12}.span9{grid-column:span 9}.span8{grid-column:span 8}.span6{grid-column:span 6}.span4{grid-column:span 4}.span3{grid-column:span 3}
.meta{display:flex;gap:18px;flex-wrap:wrap;align-items:center;font-size:11px;color:var(--dim)}
.meta b{color:var(--fg)}
.chart-wrap{position:relative;height:520px;background:#05090d;border:1px solid var(--line);border-radius:9px;overflow:hidden}
#chart{display:block;width:100%;height:100%;cursor:crosshair}
.tooltip{position:absolute;display:none;pointer-events:none;background:rgba(4,8,12,.97);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:11px;z-index:3;min-width:210px;box-shadow:0 8px 24px rgba(0,0,0,.5)}
.tooltip .tt{color:var(--cyan);font-weight:700;margin-bottom:4px}.tooltip .tr{display:flex;justify-content:space-between;gap:14px;color:var(--dim)}.tooltip .tr b{color:var(--fg)}
.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.stat{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.stat .k{font-size:9px;letter-spacing:.1em;color:var(--muted);text-transform:uppercase}.stat .v{font-size:17px;color:var(--cyan);margin-top:2px;font-variant-numeric:tabular-nums}.stat .s{font-size:10px;color:var(--muted)}
.ok{color:var(--green)!important}.bad{color:var(--red)!important}.warn{color:var(--amber)!important}.violet{color:var(--violet)!important}.muted{color:var(--dim)!important}
.range{font-size:11px;color:var(--dim);margin:6px 0}.range b{color:var(--fg)}
.action{font-size:12px;color:var(--amber);min-height:34px;line-height:1.4}
.log{height:300px;overflow:auto;border:1px solid var(--line);border-radius:8px;background:#05090d}
table{width:100%;border-collapse:collapse;font-size:11px}th,td{text-align:left;padding:5px 7px;border-bottom:1px solid #12202c;white-space:nowrap}th{color:var(--muted);font-weight:500;font-size:9px;letter-spacing:.06em;text-transform:uppercase;position:sticky;top:0;background:#070d13}
tr.current td{background:rgba(57,255,154,.08);color:var(--green)}
.num{text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:10px;color:var(--dim);margin-top:6px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:middle}
.hint{font-size:10px;color:var(--muted);margin-top:5px}
.note{font-size:10px;line-height:1.45;color:var(--muted);margin-top:7px;border-left:2px solid var(--line);padding-left:8px}
.final{font-size:11px;line-height:1.5;color:var(--dim);margin-top:9px;border-top:1px solid var(--line);padding-top:8px;min-height:18px}
.pill{display:inline-block;padding:1px 7px;border:1px solid var(--line);border-radius:999px;font-size:10px;color:var(--dim)}
@media(max-width:1100px){.span9,.span8,.span6,.span4,.span3{grid-column:span 12}.chart-wrap{height:420px}}
</style>
</head>
<body>
<header>
  <h1>METEORA LP <b>//</b> INFERENCE LIVE</h1>
  <div class="header-right">
    <span class="badge" id="model-badge">BC 95f</span>
    <span class="badge" id="split-badge">test</span>
    <button class="primary" id="btn-random-test">Random test</button>
    <button id="btn-random-train">Random train</button>
    <button id="btn-play">Pause</button>
    <button id="btn-restart">Restart</button>
    <select id="speed" title="Vitesse d'animation">
      <option value="1000">1 s / bougie</option>
      <option value="500" selected>500 ms / bougie</option>
      <option value="250">250 ms / bougie</option>
    </select>
    <span class="pill" id="progress-pill">0 / 288</span>
  </div>
</header>
<main>
  <section class="panel span12">
    <div class="meta" id="meta"></div>
  </section>

  <section class="panel span9">
    <h2>CHART 5 MIN <span class="hint" id="chart-hint">net hedgé = cyan · wallet = violet · 500 ms/bougie</span></h2>
    <div class="chart-wrap" id="chart-wrap">
      <canvas id="chart"></canvas>
      <div class="tooltip" id="tooltip"></div>
    </div>
    <div class="legend">
      <span><i style="background:#39ff9a"></i>bougie haussière</span>
      <span><i style="background:#ff5d6c"></i>bougie baissière</span>
      <span><i style="background:rgba(57,255,154,.25)"></i>range in-range</span>
      <span><i style="background:rgba(255,93,108,.22)"></i>range hors range</span>
      <span><i style="background:#ff5d6c"></i>✕ ouverture échouée</span>
      <span><i style="background:#49d7ff"></i>net hedgé $ (frais − coûts − IL)</span>
      <span><i style="background:#b794ff"></i>wallet $ (équité réelle)</span>
    </div>
    <div class="note">Le <b>net hedgé</b> neutralise le prix du token : c’est la métrique du backtest (frais − coûts − IL). Le <b>wallet</b> est la valeur réelle du portefeuille, exposition au token incluse. Les deux peuvent diverger fortement : un net positif avec un wallet négatif signifie que le LP gagne en frais/IL une fois l’exposition neutralisée, mais que la baisse du token fait perdre le portefeuille.</div>
  </section>

  <section class="panel span3">
    <h2>DÉCISION COURANTE</h2>
    <div class="action" id="action">—</div>
    <div class="range" id="range">range —</div>
    <div class="stats">
      <div class="stat"><div class="k">PnL net hedgé $</div><div class="v" id="pnl">—</div><div class="s" id="pnl-pct">—</div></div>
      <div class="stat"><div class="k">Net hedgé %</div><div class="v" id="net">—</div><div class="s">frais − coûts − IL</div></div>
      <div class="stat"><div class="k">Frais %</div><div class="v ok" id="fees">—</div><div class="s">cumulés</div></div>
      <div class="stat"><div class="k">IL %</div><div class="v bad" id="il">—</div><div class="s">impermanent loss</div></div>
      <div class="stat"><div class="k">DD net %</div><div class="v warn" id="dd">—</div><div class="s">max (backtest)</div></div>
      <div class="stat"><div class="k">DD wallet %</div><div class="v warn" id="ddw">—</div><div class="s">max (équité)</div></div>
      <div class="stat"><div class="k">Prix</div><div class="v" id="price">—</div><div class="s" id="in-range">—</div></div>
      <div class="stat"><div class="k">Position</div><div class="v" id="pos">—</div><div class="s" id="alloc">—</div></div>
      <div class="stat"><div class="k">Barre</div><div class="v" id="bar">—</div><div class="s" id="time">—</div></div>
      <div class="stat"><div class="k">Épisode</div><div class="v" id="episode">—</div><div class="s" id="repos">—</div></div>
    </div>
    <div class="final" id="final">—</div>
  </section>

  <section class="panel span12">
    <h2>DÉCISIONS DU MODÈLE <span class="hint"><span id="decision-count">0</span> / 24 décisions horaires · état au moment de la décision · la plus récente en haut</span></h2>
    <div class="log" id="log"></div>
  </section>
</main>
<script>
const $=id=>document.getElementById(id);
const S={data:null,visible:0,timer:null,speed:500,playing:false,loading:false};
const COLORS={green:'#39ff9a',red:'#ff5d6c',cyan:'#49d7ff',amber:'#ffcf5c',violet:'#b794ff',dim:'#7d98ad',muted:'#557084'};
function fmt(n,d=2){return n==null||Number.isNaN(Number(n))?'—':Number(n).toFixed(d)}
function signed(n,d=2,suffix=''){if(n==null||Number.isNaN(Number(n)))return '—';const v=Number(n);return `<span class="${v>0?'ok':v<0?'bad':''}">${v>=0?'+':''}${v.toFixed(d)}${suffix}</span>`}
function fmtPrice(v){if(v==null||Number.isNaN(Number(v)))return '—';const a=Math.abs(v);if(a>=1000)return v.toFixed(2);if(a>=1)return v.toFixed(4);if(a>=0.001)return v.toFixed(6);return v.toExponential(3)}
function fmtTime(ts){if(!ts)return '—';return new Date(Number(ts)*1000).toLocaleTimeString('fr-FR',{hour:'2-digit',minute:'2-digit'})}
function fmtDate(ts){if(!ts)return '—';return new Date(Number(ts)*1000).toLocaleDateString('fr-FR',{day:'2-digit',month:'2-digit'})}
function rangeText(o){if(!o||o.lower==null||o.upper==null)return '—';return `${fmtPrice(o.lower)} → ${fmtPrice(o.upper)}`}
function actionShort(dec){
  if(!dec)return '—';
  if(dec.kind==='keep')return 'keep';
  if(dec.kind==='withdraw_total')return 'withdraw total';
  if(dec.kind==='withdraw_partial')return `withdraw ${fmt((dec.fraction||0)*100,0)} %`;
  return `open ${dec.width_label||''} · side ${fmt((dec.side??0)*100,0)} % · alloc ${fmt((dec.allocation??0)*100,0)} % · ${dec.shape||''}`;
}
function current(){
  const d=S.data;if(!d||!d.pnl_series.length)return null;
  const i=Math.max(0,Math.min(S.visible-1,d.pnl_series.length-1));
  const bar=d.pnl_series[i];
  const dec=d.decisions[Math.min(bar.decision,d.decisions.length-1)]||d.decisions[0];
  return {bar:bar,decision:dec,index:i};
}
function lastOpen(step){
  const d=S.data;if(!d)return null;
  for(let i=Math.min(step,d.decisions.length-1);i>=0;i--){
    if(d.decisions[i].allocation!=null)return d.decisions[i];
  }
  return null;
}
function renderMeta(){
  const d=S.data;if(!d)return;
  const tvlSol=Math.max(1000,(d.tvl||0)/(d.sol_price||71.9));
  $('model-badge').textContent=d.model_label||'modèle';
  document.title=`Meteora LP // Inference Live · ${d.model_label||''}`;
  $('split-badge').textContent=d.split;
  $('meta').innerHTML=`
    <span>pool <b>${d.name||d.pool.slice(0,8)}</b> <span class="muted">${d.pool.slice(0,8)}…</span></span>
    <span>epoch <b>${d.epoch}</b> · half <b>${d.half}</b></span>
    <span>split <b>${d.split}</b></span>
    <span>modèle <b>${d.model_params}</b> params · <b>${d.features}</b> features</span>
    <span>capital <b>${fmt(d.capital_sol,1)} SOL</b> · 1 SOL = <b>${fmt(d.sol_price,1)} $</b></span>
    <span>bin step <b>${d.bin_step}</b> · TVL <b>${fmt(tvlSol,0)} SOL</b> <span class="muted">(source ${fmt(d.tvl,0)} $)</span></span>
    <span>build <b>${fmt(d.elapsed_ms,0)} ms</b></span>`;
}
function renderPanel(){
  const d=S.data,c=current();if(!d||!c)return;
  const b=c.bar,dec=c.decision,n=d.pnl_series.length,done=S.visible>=n,fail=!!dec.open_failed;
  $('action').innerHTML=`<span class="pill">${dec.kind}</span> <span title="${(dec.action||'').replace(/"/g,'&quot;')}">${actionShort(dec)}</span>${fail?' <span class="bad">échec</span>':''}${done?' <span class="ok">· FIN</span>':''}`;
  $('range').innerHTML=`range ${rangeText(b)}${fail?` · <span class="bad">${dec.open_failure_reason||'ouverture non exécutée'}</span>`:''}`;
  $('pnl').innerHTML=signed(b.net_usd,2,' $');
  $('pnl-pct').innerHTML=`wallet ${signed(b.pnl_usd,2,' $')} · ${signed(b.capital_pct,2,' %')} equity`;
  $('net').innerHTML=signed(b.net_pct,3,' %');
  $('fees').textContent=`${fmt(b.fees_pct,3)} %`;
  $('il').textContent=`${fmt(b.il_pct,3)} %`;
  $('dd').textContent=`${fmt(b.net_drawdown_pct,2)} %`;
  $('ddw').textContent=`${fmt(b.drawdown_pct,2)} %`;
  $('price').textContent=fmtPrice(b.price);
  $('in-range').innerHTML=b.in_range?'<span class="ok">in range</span>':(b.has_position?'<span class="bad">hors range</span>':'<span class="muted">pas de position</span>');
  $('pos').textContent=b.has_position?'ouverte':'fermée';
  const op=b.has_position?lastOpen(dec.step):null;
  $('alloc').textContent=op?`dernière : ${op.width_label||''} · side ${fmt((op.side??0)*100,0)} % · alloc ${fmt((op.allocation??0)*100,0)} % · ${op.shape||''}`:'—';
  $('bar').textContent=`${c.index+1} / ${n}`;
  $('time').textContent=`${fmtDate(b.timestamp)} ${fmtTime(b.timestamp)}`;
  $('episode').textContent=`${Math.min(dec.step+1,d.steps)} / ${d.steps}`;
  const fails=d.decisions.filter(x=>x.bar_index<S.visible&&x.open_failed).length;
  $('repos').textContent=`${dec.repositions} repositions · ${fails} échecs`;
  $('progress-pill').textContent=`${S.visible} / ${n}`;
  $('chart-hint').textContent=`${S.speed} ms/bougie · prix log · net ${fmt(b.net_usd,2)} $ · wallet ${fmt(b.pnl_usd,2)} $`;
  const f=d.final;
  $('final').innerHTML=done
    ? `FIN · <b class="${f.net_usd>=0?'ok':'bad'}">net ${fmt(f.net_usd,2)} $ (${fmt(f.net_pct,2)} %)</b> · <b class="${f.pnl_usd>=0?'ok':'bad'}">wallet ${fmt(f.pnl_usd,2)} $ (${fmt(f.capital_pct,2)} %)</b> · frais ${fmt(f.fees_pct,2)} % · IL ${fmt(f.il_pct,2)} % · DD net ${fmt(f.drawdown_pct,2)} % · ${f.repositions} repositions${f.failed_opens?` · ${f.failed_opens} ouvertures échouées`:''}`
    : `en cours · ${S.visible} / ${n} bougies · net ${fmt(b.net_usd,2)} $ · wallet ${fmt(b.pnl_usd,2)} $`;
}
function renderLog(){
  const d=S.data;if(!d)return;
  const n=d.pnl_series.length,upto=Math.min(S.visible,n),cur=current();
  const elapsed=d.decisions.filter(x=>x.bar_index<upto).slice().reverse();
  $('decision-count').textContent=String(elapsed.length);
  if(!elapsed.length){$('log').innerHTML='<div class="hint" style="padding:12px">en attente de la première décision…</div>';return;}
  const rows=elapsed.map(dec=>{
    const active=cur&&cur.decision&&cur.decision.step===dec.step;
    const fail=dec.open_failed;
    const sb=d.pnl_series[dec.bar_index]||{};
    return `<tr class="${active?'current':''}"><td>${dec.step+1}</td><td>${fmtTime(dec.timestamp)}</td><td title="${(dec.action||'').replace(/"/g,'&quot;')}">${actionShort(dec)}${fail?' <span class="bad">échec</span>':''}</td><td>${rangeText(dec)}</td><td class="num">${fmtPrice(dec.price)}</td><td class="num">${signed(dec.start_net_usd,2,' $')}</td><td class="num">${signed(dec.start_pnl_usd,2,' $')}</td><td class="num">${signed(dec.start_net_pct,3,' %')}</td><td class="num">${fmt(dec.start_fees_pct,3)} %</td><td class="num">${fmt(dec.start_il_pct,3)} %</td><td class="num">${fmt(dec.start_drawdown_pct,2)} %</td><td>${sb.in_range?'<span class="ok">in</span>':'<span class="muted">out</span>'}</td></tr>`;
  }).join('');
  $('log').innerHTML=`<table><thead><tr><th>#</th><th>heure</th><th>action</th><th>range</th><th class="num">prix</th><th class="num">net $</th><th class="num">wallet $</th><th class="num">net %</th><th class="num">frais %</th><th class="num">IL %</th><th class="num">DD net %</th><th>in/out</th></tr></thead><tbody>${rows}</tbody></table>`;
}
/* ------------------------------ chart ------------------------------ */
const chart={canvas:null,ctx:null,wrap:null,tooltip:null,w:0,h:0,dpr:1};
function initChart(){
  chart.canvas=$('chart');chart.ctx=chart.canvas.getContext('2d');chart.wrap=$('chart-wrap');chart.tooltip=$('tooltip');
  chart.canvas.addEventListener('mousemove',onHover);
  chart.canvas.addEventListener('mouseleave',()=>{chart.tooltip.style.display='none';});
  if(window.ResizeObserver){new ResizeObserver(()=>draw()).observe(chart.wrap);}else{window.addEventListener('resize',draw);}
}
function resize(){
  const r=chart.wrap.getBoundingClientRect();chart.dpr=window.devicePixelRatio||1;
  chart.canvas.width=Math.max(320,Math.floor(r.width*chart.dpr));chart.canvas.height=Math.max(240,Math.floor(r.height*chart.dpr));
  chart.canvas.style.width=r.width+'px';chart.canvas.style.height=r.height+'px';
  chart.ctx.setTransform(chart.dpr,0,0,chart.dpr,0,0);chart.w=r.width;chart.h=r.height;
}
function draw(){
  if(!chart.ctx||!S.data)return;
  resize();const ctx=chart.ctx,W=chart.w,H=chart.h;ctx.clearRect(0,0,W,H);
  const d=S.data,series=d.pnl_series,n=series.length;
  const visible=Math.max(1,Math.min(S.visible||1,n));
  const padL=64,padR=18,padT=16,padB=26;
  const priceH=Math.floor((H-padT-padB)*0.64),pnlTop=padT+priceH+18,pnlH=H-padB-pnlTop;
  const plotW=W-padL-padR;
  let lo=Infinity,hi=-Infinity;
  for(const b of d.bars){if(b.low<lo)lo=b.low;if(b.high>hi)hi=b.high;}
  for(let i=0;i<visible;i++){const p=series[i];if(p.lower!=null){lo=Math.min(lo,p.lower);hi=Math.max(hi,p.upper);}}
  if(!Number.isFinite(lo)||!Number.isFinite(hi)||lo===hi){lo=(lo||0)-1;hi=(hi||0)+1;}
  lo=Math.max(lo,1e-12);hi=Math.max(hi,lo*1.0001);
  const logPad=Math.pow(hi/lo,0.04);lo/=logPad;hi*=logPad;
  let pmin=0,pmax=0;
  for(let i=0;i<visible;i++){const p=series[i];pmin=Math.min(pmin,p.pnl_usd,p.net_usd);pmax=Math.max(pmax,p.pnl_usd,p.net_usd);}
  if(pmax-pmin<1){const mid=(pmax+pmin)/2;pmin=mid-0.5;pmax=mid+0.5;}
  const ppad=(pmax-pmin)*0.12;pmin-=ppad;pmax+=ppad;
  const x=i=>padL+(n<=1?plotW/2:(i/(n-1))*plotW);
  const ly=v=>Math.log(Math.max(v,1e-12));
  const y=v=>padT+(1-(ly(v)-ly(lo))/(ly(hi)-ly(lo)))*priceH;
  const py=v=>pnlTop+(1-(v-pmin)/(pmax-pmin))*pnlH;
  // price grid
  ctx.strokeStyle='#15232f';ctx.lineWidth=1;ctx.font='10px monospace';
  for(let k=0;k<=4;k++){const v=lo*Math.pow(hi/lo,k/4),yy=y(v);ctx.beginPath();ctx.moveTo(padL,yy);ctx.lineTo(W-padR,yy);ctx.stroke();ctx.fillStyle=COLORS.muted;ctx.fillText(fmtPrice(v),4,yy+3);}
  // pnl grid
  ctx.strokeStyle='#15232f';ctx.beginPath();ctx.moveTo(padL,py(0));ctx.lineTo(W-padR,py(0));ctx.stroke();
  ctx.fillStyle=COLORS.muted;ctx.fillText(fmt(pmax,0)+' $',4,pnlTop+10);ctx.fillText(fmt(pmin,0)+' $',4,pnlTop+pnlH);
  // x ticks
  ctx.fillStyle=COLORS.muted;
  for(let k=0;k<=6;k++){const idx=Math.round(k*(n-1)/6);ctx.fillText(String(idx+1),x(idx)-6,H-8);}
  // decision separators (deja passees uniquement)
  for(const dec of d.decisions){
    if(dec.bar_index>=visible)continue;
    const xx=x(dec.bar_index);
    ctx.strokeStyle='rgba(125,152,173,.13)';ctx.setLineDash([2,4]);
    ctx.beginPath();ctx.moveTo(xx,padT);ctx.lineTo(xx,H-padB);ctx.stroke();ctx.setLineDash([]);
  }
  const bw=Math.max(1.2,Math.min(6,plotW/Math.max(1,n)*0.62));
  function candle(p,color){
    const xx=x(p.bar_index),yo=y(p.open),yc=y(p.close),yh=y(p.high),yl=y(p.low);
    ctx.strokeStyle=color;ctx.fillStyle=color;
    ctx.beginPath();ctx.moveTo(xx,yh);ctx.lineTo(xx,yl);ctx.stroke();
    const top=Math.min(yo,yc),h=Math.max(1,Math.abs(yc-yo));ctx.fillRect(xx-bw/2,top,bw,h);
  }
  // futur : bougies grises, pas de spoil des ranges/decisions
  for(let i=visible;i<n;i++){candle(series[i],'rgba(125,152,173,.32)');}
  // range bands (passe)
  for(let i=0;i<visible;i++){
    const b=series[i];
    if(b.lower==null||b.upper==null)continue;
    const x0=x(i),x1=Math.max(x0+1,x(Math.min(i+1,n-1)));
    const yl=y(Math.min(b.upper,hi)),yu=y(Math.max(b.lower,lo));
    ctx.fillStyle=b.in_range?'rgba(57,255,154,.18)':'rgba(255,93,108,.14)';
    ctx.fillRect(x0,yl,Math.max(1,x1-x0),Math.max(1,yu-yl));
    ctx.strokeStyle=b.in_range?'rgba(57,255,154,.38)':'rgba(255,93,108,.34)';
    ctx.beginPath();ctx.moveTo(x0,yl);ctx.lineTo(x1,yl);ctx.moveTo(x0,yu);ctx.lineTo(x1,yu);ctx.stroke();
  }
  // bougies passees
  for(let i=0;i<visible;i++){const p=series[i];candle(p,p.close>=p.open?COLORS.green:COLORS.red);}
  // marqueurs d'action
  for(const dec of d.decisions){
    if(dec.bar_index>=visible)continue;
    const xx=x(dec.bar_index),yy=y(dec.price);
    if(dec.open_failed){
      ctx.strokeStyle=COLORS.red;ctx.lineWidth=1.6;
      ctx.beginPath();ctx.moveTo(xx-4,yy-4);ctx.lineTo(xx+4,yy+4);ctx.moveTo(xx+4,yy-4);ctx.lineTo(xx-4,yy+4);ctx.stroke();
      continue;
    }
    const color=dec.kind==='open_reposition'?COLORS.cyan:(dec.kind.startsWith('withdraw')?COLORS.red:COLORS.muted);
    ctx.fillStyle=color;ctx.beginPath();
    if(dec.kind==='open_reposition'){ctx.moveTo(xx,yy-6);ctx.lineTo(xx-4,yy+2);ctx.lineTo(xx+4,yy+2);}
    else if(dec.kind.startsWith('withdraw')){ctx.moveTo(xx,yy+6);ctx.lineTo(xx-4,yy-2);ctx.lineTo(xx+4,yy-2);}
    else {ctx.arc(xx,yy,2.2,0,Math.PI*2);}
    ctx.fill();
    if(dec.kind!=='keep'){
      ctx.font='8px monospace';ctx.fillStyle=color;
      ctx.fillText(dec.kind==='open_reposition'?'OPEN':'EXIT',Math.min(W-padR-28,xx+4),yy-7);
    }
  }
  // net hedge line (cyan) + wallet line (violet dashed)
  ctx.strokeStyle=COLORS.cyan;ctx.lineWidth=1.7;ctx.beginPath();
  for(let i=0;i<visible;i++){const xx=x(i),yy=py(series[i].net_usd);if(i===0)ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy);}
  ctx.stroke();
  ctx.strokeStyle=COLORS.violet;ctx.lineWidth=1.15;ctx.setLineDash([4,3]);ctx.beginPath();
  for(let i=0;i<visible;i++){const xx=x(i),yy=py(series[i].pnl_usd);if(i===0)ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy);}
  ctx.stroke();ctx.setLineDash([]);
  // curseur courant
  const ci=visible-1,cur=series[ci],cx=x(ci);
  ctx.strokeStyle='rgba(73,215,255,.30)';ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(cx,padT);ctx.lineTo(cx,H-padB);ctx.stroke();ctx.setLineDash([]);
  ctx.strokeStyle='rgba(255,207,92,.32)';ctx.beginPath();ctx.moveTo(padL,y(cur.price));ctx.lineTo(W-padR,y(cur.price));ctx.stroke();
  ctx.font='bold 10px monospace';
  ctx.fillStyle=COLORS.cyan;ctx.fillText(fmt(cur.net_usd,2)+' $',Math.min(W-padR-62,cx+6),py(cur.net_usd)-5);
  ctx.fillStyle=COLORS.violet;ctx.fillText(fmt(cur.pnl_usd,2)+' $',Math.min(W-padR-62,cx+6),py(cur.pnl_usd)+12);
  ctx.fillStyle=COLORS.amber;ctx.font='10px monospace';ctx.fillText(fmtPrice(cur.price),W-padR-64,y(cur.price)-4);
  ctx.fillStyle=COLORS.cyan;ctx.font='bold 9px monospace';ctx.fillText(visible>=n?'FIN':'NOW',Math.min(W-padR-26,cx+4),padT+9);
  chart.visible=visible;
}
function onHover(e){
  if(!S.data||S.visible<1)return;
  const rect=chart.canvas.getBoundingClientRect(),mx=e.clientX-rect.left;
  const n=S.data.pnl_series.length,padL=64,padR=18,plotW=chart.w-padL-padR;
  if(mx<padL||mx>chart.w-padR){chart.tooltip.style.display='none';return;}
  const idx=Math.max(0,Math.min(S.visible-1,Math.round((mx-padL)/plotW*(n-1))));
  const b=S.data.pnl_series[idx],dec=S.data.decisions[b.decision]||{};
  chart.tooltip.innerHTML=`<div class="tt">${fmtDate(b.timestamp)} ${fmtTime(b.timestamp)} · bougie ${idx+1}</div>
    <div class="tr"><span>OHLC</span><b>${fmtPrice(b.open)} / ${fmtPrice(b.high)} / ${fmtPrice(b.low)} / ${fmtPrice(b.close)}</b></div>
    <div class="tr"><span>Net hedgé</span><b>${fmt(b.net_usd,2)} $ · ${fmt(b.net_pct,3)} %</b></div>
    <div class="tr"><span>Wallet</span><b>${fmt(b.pnl_usd,2)} $ · ${fmt(b.capital_pct,2)} %</b></div>
    <div class="tr"><span>Frais / IL</span><b>${fmt(b.fees_pct,3)} % / ${fmt(b.il_pct,3)} %</b></div>
    <div class="tr"><span>DD net / wallet</span><b>${fmt(b.net_drawdown_pct,2)} % / ${fmt(b.drawdown_pct,2)} %</b></div>
    <div class="tr"><span>Range</span><b>${rangeText(b)}</b></div>
    <div class="tr"><span>Action</span><b>${actionShort(dec)}${dec.open_failed?' · échec':''}</b></div>
    <div class="tr"><span>Wallet libre</span><b>${fmt(dec.wallet_sol,3)} SOL · ${fmt(dec.wallet_token,0)} token</b></div>
    <div class="tr"><span>Position</span><b>${fmt(dec.position_value,2)} SOL</b></div>`;
  const wr=chart.wrap.getBoundingClientRect();let left=e.clientX-wr.left+14,top=e.clientY-wr.top+14;
  if(left+280>chart.w)left=Math.max(4,left-290);if(top+200>chart.h)top=Math.max(4,top-210);
  chart.tooltip.style.left=left+'px';chart.tooltip.style.top=top+'px';chart.tooltip.style.display='block';
}
/* ------------------------------ animation ------------------------------ */
function fetchEpisode(url){
  if(S.loading)return;
  S.loading=true;
  if(S.timer){clearInterval(S.timer);S.timer=null;}
  $('progress-pill').textContent='chargement…';
  $('action').textContent='chargement d’un épisode…';
  $('final').textContent='—';
  fetch(url,{cache:'no-store'})
    .then(async r=>{const d=await r.json();if(!r.ok||d.error)throw new Error(d.error||('HTTP '+r.status));return d;})
    .then(d=>{
      S.data=d;S.visible=1;S.loading=false;S.playing=true;
      $('split-badge').textContent=d.split;
      renderMeta();renderPanel();renderLog();draw();start();
    })
    .catch(e=>{
      S.loading=false;S.playing=false;
      $('action').textContent='erreur de chargement : '+e.message;
      $('final').textContent='réessaie avec Random test ou Random train.';
      $('progress-pill').textContent='erreur';
    });
}
function load(split){fetchEpisode(`/api/random?split=${encodeURIComponent(split)}`);}
function loadIndex(index){fetchEpisode(`/api/infer?index=${encodeURIComponent(index)}`);}
function start(){
  if(S.timer)clearInterval(S.timer);
  if(!S.data)return;
  S.playing=true;$('btn-play').textContent='Pause';
  S.timer=setInterval(()=>{
    if(!S.playing||!S.data)return;
    const n=S.data.pnl_series.length;
    if(S.visible<n){
      S.visible++;draw();renderPanel();renderLog();
      if(S.visible>=n){pause();renderPanel();}
    }else pause();
  },S.speed);
}
function pause(){S.playing=false;$('btn-play').textContent='Play';}
function toggle(){if(S.playing)pause();else start();}
function restart(){if(!S.data)return;S.visible=1;renderPanel();renderLog();draw();start();}
$('btn-random-test').onclick=()=>load('test');
$('btn-random-train').onclick=()=>load('train');
$('btn-play').onclick=toggle;
$('btn-restart').onclick=restart;
$('speed').onchange=e=>{S.speed=Number(e.target.value);if(S.playing)start();};
document.addEventListener('keydown',e=>{
  if(e.target&&/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();toggle();}
  else if(e.key==='r'||e.key==='R'){restart();}
  else if(e.key==='t'||e.key==='T'){load('test');}
  else if(e.key==='y'||e.key==='Y'){load('train');}
});
initChart();
const bootParams=new URLSearchParams(location.search);
if(bootParams.has('index'))loadIndex(Number(bootParams.get('index')));
else load(bootParams.get('split')||'test');
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "MeteoraInference/1.0"
    engine: InferenceEngine

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code: int, payload: dict) -> None:
        self._send(
            code,
            json.dumps(payload, allow_nan=False).encode(),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:  # noqa: N802
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/random":
            split = (query.get("split", ["test"])[0] or "test").lower()
            if split not in ("test", "train", "val"):
                split = "test"
            try:
                payload = self.engine.safe_random_episode(split)
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._json(200, payload)
            return
        if parsed.path == "/api/infer":
            try:
                index = int(query.get("index", ["0"])[0])
                if not 0 <= index < len(self.engine.episodes):
                    raise ValueError(f"index hors bornes: {index}")
                payload = self.engine.build_episode(index)
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._json(200, payload)
            return
        if parsed.path == "/api/status":
            self._json(
                200,
                {
                    "device": str(self.engine.device),
                    "params": self.engine.params,
                    "features": self.engine.n_features,
                    "episodes": len(self.engine.episodes),
                    "test_episodes": len(self.engine.test_indices),
                    "val_episodes": len(self.engine.val_indices),
                    "train_episodes": len(self.engine.train_indices),
                    "checkpoint": self.engine.checkpoint,
                    "label": self.engine.label,
                    "decisions": self.engine.decisions,
                    "minutes_per_decision": self.engine.minutes_per_decision,
                    "auto_width": self.engine.auto_width,
                    "sol_price": SOL_PRICE,
                    "bars_file": str(self.engine.dataset.bars_file),
                    "bars_per_episode": 288,
                },
            )
            return
        if parsed.path in ("/", "/index.html"):
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
            return
        if parsed.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--model", type=pathlib.Path, default=MODEL_FILE)
    parser.add_argument("--bars-file", type=pathlib.Path, default=BARS_FILE)
    parser.add_argument("--index-file", type=pathlib.Path, default=INDEX_FILE)
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu (defaut), cuda, ou auto",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="nom affiche du modele (defaut: nom du checkpoint)",
    )
    parser.add_argument("--decisions", type=int, default=24)
    parser.add_argument("--minutes-per-decision", type=int, default=60)
    parser.add_argument("--auto-width", action="store_true")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = InferenceEngine(
        args.model, args.bars_file, args.index_file, device=device, label=args.label,
        decisions=args.decisions, minutes_per_decision=args.minutes_per_decision,
        auto_width=args.auto_width,
    )
    Handler.engine = engine
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(
        f"inference dashboard on http://{args.host}:{args.port} "
        f"model={args.model} device={engine.device} test={len(engine.test_indices)}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
