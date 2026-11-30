#!/usr/bin/env python3
"""Signal live Meteora 2026 (paper) : top pools SOL, selecteur 5m, sortie JSON.

Le modele (ensemble selector) est charge depuis models/selector_ensemble_5m.pt.
Aucune transaction, aucune cle privee. Boucle 1 h par defaut.
"""
from __future__ import annotations
import argparse, datetime, json, math, pathlib, sys, time, urllib.request
import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOL = "So11111111111111111111111111111111111111112"
POOLS_API = "https://dlmm.datapi.meteora.ag/pools"
GECKO = "https://api.geckoterminal.com/api/v2/networks/solana/pools/{pool}/ohlcv/hour?aggregate=1&limit=48&currency=token"


class Selector(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.1),
        )
        self.net_head = nn.Linear(64, 1)
        self.target_head = nn.Linear(64, 1)
        self.danger_head = nn.Linear(64, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.net_head(h).squeeze(-1), self.target_head(h).squeeze(-1), self.danger_head(h).squeeze(-1)


def clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def http_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def fetch_pools(cache: pathlib.Path, pages: int = 5) -> list[dict]:
    if cache.exists():
        return json.loads(cache.read_text())
    out = []
    for page in range(1, pages + 1):
        d = http_json(f"{POOLS_API}?page_size=1000&page={page}")
        out += d.get("data", [])
        time.sleep(1.0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def num(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def vol24(x):
    v = x.get("volume") or {}
    return num(v.get("24h")) if isinstance(v, dict) else 0.0


def fee24(x):
    v = x.get("fees") or {}
    return num(v.get("24h")) if isinstance(v, dict) else 0.0


def fetch_bars(pool: str, retries: int = 6) -> list[list[float]]:
    for attempt in range(retries):
        try:
            d = http_json(GECKO.format(pool=pool))
            return d.get("data", {}).get("attributes", {}).get("ohlcv_list", [])
        except Exception as e:
            print("bar retry", pool[:8], attempt, e, flush=True)
            time.sleep(30)
    return []


def features(x: dict, bars: list[list[float]], sol_usd: float, hour: int) -> list[float]:
    arr = np.asarray(bars, dtype=float)
    _, o, h, l, c, _ = arr.T
    rets = np.diff(np.log(np.maximum(c, 1e-18)))
    ret = float((c[-1] / max(c[0], 1e-18) - 1) * 100)
    volp = float(np.std(rets) * 100) if len(rets) else 0.0
    rng = float((h.max() - l.min()) / max(c[0], 1e-18) * 100)
    cfg = x.get("pool_config") or {}
    volume_sol = vol24(x) / sol_usd
    fees_sol = fee24(x) / sol_usd
    tvl_sol = max(1000.0, num(x.get("tvl")) / sol_usd)
    swaps = max(1.0, volume_sol / 200.0)
    avg = volume_sol / swaps
    turnover = volume_sol / tvl_sol
    fee_yield = fees_sol / tvl_sol * 100
    return [
        clip(ret, -100, 100), clip(volp, 0, 20), clip(rng, 0, 500),
        math.log1p(max(volume_sol, 0)), math.log1p(max(turnover, 0)),
        math.log1p(max(fee_yield, 0)), math.log1p(max(swaps, 0)),
        math.log1p(max(avg, 0)), clip(abs(ret), 0, 100), 0.0,
        math.log1p(max(tvl_sol, 0)), float(cfg.get("bin_step", 20)) / 100,
        math.sin(hour / 24 * 2 * math.pi), math.cos(hour / 24 * 2 * math.pi), 1.0,
        clip(math.log10(max(c[-1], 1e-18)), -8, 2),
        clip(math.log10(max(c[-1], 1e-18)), -8, 2),
        math.log1p(max(fees_sol, 0)),
    ]


def run_once(args) -> dict:
    pools = fetch_pools(args.pools_cache)
    xs = [
        x for x in pools
        if (x.get("token_y") or {}).get("address") == SOL
        and num(x.get("tvl")) >= args.min_tvl
        and vol24(x) >= args.min_vol
    ]
    for x in xs:
        x["_fee_tvl"] = fee24(x) / max(num(x.get("tvl")), 1e-9)
    xs = sorted(xs, key=lambda x: x["_fee_tvl"], reverse=True)[: args.scan]
    ck = torch.load(args.selector, map_location="cpu", weights_only=False)
    members = ck["members"]
    rows = []
    for x in xs:
        bars = fetch_bars(x["address"])
        if len(bars) < 24:
            print("skip", x.get("name"), len(bars), flush=True)
            continue
        # prix SOL/USD approximatif : le volume API est en USD, on convertit
        sol_usd = 70.6
        hour = datetime.datetime.now(datetime.timezone.utc).hour
        f = features(x, bars, sol_usd, hour)
        scores = []
        for m in members:
            model = Selector(len(f))
            model.load_state_dict(m["model"])
            model.eval()
            z = np.clip((np.asarray(f, dtype=np.float32) - m["x_mean"]) / m["x_std"], -10, 10)
            with torch.no_grad():
                a, b, c = model(torch.from_numpy(z[None]))
            scores.append(float(a.item() + 0.5 * (torch.sigmoid(b).item() - torch.sigmoid(c).item())))
        cfg = x.get("pool_config") or {}
        rows.append({
            "address": x["address"], "name": x.get("name"),
            "bin_step": cfg.get("bin_step"), "base_fee_pct": cfg.get("base_fee_pct"),
            "tvl": num(x.get("tvl")), "volume_24h": vol24(x), "fees_24h": fee24(x),
            "fee_tvl_pct": x["_fee_tvl"] * 100, "score": float(np.mean(scores)),
            "last_price": float(np.asarray(bars, dtype=float)[-1][4]),
        })
        print(x.get("name"), x["address"], "score", round(rows[-1]["score"], 4), flush=True)
        time.sleep(30)
    rows.sort(key=lambda r: r["score"], reverse=True)
    signal = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": "paper_signal", "capital_usd": args.capital,
        "frequency": "1h", "range_pct": args.width, "size_usd": args.size,
        "tp_sl": args.tp_sl, "top": rows[:5], "chosen": rows[0] if rows else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(signal, indent=1))
    print(json.dumps(signal, indent=1), flush=True)
    return signal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selector", type=pathlib.Path, default=ROOT / "models" / "selector_ensemble_5m.pt")
    ap.add_argument("--pools-cache", type=pathlib.Path, default=pathlib.Path("/opt/meteora/state/pools.json"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/opt/meteora/state/signal.json"))
    ap.add_argument("--scan", type=int, default=10)
    ap.add_argument("--min-tvl", type=float, default=30000)
    ap.add_argument("--min-vol", type=float, default=100000)
    ap.add_argument("--capital", type=float, default=50)
    ap.add_argument("--size", type=float, default=40)
    ap.add_argument("--width", type=float, default=35)
    ap.add_argument("--tp-sl", default="no TP; SL 5% wallet (requested) / 0.5% recommended")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=3600)
    args = ap.parse_args()
    torch.set_num_threads(2)
    while True:
        try:
            run_once(args)
        except Exception as e:
            print("run error", type(e).__name__, e, flush=True)
        if not args.loop:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
