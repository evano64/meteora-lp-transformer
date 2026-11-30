#!/usr/bin/env python3
"""Genere la page portefeuille du selecteur cross-pool (top-K / TP2-SL0.5)."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
ENSEMBLE = ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt"
FEATURES_LABELS = ROOT / "runs" / "eval" / "ppo_no_partial_all.json"
ACTUAL_LABELS = ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"
OUT_JSON = ROOT / "runs" / "best_fee_corrected" / "portfolio_days.json"
OUT_HTML = ROOT / "runs" / "best_fee_corrected" / "portfolio.html"
TP, SL = 2.0, -0.5
COST_PER_REPOSITION = 0.01  # % du capital par reposition (1 bp)
MIN_FEE_LOG = 0.0  # exclut les pools sans fees sur l'episode precedent (feats[5] = log1p fee_yield)
ALLOCATION = "score_vol"  # "equal" ou "score_vol"
FLOOR = 0.05  # poids minimum par pool
CAP = 0.50  # poids maximum par pool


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


def constrain_weights(w: np.ndarray, floor: float, cap: float) -> np.ndarray:
    """Poids avec floor/cap, redistribution iterative. Peut laisser du cash si infaisable."""
    w = np.asarray(w, dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(w), dtype=float)
    w = w / w.sum()
    for _ in range(100):
        w = np.maximum(w, floor)
        w = w / w.sum()
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
        w = w / w.sum()
    return w


def portfolio_weights(cand: list[dict], allocation: str, floor: float, cap: float) -> np.ndarray:
    if allocation == "equal" or len(cand) == 0:
        return np.ones(len(cand), dtype=float) / max(1, len(cand))
    score = np.asarray([max(float(r["score"]), 0.0) for r in cand], dtype=float)
    vol = np.asarray([max(float(r["feats"][1]), 1e-3) for r in cand], dtype=float)
    raw = score / vol
    if raw.sum() <= 0:
        raw = np.ones(len(cand), dtype=float)
    return constrain_weights(raw, floor, cap)


def bars_stats(bars):
    closes = np.asarray([float(b["close"]) for b in bars])
    highs = np.asarray([float(b["high"]) for b in bars])
    lows = np.asarray([float(b["low"]) for b in bars])
    rets = np.diff(np.log(np.maximum(closes, 1e-18)))
    vol = float(np.std(rets) * 100) if len(rets) else 0.0
    volume = float(sum(float(b["volume_sol"]) for b in bars))
    swaps = float(sum(float(b["swaps"]) for b in bars))
    fees = float(sum(float(b["fees_sol"]) for b in bars))
    return {
        "return_pct": float((closes[-1] / max(closes[0], 1e-18) - 1) * 100),
        "vol_pct": vol,
        "range_pct": float((highs.max() - lows.min()) / max(closes[0], 1e-18) * 100),
        "volume_sol": volume, "swaps": swaps, "fees_sol": fees,
        "drift_pct": float(abs(closes[-1] / max(closes[0], 1e-18) - 1) * 100),
        "close": float(closes[-1]),
    }


def build_features(dataset, labels):
    episodes = dataset.episodes
    by_pool = {}
    for i, ep in enumerate(episodes):
        by_pool.setdefault(str(ep["pool"]), []).append((int(ep["start"]), i))
    for p in by_pool:
        by_pool[p].sort()
    starts = {p: [x[0] for x in v] for p, v in by_pool.items()}
    rows = []
    for key, label in labels.items():
        if label.get("skipped"):
            continue
        idx = int(key); ep = episodes[idx]; pool = str(ep["pool"]); start = int(ep["start"])
        items = by_pool.get(pool, []); pos = bisect.bisect_left(starts.get(pool, []), start)
        prev_idx = items[pos - 1][1] if pos > 0 else None
        bars, meta = dataset.read_episode(idx)
        ts = int(label.get("timestamp") or 0)
        if ts <= 0:
            ts = int(bars[0].get("timestamp") or 0)
        current_open = float(bars[0]["open"])
        tvl_sol = max(1000.0, float(meta.get("tvl") or 0.0) / 71.9)
        if prev_idx is not None:
            pb, pm = dataset.read_episode(prev_idx); ps = bars_stats(pb)
            ptvl = max(1000.0, float(pm.get("tvl") or 0.0) / 71.9)
            gap = (current_open / max(ps["close"], 1e-18) - 1) * 100; has = 1.0
        else:
            ps = {"return_pct": 0, "vol_pct": 0, "range_pct": 0, "volume_sol": 0, "swaps": 0,
                  "fees_sol": 0, "drift_pct": 0, "close": current_open}
            ptvl = tvl_sol; gap = 0; has = 0.0
        turnover = ps["volume_sol"] / max(ptvl, 1e-9); fee_yield = ps["fees_sol"] / max(ptvl, 1e-9) * 100
        avg_trade = ps["volume_sol"] / max(ps["swaps"], 1.0)
        hour = (ts % 86400) / 3600
        feats = [
            clip(ps["return_pct"], -100, 100), clip(ps["vol_pct"], 0, 20),
            clip(ps["range_pct"], 0, 500), math.log1p(max(ps["volume_sol"], 0)),
            math.log1p(max(turnover, 0)), math.log1p(max(fee_yield, 0)),
            math.log1p(max(ps["swaps"], 0)), math.log1p(max(avg_trade, 0)),
            clip(ps["drift_pct"], 0, 100), clip(gap, -50, 50),
            math.log1p(max(tvl_sol, 0)), float(meta.get("bin_step", 20)) / 100,
            math.sin(hour / 24 * 2 * math.pi), math.cos(hour / 24 * 2 * math.pi), has,
            clip(math.log10(max(ps["close"], 1e-18)), -8, 2),
            clip(math.log10(max(current_open, 1e-18)), -8, 2),
            math.log1p(max(ps["fees_sol"], 0)),
        ]
        rows.append({"index": idx, "pool": pool, "name": str(meta.get("name") or ep.get("name") or pool[:8]),
                     "timestamp": ts, "feats": feats})
    return np.asarray([r["feats"] for r in rows], dtype=np.float32), rows


def summarize(vals):
    a = np.asarray(vals, float); s = np.sort(a); k = max(1, int(math.ceil(.05 * len(a))))
    # Inclut le capital initial (1.0) dans le peak : sinon une perte au
    # premier jour n'est pas comptee dans le drawdown.
    eq = np.concatenate(([1.0], np.cumprod(1 + a / 100)))
    peak = np.maximum.accumulate(eq)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "pct_1_2": float(((a >= 1) & (a <= 2)).mean() * 100),
            "pct_0_3": float(((a >= 0) & (a <= 3)).mean() * 100),
            "pct_positive": float((a > 0).mean() * 100), "cvar_5": float(s[:k].mean()),
            "multiple": float(eq[-1]) if len(eq) else 1,
            "max_dd": float(np.max((peak - eq) / peak) * 100) if len(eq) else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--allocation", choices=("equal", "score_vol"), default=ALLOCATION)
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--out-json", type=pathlib.Path, default=OUT_JSON)
    ap.add_argument("--out-html", type=pathlib.Path, default=OUT_HTML)
    args = ap.parse_args()
    torch.set_num_threads(1)
    ds = RealBarsDataset(BARS, INDEX)
    labels = json.load(open(FEATURES_LABELS))["per_episode"]["PPO no-partial"]
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in json.load(open(ACTUAL_LABELS))["rows"]}
    print("features...", flush=True)
    X, rows = build_features(ds, labels)
    ck = torch.load(ENSEMBLE, map_location="cpu", weights_only=False)
    pn_all, pt_all, pd_all = [], [], []
    for m in ck["members"]:
        model = Selector(X.shape[1]); model.load_state_dict(m["model"]); model.eval()
        Xs = np.clip((X - m["x_mean"]) / m["x_std"], -10, 10)
        with torch.no_grad():
            pn, pt, pd = model(torch.from_numpy(Xs.astype(np.float32)))
        pn_all.append(pn.numpy()); pt_all.append(torch.sigmoid(pt).numpy()); pd_all.append(torch.sigmoid(pd).numpy())
    pn = np.mean(pn_all, 0); pt = np.mean(pt_all, 0); pd = np.mean(pd_all, 0)
    for r, a, b, c in zip(rows, pn, pt, pd):
        r["pred_net"] = float(a); r["p_target"] = float(b); r["p_danger"] = float(c)
        r["score"] = float(a + 0.5 * (b - c))
        gross, reps = actuals.get(r["index"], (0.0, 0))
        r["actual_gross"] = float(gross)
        r["repositions"] = int(reps)
        r["actual"] = float(gross) - COST_PER_REPOSITION * int(reps)
        r["clipped"] = clip(r["actual"], SL, TP)
    by = {}
    for r in rows:
        by.setdefault(r["timestamp"] // 86400, []).append(r)
    days = []
    equity = 1.0
    prev = set()
    for d in sorted(by):
        eligible = [r for r in by[d] if float(r["feats"][5]) > MIN_FEE_LOG]
        if not eligible:
            eligible = by[d]
        cand = sorted(eligible, key=lambda r: r["score"], reverse=True)[: args.top_k]
        w = portfolio_weights(cand, args.allocation, args.floor, args.cap)
        names = {r["name"] for r in cand}
        raw = float(np.sum(w * np.asarray([r["actual"] for r in cand], dtype=float)))
        clipped = float(np.sum(w * np.asarray([r["clipped"] for r in cand], dtype=float)))
        equity *= 1 + clipped / 100
        days.append({
            "day": d,
            "date": __import__("datetime").datetime.utcfromtimestamp(d * 86400).strftime("%Y-%m-%d"),
            "raw": raw, "clipped": clipped, "equity": (equity - 1) * 100,
            "weights_sum": float(w.sum()),
            "entered": sorted(names - prev), "exited": sorted(prev - names),
            "pools": [{"name": r["name"], "pool": r["pool"], "score": r["score"],
                       "pred_net": r["pred_net"], "p_target": r["p_target"],
                       "p_danger": r["p_danger"], "actual": r["actual"],
                       "clipped": r["clipped"], "weight": float(wi)}
                      for r, wi in zip(cand, w)],
        })
        prev = names
    summary = summarize([x["clipped"] for x in days])
    payload = {"top_k": args.top_k, "tp": TP, "sl": SL, "cost_per_reposition": COST_PER_REPOSITION,
               "min_fee_log": MIN_FEE_LOG, "allocation": args.allocation,
               "floor": args.floor, "cap": args.cap, "summary": summary, "days": days}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=1))
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    args.out_html.write_text(html)
    print(json.dumps(summary, indent=1), flush=True)
    print(f"ecrit {args.out_json} et {args.out_html}", flush=True)
    return 0


HTML_TEMPLATE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Selecteur cross-pool — top-5 TP2/SL-0.5</title>
<style>
:root{--bg:#0b1020;--panel:#131b31;--panel2:#18223d;--line:#263252;--text:#e8edf7;--muted:#8d9ab5;--green:#38d39f;--red:#ff6b81;--cyan:#5cc8ff;--amber:#ffc857}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,system-ui,Segoe UI,Roboto,sans-serif}
header{padding:22px 26px 10px;border-bottom:1px solid var(--line)}h1{margin:0;font-size:22px;letter-spacing:.2px}
.sub{color:var(--muted);margin-top:6px}.wrap{padding:20px 26px 40px;max-width:1500px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0 20px}
.card{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.card .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.7px}.card .v{font-size:22px;font-weight:700;margin-top:4px}
.pos{color:var(--green)}.neg{color:var(--red)}.cy{color:var(--cyan)}
.chartbox{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px;margin-bottom:18px}
svg{width:100%;height:240px;display:block}.grid{stroke:#22304f;stroke-width:1}.axis{fill:var(--muted);font-size:11px}
.tablebox{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:auto}
table{width:100%;border-collapse:collapse;min-width:900px}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.6px;background:#0f1730;position:sticky;top:0}
tr:hover td{background:#16203a}.badge{display:inline-block;padding:2px 7px;border-radius:999px;background:#1b2947;border:1px solid #2b3b61;margin:2px 3px 2px 0;font-size:12px;white-space:nowrap}
.badge b{font-weight:600}.delta{color:var(--muted);font-size:11px}.legend{color:var(--muted);font-size:12px;margin:8px 2px 0}
@media(max-width:700px){.wrap{padding:14px}.cards{grid-template-columns:1fr 1fr}}
</style></head><body>
<header><h1 id="title">Selecteur cross-pool v2 — top-5</h1>
<div class="sub" id="sub">TP +2 % / SL −0,5 % · exécution 5 min · net 1 bp · filtre fees>0 · ensemble 5-fold</div></header>
<div class="wrap">
<div class="cards" id="cards"></div>
<div class="chartbox"><svg id="chart" viewBox="0 0 1000 240" preserveAspectRatio="none"></svg><div class="legend">Equity cumulée (TP2/SL−0,5), base 100.</div></div>
<div class="tablebox"><table><thead><tr><th>Date</th><th>Top-5</th><th>Brut</th><th>TP/SL</th><th>Equity</th><th>Mouvements</th></tr></thead><tbody id="rows"></tbody></table></div>
</div>
<script>
const DATA=__DATA__;const S=DATA.summary;
const fmt=(x,d=2)=>(x>=0?'+':'')+Number(x).toFixed(d)+' %';
const cls=x=>x>0?'pos':(x<0?'neg':'');
const alloc=DATA.allocation==='score_vol'?'score/vol':'equal';
document.getElementById('title').textContent=`Selecteur cross-pool v2 — top-${DATA.top_k} ${alloc}`;
document.getElementById('sub').textContent=`TP +2 % / SL −0,5 % · exécution 5 min · net 1 bp · filtre fees>0 · ${DATA.allocation==='score_vol'?`floor ${(DATA.floor*100).toFixed(0)} % / cap ${(DATA.cap*100).toFixed(0)} %`:'equal-weight'}`;
function card(k,v,c=''){return `<div class="card"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`}
document.getElementById('cards').innerHTML=[
 card('Jours',S.n,''),card('Moyenne / jour',fmt(S.mean),cls(S.mean)),card('Médiane / jour',fmt(S.median),cls(S.median)),
 card('Jours 1-2 %',S.pct_1_2.toFixed(1)+' %','cy'),card('Jours 0-3 %',S.pct_0_3.toFixed(1)+' %','cy'),
 card('Jours positifs',S.pct_positive.toFixed(1)+' %','pos'),card('CVaR 5 %',fmt(S.cvar_5),'neg'),
 card('Max DD',S.max_dd.toFixed(2)+' %','neg'),card('Multiple',S.multiple.toFixed(2)+'x','pos')].join('');
const rows=document.getElementById('rows');
for(const d of DATA.days){
 const badges=d.pools.map(p=>`<span class="badge"><b>${p.name}</b>${p.weight!=null?` <span class="delta">${(p.weight*100).toFixed(0)}%</span>`:''} <span class="${cls(p.actual)}">${fmt(p.actual,1)}</span></span>`).join('');
 const moves=`<span class="delta">+${d.entered.length} entrées · −${d.exited.length} sorties</span>`;
 rows.insertAdjacentHTML('beforeend',`<tr><td>${d.date}</td><td>${badges}</td><td class="${cls(d.raw)}">${fmt(d.raw,2)}</td><td class="${cls(d.clipped)}">${fmt(d.clipped,2)}</td><td class="${cls(d.equity)}">${d.equity.toFixed(1)} %</td><td>${moves}</td></tr>`);
}
const svg=document.getElementById('chart');const W=1000,H=240,pad=28;
const eq=DATA.days.map(d=>100*(1+d.equity/100));const min=Math.min(...eq),max=Math.max(...eq);
const x=i=>pad+(W-2*pad)*i/Math.max(1,eq.length-1);
const y=v=>pad+(H-2*pad)*(1-(v-min)/Math.max(1e-9,max-min));
let g='';for(let k=0;k<=4;k++){const yy=pad+(H-2*pad)*k/4;const val=max-(max-min)*k/4;g+=`<line class="grid" x1="${pad}" y1="${yy}" x2="${W-pad}" y2="${yy}"/><text class="axis" x="2" y="${yy+4}">${val.toFixed(0)}</text>`}
let path='';eq.forEach((v,i)=>{path+=(i?'L':'M')+x(i).toFixed(1)+','+y(v).toFixed(1)});
const area=path+`L${x(eq.length-1)},${H-pad}L${x(0)},${H-pad}Z`;
svg.innerHTML=g+`<path d="${area}" fill="rgba(92,200,255,.10)"/><path d="${path}" fill="none" stroke="#5cc8ff" stroke-width="2.2"/>`;
</script></body></html>"""

if __name__ == "__main__":
    raise SystemExit(main())
