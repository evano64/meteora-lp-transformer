"""Dashboard local pour suivre un entrainement LP Transformer.

Lecture seule de runs/<nom>/log.jsonl et status.json (ecrits par meteora_lp/ppo.py).
Lancement :
    python scripts/dashboard.py --run runs/lp_v5 --port 8000
Puis ouvrir http://127.0.0.1:8000 (ou http://<ip-machine>:8000).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from flask import Flask, jsonify, request, send_from_directory

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

app = Flask(__name__)


def run_dir(name: str) -> pathlib.Path:
    candidate = (RUNS / name).resolve()
    if RUNS.resolve() not in candidate.parents and candidate != RUNS.resolve():
        raise ValueError("run hors de runs/")
    return candidate


def read_log(path: pathlib.Path, limit: int = 2000) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records[-limit:]


def read_status(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def list_runs() -> list[dict]:
    runs = []
    if not RUNS.exists():
        return runs
    for directory in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if not directory.is_dir():
            continue
        log = directory / "log.jsonl"
        if not log.exists():
            continue
        status = read_status(directory / "status.json")
        config = {}
        config_path = directory / "config.json"
        if config_path.exists():
            try:
                config = json.loads(config_path.read_text())
            except json.JSONDecodeError:
                config = {}
        runs.append(
            {
                "name": directory.name,
                "mtime": log.stat().st_mtime,
                "iterations": status.get("iterations") or config.get("train", {}).get("iterations"),
                "d_model": config.get("train", {}).get("d_model"),
                "n_layers": config.get("train", {}).get("n_layers"),
                "running": status.get("running"),
                "updated_at": status.get("updated_at"),
            }
        )
    return runs


@app.route("/")
def index():
    return INDEX_HTML


@app.route("/api/runs")
def api_runs():
    return jsonify({"runs": list_runs()})


@app.route("/api/dataset")
def api_dataset():
    directory = RUNS / "general_dataset"
    status = read_status(directory / "status.json")
    manifest_path = directory / "manifest.json"
    counts = {"collected": status.get("collected"), "selected": status.get("selected"), "splits": status.get("splits", {})}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            tokens = manifest.get("tokens", [])
            counts["selected"] = len(tokens)
            counts["collected"] = sum(1 for token in tokens if token.get("file") and (directory / token["file"]).exists())
        except json.JSONDecodeError:
            pass
    return jsonify({"status": status, "counts": counts, "now": time.time()})


@app.route("/api/log")
def api_log():
    name = request.args.get("run", "lp_v4")
    limit = min(int(request.args.get("limit", 2000)), 10_000)
    directory = run_dir(name)
    records = read_log(directory / "log.jsonl", limit)
    status = read_status(directory / "status.json")
    config = {}
    config_path = directory / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text())
        except json.JSONDecodeError:
            config = {}
    stale = False
    if status.get("running") and status.get("updated_at"):
        stale = time.time() - float(status["updated_at"]) > 90
    return jsonify(
        {
            "run": name,
            "records": records,
            "status": status,
            "config": config,
            "stale": stale,
            "now": time.time(),
        }
    )


INDEX_HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LP Transformer — Training Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root { --bg:#0b1020; --panel:#131a2e; --panel2:#0f1628; --text:#e7ecf7; --muted:#8b97b2; --line:#26314d; --green:#35d49a; --red:#ff6b7a; --blue:#6ea8ff; --yellow:#f7c948; }
* { box-sizing: border-box; }
body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); }
header { padding:18px 22px; border-bottom:1px solid var(--line); display:flex; gap:18px; align-items:center; flex-wrap:wrap; }
h1 { font-size:18px; margin:0; letter-spacing:.2px; }
select, button { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }
button { cursor:pointer; }
button:hover { border-color:var(--blue); }
.badge { font-size:12px; padding:4px 8px; border-radius:999px; border:1px solid var(--line); color:var(--muted); }
.badge.run { color:var(--green); border-color:#1f6b52; background:#0c2a22; }
.badge.stale { color:var(--yellow); border-color:#6b5a1f; background:#2a240c; }
.badge.done { color:var(--blue); border-color:#274b7a; background:#0c1a2a; }
main { padding:18px 22px 40px; max-width:1500px; margin:0 auto; }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin-bottom:16px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
.card .label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.6px; }
.card .value { font-size:22px; margin-top:6px; font-variant-numeric:tabular-nums; }
.card .sub { color:var(--muted); font-size:11px; margin-top:4px; }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
@media (max-width:1000px) { .grid { grid-template-columns:1fr; } }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
.panel h2 { font-size:13px; margin:0 0 8px; color:var(--muted); font-weight:600; letter-spacing:.3px; text-transform:uppercase; }
.chart { height:240px; }
table { width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }
th, td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:right; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--muted); font-weight:500; position:sticky; top:0; background:var(--panel); }
.scroll { max-height:280px; overflow:auto; }
footer { color:var(--muted); font-size:12px; padding:0 22px 30px; max-width:1500px; margin:0 auto; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.green { color:var(--green); } .red { color:var(--red); } .muted { color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>LP Transformer · Training Monitor</h1>
  <select id="run"></select>
  <span id="state" class="badge">—</span>
  <button id="pause">Pause</button>
  <span id="updated" class="muted" style="font-size:12px"></span>
</header>
<main>
  <div class="cards">
    <div class="card"><div class="label">Dataset général</div><div class="value" id="ds_progress">—</div><div class="sub" id="ds_current">—</div></div>
    <div class="card"><div class="label">Itération</div><div class="value" id="iteration">—</div><div class="sub" id="iteration_sub">—</div></div>
    <div class="card"><div class="label">Hedged return</div><div class="value" id="hedged">—</div><div class="sub">moyenne épisode</div></div>
    <div class="card"><div class="label">PnL médian</div><div class="value" id="pnl_med">—</div><div class="sub">réel vs HODL</div></div>
    <div class="card"><div class="label">PnL moyen</div><div class="value" id="pnl_mean">—</div><div class="sub">réel vs HODL</div></div>
    <div class="card"><div class="label">Entropie</div><div class="value" id="entropy">—</div><div class="sub">exploration</div></div>
    <div class="card"><div class="label">Repos / épisode</div><div class="value" id="repos">—</div><div class="sub">moyenne</div></div>
    <div class="card"><div class="label">Temps / itération</div><div class="value" id="seconds">—</div><div class="sub" id="eta">ETA —</div></div>
    <div class="card"><div class="label">Modèle</div><div class="value" id="params">—</div><div class="sub" id="device">—</div></div>
  </div>
  <div class="grid">
    <div class="panel"><h2>Performance</h2><div class="chart"><canvas id="chart_perf"></canvas></div></div>
    <div class="panel"><h2>Pertes & exploration</h2><div class="chart"><canvas id="chart_loss"></canvas></div></div>
    <div class="panel"><h2>Activité</h2><div class="chart"><canvas id="chart_activity"></canvas></div></div>
    <div class="panel"><h2>Dernières itérations</h2><div class="scroll"><table id="table"><thead><tr><th>iter</th><th>hedged</th><th>pnl med</th><th>pnl mean</th><th>entropy</th><th>repos</th><th>sec</th></tr></thead><tbody></tbody></table></div></div>
    <div class="panel"><h2>Par token (dernière itération)</h2><div class="scroll"><table id="token_table"><thead><tr><th>token</th><th>n</th><th>PnL moyen</th><th>PnL médian</th></tr></thead><tbody></tbody></table></div></div>
  </div>
</main>
<footer id="footer" class="mono">—</footer>
<script>
let paused = false;
let selected = null;
let charts = {};
const $ = (id) => document.getElementById(id);
const fmt = (v, d=2) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const signed = (v, d=1) => { if (v === null || v === undefined) return "—"; const n=Number(v); return (n>=0?"+":"") + n.toFixed(d); };

async function loadDataset() {
  try {
    const res = await fetch("/api/dataset");
    const data = await res.json();
    const counts = data.counts || {};
    const status = data.status || {};
    const collected = counts.collected ?? status.collected ?? 0;
    const selected = counts.selected ?? status.selected ?? 0;
    $("ds_progress").textContent = `${collected} / ${selected}`;
    const running = status.running;
    const current = status.current ? `en cours: ${status.current}` : (running ? "en cours" : "terminé");
    const splits = counts.splits && Object.keys(counts.splits).length ? " · " + Object.entries(counts.splits).map(([k,v]) => `${k} ${v}`).join(" / ") : "";
    $("ds_current").textContent = current + splits;
  } catch (e) { /* ignore */ }
}

function badge(text, cls) { const el=$("state"); el.textContent=text; el.className="badge "+(cls||""); }

async function loadRuns() {
  const res = await fetch("/api/runs");
  const data = await res.json();
  const select = $("run");
  const current = selected || select.value;
  select.innerHTML = "";
  for (const run of data.runs) {
    const option = document.createElement("option");
    option.value = run.name;
    option.textContent = run.name + (run.iterations ? ` · ${run.iterations} it.` : "");
    select.appendChild(option);
  }
  if (current && data.runs.some(r => r.name === current)) select.value = current;
  else if (data.runs.length) select.value = data.runs[0].name;
  selected = select.value;
}

function lineChart(id, labels, datasets, yTitle) {
  if (!window.Chart) return;
  const ctx = $(id);
  if (!ctx) return;
  if (charts[id]) { charts[id].data.labels = labels; charts[id].data.datasets = datasets; charts[id].update("none"); return; }
  charts[id] = new Chart(ctx, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#8b97b2", boxWidth: 12, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#8b97b2", maxTicksLimit: 8, font: { size: 10 } }, grid: { color: "rgba(38,49,77,.5)" } },
        y: { ticks: { color: "#8b97b2", font: { size: 10 } }, grid: { color: "rgba(38,49,77,.5)" }, title: { display: !!yTitle, text: yTitle, color: "#8b97b2", font: { size: 10 } } }
      }
    }
  });
}

async function load() {
  if (paused || !selected) return;
  const res = await fetch(`/api/log?run=${encodeURIComponent(selected)}&limit=2000`);
  const data = await res.json();
  const records = data.records || [];
  const status = data.status || {};
  const config = data.config || {};
  const last = records.length ? records[records.length - 1] : {};
  const total = status.iterations || (config.train && config.train.iterations) || null;
  const iter = status.iteration || last.iteration || 0;
  $("iteration").textContent = iter || "—";
  $("iteration_sub").textContent = total ? `sur ${total}` : "";
  $("hedged").textContent = signed(last.hedged_return_mean);
  $("hedged").className = "value " + ((last.hedged_return_mean || 0) >= 0 ? "green" : "red");
  $("pnl_med").textContent = signed(last.pnl_pct_median) + " %";
  $("pnl_med").className = "value " + ((last.pnl_pct_median || 0) >= 0 ? "green" : "red");
  $("pnl_mean").textContent = signed(last.pnl_pct_mean) + " %";
  $("pnl_mean").className = "value " + ((last.pnl_pct_mean || 0) >= 0 ? "green" : "red");
  $("entropy").textContent = fmt(last.entropy, 3);
  $("repos").textContent = fmt(last.repositions_mean, 0);
  $("seconds").textContent = fmt(last.seconds, 1) + " s";
  const params = status.params || (config.train && config.train.params);
  $("params").textContent = params ? (params/1e6).toFixed(2) + " M" : "—";
  $("device").textContent = status.device || (config.train ? "—" : "—");
  if (status.eta_s !== undefined && status.eta_s !== null) {
    const s = Math.max(0, Math.round(status.eta_s));
    const h = Math.floor(s/3600), m = Math.floor((s%3600)/60);
    $("eta").textContent = `ETA ${h}h ${String(m).padStart(2,"0")}m`;
  } else if (last.seconds && total && iter) {
    const s = Math.max(0, Math.round(last.seconds * (total - iter)));
    const h = Math.floor(s/3600), m = Math.floor((s%3600)/60);
    $("eta").textContent = `ETA ${h}h ${String(m).padStart(2,"0")}m`;
  } else $("eta").textContent = "ETA —";

  if (data.stale) badge("STALLED", "stale");
  else if (status.running) badge("RUNNING", "run");
  else if (total && iter >= total) badge("TERMINÉ", "done");
  else badge("EN PAUSE / ARRÊTÉ", "stale");
  $("updated").textContent = status.updated_at ? `maj ${new Date(status.updated_at*1000).toLocaleTimeString()}` : "";

  const labels = records.map(r => r.iteration);
  lineChart("chart_perf", labels, [
    { label: "hedged", data: records.map(r => r.hedged_return_mean), borderColor: "#35d49a", backgroundColor: "rgba(53,212,154,.12)", tension: .25, pointRadius: 0, borderWidth: 2 },
    { label: "pnl médian %", data: records.map(r => r.pnl_pct_median), borderColor: "#6ea8ff", backgroundColor: "rgba(110,168,255,.10)", tension: .25, pointRadius: 0, borderWidth: 2 },
    { label: "pnl moyen %", data: records.map(r => r.pnl_pct_mean), borderColor: "#f7c948", backgroundColor: "rgba(247,201,72,.08)", tension: .25, pointRadius: 0, borderWidth: 1.5 }
  ]);
  lineChart("chart_loss", labels, [
    { label: "policy loss", data: records.map(r => r.policy_loss), borderColor: "#ff6b7a", tension: .2, pointRadius: 0, borderWidth: 1.5 },
    { label: "value loss", data: records.map(r => r.value_loss), borderColor: "#6ea8ff", tension: .2, pointRadius: 0, borderWidth: 1.5 },
    { label: "entropy", data: records.map(r => r.entropy), borderColor: "#35d49a", tension: .2, pointRadius: 0, borderWidth: 1.5 }
  ]);
  lineChart("chart_activity", labels, [
    { label: "repos / épisode", data: records.map(r => r.repositions_mean), borderColor: "#f7c948", tension: .2, pointRadius: 0, borderWidth: 1.5 },
    { label: "secondes / itération", data: records.map(r => r.seconds), borderColor: "#8b97b2", tension: .2, pointRadius: 0, borderWidth: 1.2, yAxisID: "y2" }
  ]);
  if (charts["chart_activity"]) {
    charts["chart_activity"].options.scales.y2 = { position: "right", ticks: { color: "#8b97b2", font: { size: 10 } }, grid: { drawOnChartArea: false } };
    charts["chart_activity"].update("none");
  }

  const tbody = $("table").querySelector("tbody");
  tbody.innerHTML = "";
  for (const r of records.slice(-18).reverse()) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${r.iteration}</td><td class="${(r.hedged_return_mean||0)>=0?'green':'red'}">${signed(r.hedged_return_mean)}</td><td>${signed(r.pnl_pct_median)}</td><td>${signed(r.pnl_pct_mean)}</td><td>${fmt(r.entropy,3)}</td><td>${fmt(r.repositions_mean,0)}</td><td>${fmt(r.seconds,1)}</td>`;
    tbody.appendChild(tr);
  }
  const tokenBody = $("token_table").querySelector("tbody");
  tokenBody.innerHTML = "";
  const perToken = last.per_token || {};
  const names = Object.keys(perToken).sort();
  if (!names.length) {
    tokenBody.innerHTML = `<tr><td colspan="4" class="muted">pas encore de stats par token</td></tr>`;
  } else {
    for (const name of names) {
      const v = perToken[name];
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${name}</td><td>${v.n}</td><td class="${(v.pnl_pct_mean||0)>=0?'green':'red'}">${signed(v.pnl_pct_mean)} %</td><td class="${(v.pnl_pct_median||0)>=0?'green':'red'}">${signed(v.pnl_pct_median)} %</td>`;
      tokenBody.appendChild(tr);
    }
  }
  $("footer").textContent = `run=${data.run} · ${status.checkpoint || (config.train ? config.train.out_dir + "/latest.pt" : "")} · log=${selected}/log.jsonl`;
}

$("run").addEventListener("change", (event) => { selected = event.target.value; charts = {}; document.querySelectorAll("canvas").forEach(c => { const ch=Chart.getChart(c); if (ch) ch.destroy(); }); load(); });
$("pause").addEventListener("click", () => { paused = !paused; $("pause").textContent = paused ? "Reprendre" : "Pause"; if (!paused) load(); });
loadRuns().then(() => { loadDataset(); load(); });
setInterval(() => { loadDataset(); if (!paused) { loadRuns().then(load); } }, 2500);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=str, default=None, help="run a selectionner au demarrage")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Dashboard: http://127.0.0.1:{args.port}", flush=True)
    if args.run:
        print(f"Run par defaut: {args.run}", flush=True)
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
