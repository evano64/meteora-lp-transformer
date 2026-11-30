#!/usr/bin/env python3
"""Local dashboard for the Meteora dataset backfill.

Reads the progress SQLite database and serves a small auto-refreshing page.

Usage:
  python scripts/init_progress_db.py
  python scripts/dataset_dashboard.py --db runs/data_2025/progress.sqlite
  # open http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import urllib.parse

import psutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import progress  # noqa: E402


def _global_scan() -> dict[str, object] | None:
    path = pathlib.Path("/data/meteora/final/global_progress.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def system_resources(vps_stats_path: pathlib.Path | None = None) -> dict[str, object]:
    mem = psutil.virtual_memory()
    ssd = shutil.disk_usage("/")
    hdd_path = pathlib.Path("/data/meteora")
    hdd = shutil.disk_usage(hdd_path) if hdd_path.exists() else None
    data: dict[str, object] = {
        "scope": "local",
        "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
        "ram_total": mem.total,
        "ram_used": mem.used,
        "ram_free": mem.available,
        "ram_pct": round(mem.percent, 1),
        "ssd_total": ssd.total,
        "ssd_used": ssd.used,
        "ssd_free": ssd.free,
        "ssd_pct": round(ssd.used / ssd.total * 100, 2) if ssd.total else 0,
    }
    if hdd is not None:
        data.update(
            {
                "hdd_total": hdd.total,
                "hdd_used": hdd.used,
                "hdd_free": hdd.free,
                "hdd_pct": round(hdd.used / hdd.total * 100, 2) if hdd.total else 0,
            }
        )

    if vps_stats_path is not None and vps_stats_path.exists():
        try:
            vps = json.loads(vps_stats_path.read_text())
        except (OSError, ValueError):
            vps = None
        if isinstance(vps, dict) and vps.get("mem_total_kb"):
            ram_total = int(vps["mem_total_kb"]) * 1024
            mem_used_kb = vps.get("mem_used_kb")
            if mem_used_kb is None:
                mem_used_kb = max(
                    0,
                    int(vps["mem_total_kb"]) - int(vps.get("mem_available_kb") or 0),
                )
            ram_used = int(mem_used_kb) * 1024
            ssd_total = int(vps.get("disk_total_bytes") or 0)
            ssd_used = int(vps.get("disk_used_bytes") or 0)
            ssd_free = int(vps.get("disk_free_bytes") or 0)
            data.update(
                {
                    "scope": "vps",
                    "cpu_pct": float(vps.get("cpu_pct") or 0),
                    "ram_total": ram_total,
                    "ram_used": ram_used,
                    "ram_free": max(0, ram_total - ram_used),
                    "ram_pct": round(ram_used / ram_total * 100, 1) if ram_total else 0,
                    "ssd_total": ssd_total,
                    "ssd_used": ssd_used,
                    "ssd_free": ssd_free,
                    "ssd_pct": round(ssd_used / ssd_total * 100, 1) if ssd_total else 0,
                    "net_rx_mb_s": vps.get("rx_mb_per_s"),
                    "net_rx_mbit_s": vps.get("rx_mbit_per_s"),
                    "net_pct": round(float(vps.get("rx_mbit_per_s") or 0) / 1000 * 100, 1),
                    "vps_collected_at": vps.get("collected_at"),
                    "vps_load1": vps.get("load1"),
                }
            )
    return data

HTML = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meteora Dataset — Progression</title>
<style>
  :root {
    --bg:#0b1020; --panel:#141b2e; --panel2:#1b2438; --text:#e7ecf5;
    --muted:#93a0b8; --line:#27324a; --accent:#5eead4; --accent2:#38bdf8;
    --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; --run:#38bdf8;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:linear-gradient(180deg,#0b1020,#0b1020 40%,#0e1528);
         color:var(--text); font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:22px 28px 8px; display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0; letter-spacing:.2px; }
  .sub { color:var(--muted); font-size:12px; }
  main { padding:12px 28px 40px; max-width:1500px; margin:0 auto; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:14px 0; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px 16px; }
  .card .label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.8px; }
  .card .value { font-size:26px; font-weight:700; margin-top:6px; font-variant-numeric:tabular-nums; }
  .card .hint { color:var(--muted); font-size:11px; margin-top:4px; }
  .bar { height:10px; background:#0a0f1c; border:1px solid var(--line); border-radius:999px; overflow:hidden; }
  .bar > div { height:100%; width:0%; background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:width .4s ease; }
  .global { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:14px; }
  .global .top { display:flex; justify-content:space-between; gap:12px; align-items:baseline; margin-bottom:8px; }
  .current { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; margin-bottom:14px; }
  .current h2 { margin:0 0 4px; font-size:16px; }
  .addr { color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; word-break:break-all; }
  .row { display:flex; gap:16px; flex-wrap:wrap; align-items:center; margin-top:10px; }
  .pill { border:1px solid var(--line); background:var(--panel2); color:var(--muted); padding:3px 9px; border-radius:999px; font-size:11px; }
  .pill.run { color:#082f49; background:var(--run); border-color:transparent; font-weight:700; }
  .pill.ok { color:#052e16; background:var(--ok); border-color:transparent; font-weight:700; }
  .pill.err { color:#450a0a; background:var(--err); border-color:transparent; font-weight:700; }
  .pill.warn { color:#451a03; background:var(--warn); border-color:transparent; font-weight:700; }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-variant-numeric:tabular-nums; }
  .muted { color:var(--muted); }
  .grid2 { display:grid; grid-template-columns:1.2fr .8fr; gap:14px; }
  .hierarchy { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px 16px; margin-bottom:14px; }
  .hrow { display:grid; grid-template-columns:110px 1fr 310px; gap:10px; align-items:center; margin:9px 0; }
  .hlab { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.7px; }
  .hbar { height:8px; background:#0a0f1c; border:1px solid var(--line); border-radius:999px; overflow:hidden; }
  .hbar > div { height:100%; width:0%; background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:width .3s ease; }
  .hval { text-align:right; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; font-weight:600; }
  .bigpct { font-size:20px; font-weight:800; color:var(--accent); font-variant-numeric:tabular-nums; }
  .crumb { color:var(--muted); font-size:11px; margin-top:10px; }
  .mini td, .mini th { padding:6px 8px; font-size:11px; }
  .mini { margin-top:8px; }
  table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden; }
  th,td { padding:9px 10px; border-bottom:1px solid var(--line); text-align:left; font-size:12px; }
  th { color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.6px; font-size:10px; background:#10172a; }
  tr:hover td { background:#162036; }
  td.num { text-align:right; font-variant-numeric:tabular-nums; }
  .toolbar { display:flex; gap:10px; margin:14px 0 10px; flex-wrap:wrap; }
  input,select { background:var(--panel); border:1px solid var(--line); color:var(--text); border-radius:10px; padding:9px 11px; outline:none; }
  input { min-width:300px; }
  input:focus,select:focus { border-color:var(--accent2); }
  .errbox { color:#fecaca; background:#3f1212; border:1px solid #7f1d1d; border-radius:12px; padding:10px 12px; margin:10px 0; display:none; }
  .stagebox { display:flex; gap:8px; flex-wrap:wrap; }
  .stagebox .pill { font-size:11px; }
  @media (max-width:1100px){ .cards{grid-template-columns:repeat(2,1fr);} .grid2{grid-template-columns:1fr;} }
</style>
</head>
<body>
<header>
  <h1>Meteora Dataset — Progression</h1>
  <div class="sub" id="updated">chargement…</div>
  <div class="sub" style="margin-left:auto" id="clock"></div>
</header>
<main>
  <div class="errbox" id="errbox"></div>

  <div class="cards">
    <div class="card"><div class="label">Pools complétés</div><div class="value" id="completed">—</div><div class="hint" id="completedHint">sur —</div></div>
    <div class="card"><div class="label">En cours</div><div class="value" id="running">—</div><div class="hint">workers actifs</div></div>
    <div class="card"><div class="label">En attente</div><div class="value" id="pending">—</div><div class="hint">pools non démarrés</div></div>
    <div class="card"><div class="label">Erreurs</div><div class="value" id="errors" style="color:var(--err)">—</div><div class="hint">à relancer</div></div>
    <div class="card"><div class="label">Progression globale</div><div class="value" id="globalPct">—</div><div class="hint" id="globalHint">jours validés</div></div>
    <div class="card"><div class="label">Disque dataset</div><div class="value" id="diskFree">—</div><div class="hint" id="diskHint">/data/meteora</div></div>
    <div class="card"><div class="label">Scan global 4 000 pools</div><div class="value" id="globalScanPct">—</div><div class="hint" id="globalScanHint">en attente</div></div>
  </div>

  <div class="global">
    <div class="top"><div><strong>Avancement global</strong> <span class="muted" id="globalDays"></span></div><div class="mono" id="globalPct2">—</div></div>
    <div class="bar"><div id="globalBar"></div></div>
  </div>

  <div class="hierarchy">
    <div class="label">Vue hiérarchique — du global au bloc</div>
    <div class="hrow">
      <div class="hlab">Global</div>
      <div class="hbar"><div id="hGlobalBar"></div></div>
      <div class="hval" id="hGlobalVal">—</div>
    </div>
    <div class="hrow">
      <div class="hlab">Pool</div>
      <div class="hbar"><div id="hPoolBar"></div></div>
      <div class="hval" id="hPoolVal">—</div>
    </div>
    <div class="hrow">
      <div class="hlab">Lot en cours</div>
      <div class="hbar"><div id="hDayBar"></div></div>
      <div class="hval" id="hDayVal">—</div>
    </div>
    <div class="hrow">
      <div class="hlab">Bloc / slot</div>
      <div class="hbar"><div id="hBlockBar"></div></div>
      <div class="hval" id="hBlockVal">—</div>
    </div>
    <div class="crumb" id="crumb">Global → …</div>
    <div class="crumb" id="lastEvent">Dernier event : —</div>
  </div>

  <div class="hierarchy">
    <div class="label">Ressources worker Hetzner (VPS) + HDD local</div>
    <div class="hrow"><div class="hlab">CPU VPS</div><div class="hbar"><div id="cpuBar"></div></div><div class="hval" id="cpuVal">—</div></div>
    <div class="hrow"><div class="hlab">RAM VPS</div><div class="hbar"><div id="ramBar"></div></div><div class="hval" id="ramVal">—</div></div>
    <div class="hrow"><div class="hlab">SSD VPS</div><div class="hbar"><div id="ssdBar"></div></div><div class="hval" id="ssdVal">—</div></div>
    <div class="hrow"><div class="hlab">Réseau VPS</div><div class="hbar"><div id="netBar"></div></div><div class="hval" id="netVal">—</div></div>
    <div class="hrow"><div class="hlab">HDD dataset</div><div class="hbar"><div id="hddBar"></div></div><div class="hval" id="hddVal">—</div></div>
  </div>

  <div class="current" id="currentCard">
    <h2 id="curTitle">Pool en cours</h2>
    <div class="addr" id="curPool">—</div>
    <div class="row">
      <span class="pill" id="curStage">—</span>
      <span class="mono" id="curPct">—</span><span class="muted">pool</span>
      <span class="bigpct" id="curDayPct">—</span><span class="muted">lot</span>
      <span class="muted" id="curDays">—</span>
      <span class="muted" id="curSigs">—</span>
      <span class="muted" id="curTxs">—</span>
    </div>
    <div class="bar" style="margin-top:10px"><div id="curBar"></div></div>
  </div>

  <div class="grid2">
    <div>
      <div class="toolbar">
        <input id="search" placeholder="Rechercher un pool, un nom, un token…">
        <select id="statusFilter">
          <option value="">Tous les statuts</option>
          <option value="running">En cours</option>
          <option value="complete">Complétés</option>
          <option value="pending">En attente</option>
          <option value="error">Erreurs</option>
        </select>
      </div>
      <table>
        <thead><tr>
          <th>Pool</th><th>Nom</th><th>Statut</th><th>Étape</th><th>Jours</th><th>Signatures</th><th>%</th><th>MAJ</th>
        </tr></thead>
        <tbody id="rows"><tr><td colspan="8" class="muted">chargement…</td></tr></tbody>
      </table>
    </div>
    <div>
      <div class="card" style="margin-bottom:14px">
        <div class="label">Répartition des étapes</div>
        <div class="stagebox" id="stages" style="margin-top:10px"></div>
      </div>
      <div class="card">
        <div class="label">Détail du pool sélectionné</div>
        <div id="detail" class="muted" style="margin-top:10px">clique sur une ligne</div>
      </div>
    </div>
  </div>

  <div class="grid2" style="margin-top:14px">
    <div class="card">
      <div class="label">Slots suivis (file + actifs)</div>
      <div style="max-height:300px;overflow:auto">
        <table class="mini">
          <thead><tr><th>Worker</th><th>Slot</th><th>Étape</th><th>Tx</th><th>Events</th><th>Mo</th><th>Statut</th></tr></thead>
          <tbody id="workerRows"><tr><td colspan="7" class="muted">aucun worker</td></tr></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div class="label">Derniers blocs traités</div>
      <div style="max-height:300px;overflow:auto">
        <table class="mini">
          <thead><tr><th>Heure</th><th>Slot</th><th>Tx</th><th>Events</th><th>Mo</th><th>s</th><th>Statut</th></tr></thead>
          <tbody id="batchRows"><tr><td colspan="7" class="muted">aucun bloc</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>
</main>
<script>
const REFRESH_MS = __REFRESH_MS__;
const $ = (id) => document.getElementById(id);
const nf = new Intl.NumberFormat('fr-FR');
const fmt = (n) => n == null ? '—' : nf.format(n);
const pct = (n) => (n == null ? '—' : (Number(n).toFixed(2) + ' %'));
const bytes = (n) => {
  if (!n) return '0 o';
  const u = ['o','Ko','Mo','Go','To']; let i=0; let v=Number(n);
  while (v >= 1000 && i < u.length-1) { v/=1000; i++; }
  return v.toFixed(v<10&&i>0?1:0) + ' ' + u[i];
};
const ago = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso); const s = Math.max(0, (Date.now()-d.getTime())/1000);
  if (s < 60) return Math.floor(s)+'s';
  if (s < 3600) return Math.floor(s/60)+'min';
  if (s < 86400) return Math.floor(s/3600)+'h';
  return Math.floor(s/86400)+'j';
};
const poolPct = (p) => {
  if (!p) return 0;
  if (p.status === 'complete') return 100;
  if (!p.days_total) return 0;
  return Math.min(100, (Number(p.days_done||0)/Number(p.days_total))*100);
};
const dayPct = (day) => {
  if (!day) return 0;
  if (Number(day.slots_total) > 0) {
    return Math.min(100, Number(day.slots_done||0) / Number(day.slots_total) * 100);
  }
  return stagePct(day.stage);
};
const poolProgress = (p, day) => {
  if (!p) return 0;
  if (p.status === 'complete') return 100;
  const total = Number(p.days_total||0);
  if (!total) return 0;
  const partialDays = Number(p.partial_coverage_seconds||0) / 86400;
  return Math.min(100, ((Number(p.days_done||0) + partialDays) / total) * 100);
};
const stagePct = (s) => ({signatures:10, fetch:30, decode:70, aggregate:90, validate:100, done:100}[s] ?? 0);
const stageClass = (s) => s==='done'||s==='complete' ? 'ok' : (s==='error'?'err':(s==='running'?'run':'warn'));

async function getJSON(url) {
  const r = await fetch(url, {cache:'no-store'});
  if (!r.ok) throw new Error('HTTP '+r.status);
  return await r.json();
}

function setBar(id, value) { $(id).style.width = Math.max(0, Math.min(100, value)) + '%'; }

function renderStatus(d) {
  const g = d.global || {};
  $('completed').textContent = fmt(g.completed_pools);
  $('completedHint').textContent = 'sur ' + fmt(g.total_pools) + ' pools';
  $('running').textContent = fmt(g.running_pools);
  $('pending').textContent = fmt(g.pending_pools);
  $('errors').textContent = fmt(g.error_pools);
  $('globalPct').textContent = pct(g.pools_pct);
  $('globalPct2').textContent = pct(g.pools_pct);
  $('globalHint').textContent = fmt(g.completed_pools) + ' / ' + fmt(g.total_pools) + ' pools';
  $('globalDays').textContent = '(' + fmt(g.days_done) + ' / ' + fmt(g.days_total) + ' jours, ' + pct(g.days_pct) + ')';
  setBar('globalBar', g.progress_pct || 0);
  $('updated').textContent = 'MAJ ' + new Date().toLocaleTimeString('fr-FR') + ' · ' + fmt(g.total_pools) + ' pools';
  $('clock').textContent = new Date().toUTCString();

  const gs = d.global_scan || null;
  if (gs) {
    $('globalScanPct').textContent = Number(gs.percent || 0).toFixed(3) + ' %';
    const eta = gs.eta_hours != null ? (Number(gs.eta_hours) / 24).toFixed(1) + ' j' : '—';
    $('globalScanHint').textContent =
      fmt(gs.slots_scanned) + ' / ' + fmt(gs.slots_total) + ' slots · ' +
      fmt(gs.epochs_done) + '/' + fmt(gs.epochs_total) + ' epochs · ' +
      fmt(gs.workers_active) + '/' + fmt(gs.workers_total) + ' VPS · ETA ' + eta +
      ' · ~' + Number(gs.projected_cost_eur || 0).toFixed(1) + ' €';
  } else {
    $('globalScanPct').textContent = '—';
    $('globalScanHint').textContent = 'en attente du premier relevé';
  }

  const disk = d.disk || {};
  if (disk.total) {
    $('diskFree').textContent = bytes(disk.free);
    $('diskHint').textContent = bytes(disk.used) + ' utilisés / ' + bytes(disk.total) + ' · ' + (disk.pct||0).toFixed(1) + '%';
  } else {
    $('diskFree').textContent = '—';
    $('diskHint').textContent = '/data/meteora absent';
  }

  const res = d.resources || {};
  if (res.cpu_pct != null) {
    setBar('cpuBar', res.cpu_pct || 0);
    $('cpuVal').textContent = Number(res.cpu_pct || 0).toFixed(1) + ' %';
    setBar('ramBar', res.ram_pct || 0);
    $('ramVal').textContent = bytes(res.ram_used) + ' / ' + bytes(res.ram_total) + ' (' + Number(res.ram_pct || 0).toFixed(1) + ' %)';
    setBar('ssdBar', res.ssd_pct || 0);
    $('ssdVal').textContent = bytes(res.ssd_used) + ' / ' + bytes(res.ssd_total) + ' (' + Number(res.ssd_pct || 0).toFixed(1) + ' %)';
    if (res.net_rx_mb_s != null) {
      setBar('netBar', Math.min(100, res.net_pct || 0));
      $('netVal').textContent = Number(res.net_rx_mb_s).toFixed(1) + ' MB/s · ' + Number(res.net_rx_mbit_s || 0).toFixed(0) + ' Mbit/s';
    } else {
      setBar('netBar', 0);
      $('netVal').textContent = '—';
    }
    if (res.hdd_total) {
      setBar('hddBar', res.hdd_pct || 0);
      $('hddVal').textContent = bytes(res.hdd_used) + ' / ' + bytes(res.hdd_total) + ' (' + Number(res.hdd_pct || 0).toFixed(1) + ' %)';
    } else {
      setBar('hddBar', 0);
      $('hddVal').textContent = '/data/meteora absent';
    }
  }

  const stages = d.stage_counts || {};
  $('stages').innerHTML = Object.entries(stages).map(([k,v]) =>
    `<span class="pill ${stageClass(k)}">${k} · ${fmt(v)}</span>`).join('') || '<span class="muted">—</span>';

  const day = d.latest_day || null;
  window._latestDay = day;
  const cur = (d.current && d.current.length) ? d.current[0] : null;
  if (cur) {
    $('curTitle').textContent = cur.name || 'Pool en cours';
    $('curPool').textContent = cur.pool;
    $('curStage').textContent = cur.stage || '—';
    $('curStage').className = 'pill ' + stageClass(cur.stage);
    const p = poolProgress(cur, day);
    $('curPct').textContent = pct(p);
    $('curDayPct').textContent = pct(dayPct(day));
    $('curDays').textContent = fmt(cur.days_done) + ' / ' + fmt(cur.days_total) + ' jours';
    $('curSigs').textContent = 'signatures ' + fmt(cur.signatures_done) + (cur.signatures_total ? ' / ' + fmt(cur.signatures_total) : '');
    $('curTxs').textContent = 'txs ' + fmt(cur.txs_done);
    setBar('curBar', p);
  } else {
    $('curTitle').textContent = 'Aucun pool en cours';
    $('curPool').textContent = '—';
    $('curStage').textContent = 'idle'; $('curStage').className = 'pill';
    $('curPct').textContent = '—'; $('curDayPct').textContent = '—'; $('curDays').textContent = '—';
    $('curSigs').textContent = '—'; $('curTxs').textContent = '—';
    setBar('curBar', 0);
  }

  const batches = d.recent_batches || [];
  const workers = d.workers || [];
  const lastBatch = batches.length ? batches[0] : null;
  const activeWorker = workers.find(w => w.status === 'running') || workers[0] || null;
  const block = lastBatch || activeWorker;

  const hGlobal = Number(g.pools_pct || 0);
  const hPool = poolProgress(cur, day);
  const hDay = dayPct(day);
  const hBlock = block && Number(block.targets) > 0
      ? Math.min(100, Number(block.matched||0)/Number(block.targets)*100)
      : 0;
  setBar('hGlobalBar', hGlobal);
  setBar('hPoolBar', hPool);
  setBar('hDayBar', hDay);
  setBar('hBlockBar', hBlock);
  $('hGlobalVal').textContent = pct(hGlobal) + ' · ' + fmt(g.completed_pools) + ' / ' + fmt(g.total_pools) + ' pools';
  $('hPoolVal').textContent = cur
      ? (pct(hPool) + ' · ' + fmt(cur.days_done) + ' / ' + fmt(cur.days_total) + ' jours')
      : '—';
  $('hDayVal').textContent = day
      ? (pct(hDay) + ' · ' + fmt(day.slots_done) + ' / ' + fmt(day.slots_total) + ' slots · ' +
         (day.stage || '—') + ' · ' + fmt(day.txs) + ' tx · ' + fmt(day.events) + ' ev')
      : '—';
  $('hBlockVal').textContent = block ? (pct(hBlock) + ' · ' + fmt(block.matched) + ' / ' + fmt(block.targets) + ' tx') : '—';
  const crumbParts = ['Global'];
  if (cur) crumbParts.push(cur.name || cur.pool.slice(0,8));
  if (day) crumbParts.push(day.day);
  if (block && block.slot) crumbParts.push('slot ' + fmt(block.slot));
  $('crumb').textContent = crumbParts.join(' → ');
  $('lastEvent').textContent = 'Dernier event : ' + (
    batches.length && batches[0].last_event ? batches[0].last_event : '—'
  );

  $('workerRows').innerHTML = workers.length ? workers.map(w => `
    <tr>
      <td class="mono">${w.worker_id}</td>
      <td>${fmt(w.slot)}</td>
      <td>${w.stage || '—'}</td>
      <td>${fmt(w.matched)} / ${fmt(w.targets)}</td>
      <td>${fmt(w.events)}</td>
      <td>${(Number(w.bytes||0)/1e6).toFixed(1)}</td>
      <td><span class="pill ${w.status==='running'?'run':(w.status==='error'?'err':'ok')}">${w.status}</span></td>
    </tr>`).join('') : '<tr><td colspan="7" class="muted">aucun worker actif</td></tr>';

  $('batchRows').innerHTML = batches.length ? batches.map(b => `
    <tr title="${b.last_event || ''}">
      <td>${b.created_at ? new Date(b.created_at).toLocaleTimeString('fr-FR') : '—'}</td>
      <td>${fmt(b.slot)}</td>
      <td>${fmt(b.matched)} / ${fmt(b.targets)}</td>
      <td>${fmt(b.events)}</td>
      <td>${(Number(b.bytes||0)/1e6).toFixed(1)}</td>
      <td>${Number(b.elapsed_s||0).toFixed(2)}</td>
      <td><span class="pill ${b.status==='ok'?'ok':'err'}">${b.status}</span></td>
    </tr>`).join('') : '<tr><td colspan="7" class="muted">aucun bloc</td></tr>';
}

function renderRows(rows) {
  const body = $('rows');
  if (!rows || !rows.length) { body.innerHTML = '<tr><td colspan="8" class="muted">aucun résultat</td></tr>'; return; }
  body.innerHTML = rows.map(p => {
    const pctv = poolProgress(p, window._latestDay);
    const cls = p.status === 'complete' ? 'ok' : (p.status === 'error' ? 'err' : (p.status === 'running' ? 'run' : 'warn'));
    return `<tr data-pool="${p.pool}">
      <td class="mono" title="${p.pool}">${p.pool.slice(0,8)}…${p.pool.slice(-4)}</td>
      <td>${p.name || '—'}<div class="muted" style="font-size:10px">${p.token_symbol || ''} ${p.quote ? '· '+p.quote : ''}</div></td>
      <td><span class="pill ${cls}">${p.status}</span></td>
      <td>${p.stage || '—'}</td>
      <td class="num">${fmt(p.days_done)} / ${fmt(p.days_total)}</td>
      <td class="num">${fmt(p.signatures_done)}</td>
      <td class="num">${pct(pctv)}</td>
      <td class="muted">${ago(p.updated_at)}</td>
    </tr>`;
  }).join('');
  [...body.querySelectorAll('tr[data-pool]')].forEach(tr => tr.addEventListener('click', () => loadDetail(tr.dataset.pool)));
}

async function loadDetail(pool) {
  try {
    const d = await getJSON('/api/pool?pool=' + encodeURIComponent(pool));
    if (!d || !d.pool) { $('detail').textContent = 'introuvable'; return; }
    const p = d;
    const pctv = poolProgress(p, window._latestDay);
    $('detail').innerHTML = `
      <div style="font-weight:700;margin-bottom:4px">${p.name || '—'}</div>
      <div class="addr" style="margin-bottom:8px">${p.pool}</div>
      <div class="row" style="margin-top:0">
        <span class="pill ${p.status==='complete'?'ok':(p.status==='error'?'err':(p.status==='running'?'run':'warn'))}">${p.status}</span>
        <span class="pill">${p.stage}</span>
        <span class="mono">${pct(pctv)}</span>
      </div>
      <div class="bar" style="margin:10px 0"><div style="width:${pctv}%"></div></div>
      <div class="muted" style="font-size:12px;line-height:1.7">
        Jours : ${fmt(p.days_done)} / ${fmt(p.days_total)}<br>
        Signatures : ${fmt(p.signatures_done)}${p.signatures_total?' / '+fmt(p.signatures_total):''}<br>
        Txs : ${fmt(p.txs_done)}<br>
        Brut : ${bytes(p.bytes_raw)} · Final : ${bytes(p.bytes_final)}<br>
        MAJ : ${p.updated_at || '—'}<br>
        ${p.error ? '<span style="color:#fca5a5">Erreur : '+p.error+'</span>' : ''}
      </div>`;
  } catch (e) { $('detail').textContent = 'erreur: ' + e.message; }
}

async function refresh() {
  try {
    const d = await getJSON('/api/status');
    renderStatus(d);
    if (!$('search').value && !$('statusFilter').value) renderRows(d.recent || []);
    $('errbox').style.display = 'none';
  } catch (e) {
    $('errbox').textContent = 'Dashboard: ' + e.message;
    $('errbox').style.display = 'block';
  }
}

async function search() {
  const q = $('search').value.trim();
  const status = $('statusFilter').value;
  try {
    const d = await getJSON('/api/pools?limit=500&q=' + encodeURIComponent(q) + '&status=' + encodeURIComponent(status));
    renderRows(d.pools || []);
  } catch (e) { $('errbox').textContent = 'Recherche: ' + e.message; $('errbox').style.display='block'; }
}

$('search').addEventListener('input', () => { clearTimeout(window._t); window._t = setTimeout(search, 250); });
$('statusFilter').addEventListener('change', search);
refresh();
setInterval(refresh, REFRESH_MS);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    db_path: pathlib.Path
    vps_stats_path: pathlib.Path | None = None
    refresh_ms: int = 3000

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: A003
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self._send(200, body, "application/json; charset=utf-8")

    def _conn(self) -> "progress.sqlite3.Connection":
        return progress.connect(self.db_path)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/":
            body = HTML.replace("__REFRESH_MS__", str(self.refresh_ms)).encode()
            self._send(200, body, "text/html; charset=utf-8")
            return

        if path == "/health":
            self._json({"ok": True})
            return

        try:
            conn = self._conn()
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"db: {exc}"})
            return

        try:
            if path == "/api/status":
                disk_payload = None
                disk_path = pathlib.Path("/data/meteora")
                if disk_path.exists():
                    try:
                        usage = shutil.disk_usage(disk_path)
                        disk_payload = {
                            "path": str(disk_path),
                            "total": usage.total,
                            "used": usage.used,
                            "free": usage.free,
                            "pct": round(usage.used / usage.total * 100, 2) if usage.total else 0,
                        }
                    except OSError:
                        disk_payload = None
                payload = {
                    "global": progress.totals(conn),
                    "current": progress.current_pools(conn, 10),
                    "stage_counts": progress.stage_counts(conn),
                    "recent": progress.recent_pools(conn, 100),
                    "latest_day": progress.latest_day(conn),
                    "workers": progress.current_workers(conn, 32),
                    "recent_batches": progress.recent_batches(conn, 30),
                    "disk": disk_payload,
                    "resources": system_resources(self.vps_stats_path),
                    "global_scan": _global_scan(),
                }
                self._json(payload)
                return
            if path == "/api/pools":
                q = (query.get("q") or [""])[0]
                status = (query.get("status") or [""])[0]
                limit = int((query.get("limit") or ["200"])[0])
                self._json(
                    {
                        "pools": progress.search_pools(
                            conn, query=q, status=status, limit=limit
                        )
                    }
                )
                return
            if path == "/api/pool":
                pool = (query.get("pool") or [""])[0]
                detail = progress.pool_detail(conn, pool) if pool else None
                if detail is None:
                    self._json({"error": "not found"})
                else:
                    self._json(detail)
                return
        finally:
            conn.close()

        self._send(404, b"not found", "text/plain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/progress.sqlite",
    )
    parser.add_argument(
        "--vps-stats",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/vps_stats.json",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--refresh-ms", type=int, default=3000)
    args = parser.parse_args()

    if not args.db.exists():
        raise SystemExit(
            f"base absente: {args.db}\n"
            f"lancer: python scripts/init_progress_db.py --db {args.db}"
        )

    psutil.cpu_percent(interval=None)
    Handler.db_path = args.db
    Handler.vps_stats_path = args.vps_stats
    Handler.refresh_ms = max(500, args.refresh_ms)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard http://{args.host}:{args.port}  db={args.db}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
