#!/usr/bin/env python3
"""Dashboard live style btop++ pour les runs Meteora LP.

Ameliorations :
- lecture plus claire (KPI expliques, resume du run, comparaison PPO/BC) ;
- courbe de performance en bougies, avec zoom molette, deplacement au glisser,
  double-clic pour tout voir, selection de la metrique et infobulle ;
- endpoint /api/history qui lit tout l'historique JSONL, pas seulement les
  dernieres iterations du progress.json ;
- CPU / RAM / GPU AMD / top processus / tail du log.

Le serveur lit par defaut runs/rl_v2_1h/progress.json et
runs/rl_v2_1h/history.jsonl, mais les chemins sont configurables.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_PROGRESS = ROOT / "runs" / "rl_v2_1h" / "progress.json"
DEFAULT_HISTORY = ROOT / "runs" / "rl_v2_1h" / "history.jsonl"
DEFAULT_LOG = pathlib.Path("/tmp/opencode/rl_v2_1h.log")


def read_json(path: pathlib.Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def read_history(path: pathlib.Path, limit: int = 5000) -> list[dict]:
    rows: list[dict] = []
    try:
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return rows[-limit:]


def cpu_snapshot() -> tuple[int, int]:
    with open("/proc/stat") as handle:
        parts = handle.readline().split()
    values = [int(item) for item in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    total = sum(values)
    return idle, total


def cpu_usage() -> dict:
    idle1, total1 = cpu_snapshot()
    time.sleep(0.12)
    idle2, total2 = cpu_snapshot()
    dt = max(total2 - total1, 1)
    usage = 100.0 * (1.0 - (idle2 - idle1) / dt)
    load = [round(item, 2) for item in os.getloadavg()]
    return {"usage": round(max(0.0, min(100.0, usage)), 1), "load": load}


def mem_info() -> dict:
    info = {}
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, value = line.split(":", 1)
                info[key] = int(value.strip().split()[0])
    except OSError:
        return {}
    total = info.get("MemTotal", 1)
    available = info.get("MemAvailable", 0)
    used = total - available
    return {
        "total_gb": round(total / 1024 / 1024, 1),
        "used_gb": round(used / 1024 / 1024, 1),
        "pct": round(100.0 * used / max(total, 1), 1),
    }


def read_int(path: pathlib.Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def gpu_info() -> dict:
    for busy_path in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        device = pathlib.Path(busy_path).parent
        busy = read_int(pathlib.Path(busy_path))
        used = read_int(device / "mem_info_vram_used")
        total = read_int(device / "mem_info_vram_total")
        name = "AMD GPU"
        for candidate in ("product_name", "uevent"):
            try:
                text = (device / candidate).read_text()
                if candidate == "product_name":
                    name = text.strip() or name
                break
            except OSError:
                continue
        temp = None
        for temp_path in glob.glob(str(device / "hwmon" / "hwmon*" / "temp1_input")):
            value = read_int(pathlib.Path(temp_path))
            if value is not None:
                temp = round(value / 1000.0, 1)
                break
        return {
            "name": name,
            "busy": busy,
            "mem_used_gb": round((used or 0) / 1e9, 2),
            "mem_total_gb": round((total or 0) / 1e9, 2),
            "temp_c": temp,
        }
    return {"name": "GPU", "busy": None, "mem_used_gb": 0.0, "mem_total_gb": 0.0, "temp_c": None}


def processes(limit: int = 8) -> list[dict]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid,pcpu,pmem,comm,args", "--sort=-pcpu", "--no-headers"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return []
    rows = []
    for line in result.stdout.splitlines()[:limit]:
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        rows.append(
            {
                "pid": parts[0],
                "cpu": parts[1],
                "mem": parts[2],
                "comm": parts[3],
                "args": (parts[4] if len(parts) > 4 else "")[:100],
            }
        )
    return rows


def tail(path: pathlib.Path, lines: int = 40) -> list[str]:
    try:
        content = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return content[-lines:]


def status(progress_path: pathlib.Path, log_path: pathlib.Path) -> dict:
    progress = read_json(progress_path, {"phase": "idle"})
    return {
        "time": time.strftime("%H:%M:%S"),
        "progress": progress,
        "cpu": cpu_usage(),
        "mem": mem_info(),
        "gpu": gpu_info(),
        "processes": processes(),
        "log": tail(log_path),
    }


HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meteora LP // Training Monitor</title>
<style>
:root{
  --bg:#070b10;--panel:#0d141c;--panel2:#0a1119;--line:#1d2a38;--line2:#14202c;
  --fg:#d7f7e8;--dim:#7d98ad;--muted:#5b7386;--green:#39ff9a;--cyan:#49d7ff;
  --amber:#ffcf5c;--red:#ff5d6c;--violet:#b794ff;--orange:#ff9a5c;
}
*{box-sizing:border-box}
html,body{margin:0;background:radial-gradient(1200px 600px at 70% -10%,#10202c 0%,var(--bg) 55%);color:var(--fg);font:13px/1.5 "JetBrains Mono","Fira Code",ui-monospace,monospace}
body{padding-bottom:40px}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:14px 22px;border-bottom:1px solid var(--line);background:rgba(7,11,16,.82);position:sticky;top:0;backdrop-filter:blur(10px);z-index:5}
h1{font-size:15px;letter-spacing:.16em;margin:0;color:var(--cyan);white-space:nowrap}
h1 b{color:var(--green)}
.header-right{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:flex-end}
.badge{padding:4px 10px;border:1px solid var(--line);border-radius:999px;color:var(--amber);text-transform:uppercase;letter-spacing:.12em;font-size:10px}
.badge.live{border-color:rgba(57,255,154,.45);color:var(--green)}
.badge.done{border-color:rgba(73,215,255,.45);color:var(--cyan)}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green);margin-right:6px;animation:pulse 1.6s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
main{padding:18px 22px;max-width:1560px;margin:0 auto;display:grid;gap:14px;grid-template-columns:repeat(12,1fr)}
.panel{background:linear-gradient(180deg,rgba(18,28,39,.92),rgba(10,16,23,.92));border:1px solid var(--line);border-radius:12px;padding:15px;box-shadow:0 10px 30px rgba(0,0,0,.22)}
.panel h2{font-size:11px;letter-spacing:.16em;color:var(--dim);margin:0 0 10px;font-weight:600;display:flex;justify-content:space-between;align-items:center;gap:10px}
.panel h2 .hint{font-size:10px;letter-spacing:0;color:var(--muted);font-weight:400}
.span12{grid-column:span 12}.span8{grid-column:span 8}.span7{grid-column:span 7}.span6{grid-column:span 6}.span5{grid-column:span 5}.span4{grid-column:span 4}
.status-head{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap}
.big{font-size:25px;color:var(--green);font-weight:700;line-height:1.2}
.sub{color:var(--dim);font-size:12px;margin-top:4px}
.bar{height:13px;background:#081018;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin:12px 0 6px}
.bar>i{display:block;height:100%;width:0%;background:linear-gradient(90deg,var(--cyan),var(--green));box-shadow:0 0 18px rgba(57,255,154,.35);transition:width .5s ease}
.progress-meta{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;gap:10px;flex-wrap:wrap}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.kpi{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:9px 11px;min-height:70px}
.kpi .k{font-size:9px;letter-spacing:.11em;color:var(--muted);text-transform:uppercase}
.kpi .v{font-size:18px;color:var(--cyan);margin-top:3px;font-variant-numeric:tabular-nums}
.kpi .s{font-size:10px;color:var(--muted);margin-top:2px;min-height:12px}
.ok{color:var(--green)!important}.bad{color:var(--red)!important}.warn{color:var(--amber)!important}.violet{color:var(--violet)!important}.muted{color:var(--dim)!important}
.chart-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:8px}
.chart-controls{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
select,button{background:#0b141d;color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:5px 9px;font:11px/1.4 "JetBrains Mono",monospace;outline:none}
select:hover,button:hover{border-color:var(--cyan);cursor:pointer}
button.active{border-color:var(--green);color:var(--green)}
.chart-wrap{position:relative;height:390px;background:#060b10;border:1px solid var(--line2);border-radius:9px;overflow:hidden}
#chart{display:block;width:100%;height:100%;cursor:crosshair}
.tooltip{position:absolute;display:none;pointer-events:none;background:rgba(5,10,15,.96);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:11px;color:var(--fg);box-shadow:0 8px 24px rgba(0,0,0,.45);z-index:3;min-width:190px}
.tooltip .t-title{color:var(--cyan);font-weight:700;margin-bottom:4px}
.tooltip .t-row{display:flex;justify-content:space-between;gap:14px;color:var(--dim)}
.tooltip .t-row b{color:var(--fg);font-weight:600}
.chart-hint{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:10px;margin-top:7px}
.legend{display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:10px;color:var(--dim)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:middle}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:6px 7px;border-bottom:1px solid var(--line2)}
th{color:var(--muted);font-weight:500;font-size:10px;letter-spacing:.06em;text-transform:uppercase}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.summary-line{display:flex;gap:8px;padding:6px 0;border-bottom:1px solid var(--line2);font-size:12px}
.summary-line:last-child{border-bottom:0}
.summary-line .lbl{color:var(--muted);min-width:92px}
.summary-line .val{color:var(--fg)}
.note{color:var(--muted);font-size:11px;line-height:1.55}
.note b{color:var(--fg)}
.sys-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px}
.sys{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.sys .k{font-size:9px;letter-spacing:.1em;color:var(--muted);text-transform:uppercase}
.sys .v{font-size:17px;color:var(--cyan);margin-top:2px}
.sys .s{font-size:10px;color:var(--muted)}
.log{height:260px;overflow:auto;white-space:pre-wrap;background:#05090d;border:1px solid var(--line);border-radius:8px;padding:10px;color:#9fe8c7;font-size:11px}
.small{font-size:10px;color:var(--muted)}
.right{text-align:right}
@media(max-width:1100px){.span8,.span7,.span6,.span5,.span4{grid-column:span 12}.kpis{grid-template-columns:repeat(3,1fr)}}
@media(max-width:700px){.kpis{grid-template-columns:repeat(2,1fr)}.chart-wrap{height:300px}main{padding:12px}}
</style>
</head>
<body>
<header>
  <h1>METEORA LP <b>//</b> TRAINING MONITOR</h1>
  <div class="header-right">
    <span class="small">MAJ <span id="clock">--:--:--</span></span>
    <a class="badge" href="http://127.0.0.1:8083/" target="_blank" rel="noopener" style="text-decoration:none;color:var(--green);border-color:rgba(57,255,154,.45)">INFERENCE BC →</a>
    <a class="badge" href="http://127.0.0.1:8084/" target="_blank" rel="noopener" style="text-decoration:none;color:var(--cyan);border-color:rgba(73,215,255,.45)">INFERENCE PPO →</a>
    <span id="phase" class="badge">idle</span>
  </div>
</header>
<main>
  <section class="panel span12">
    <div class="status-head">
      <div>
        <div class="big" id="headline">En attente du run…</div>
        <div class="sub" id="sub">Le dashboard lit progress.json et history.jsonl.</div>
      </div>
      <div class="small right" id="run-meta"></div>
    </div>
    <div class="bar"><i id="bar"></i></div>
    <div class="progress-meta"><span id="progress-left">—</span><span id="progress-right">—</span></div>
  </section>

  <section class="panel span12">
    <h2>INDICATEURS CLÉS <span class="hint">les valeurs vertes sont favorables, les rouges défavorables</span></h2>
    <div class="kpis" id="kpis"></div>
  </section>

  <section class="panel span12">
    <div class="chart-head">
      <h2 style="margin:0">COURBE DE PERFORMANCE <span class="hint">bougies = itérations groupées · ligne = clôture</span></h2>
      <div class="chart-controls">
        <select id="metric" title="Métrique affichée"></select>
        <button id="zoom-in" title="Zoom avant">+</button>
        <button id="zoom-out" title="Zoom arrière">−</button>
        <button id="reset" title="Tout voir">Tout</button>
        <button id="robust" class="active" title="Échelle robuste 2–98 %">Robuste</button>
      </div>
    </div>
    <div class="chart-wrap" id="chart-wrap">
      <canvas id="chart"></canvas>
      <div class="tooltip" id="tooltip"></div>
    </div>
    <div class="chart-hint">
      <span>Molette = zoom · glisser = déplacer · double-clic = tout voir · survol = détail</span>
      <span class="legend"><span><i style="background:#39ff9a"></i>hausse</span><span><i style="background:#ff5d6c"></i>baisse</span><span><i style="background:#49d7ff"></i>courbe</span></span>
    </div>
  </section>

  <section class="panel span7">
    <h2>COMPARAISON PPO / BC <span class="hint">mêmes épisodes test</span></h2>
    <div id="comparison" class="note">Comparaison disponible à la fin du run.</div>
  </section>

  <section class="panel span5">
    <h2>RÉSUMÉ DU RUN</h2>
    <div id="summary" class="note">En attente.</div>
  </section>

  <section class="panel span4">
    <h2>SYSTÈME</h2>
    <div class="sys-grid">
      <div class="sys"><div class="k">CPU</div><div class="v" id="cpu">—</div><div class="s" id="load">load —</div></div>
      <div class="sys"><div class="k">RAM</div><div class="v" id="mem">—</div><div class="s" id="mem2">—</div></div>
      <div class="sys"><div class="k">GPU</div><div class="v violet" id="gpu">—</div><div class="s" id="gpu2">—</div></div>
      <div class="sys"><div class="k">GPU TEMP</div><div class="v" id="temp">—</div><div class="s">7900 XT</div></div>
    </div>
  </section>

  <section class="panel span8">
    <h2>TOP PROCESSUS</h2>
    <table><thead><tr><th>PID</th><th>CPU%</th><th>MEM%</th><th>COMM</th></tr></thead><tbody id="procs"></tbody></table>
  </section>

  <section class="panel span12">
    <h2>LOG <span class="hint">dernières lignes du run</span></h2>
    <div class="log" id="log"></div>
  </section>
</main>
<script>
const $=id=>document.getElementById(id);
const METRICS={
  reward_mean:{label:'Reward / bougie',unit:'',digits:4,color:'#39ff9a',good:1},
  capital_pct_mean:{label:'Gain / bougie',unit:' %',digits:4,color:'#49d7ff',good:1},
  loss_pct_mean:{label:'Perte / bougie',unit:' %',digits:4,color:'#ff5d6c',good:-1},
  net_pct_mean:{label:'Net / épisode',unit:' %',digits:3,color:'#ffcf5c',good:1},
  drawdown_mean:{label:'Drawdown moyen',unit:' %',digits:3,color:'#ff9a5c',good:-1},
  entropy:{label:'Entropie',unit:'',digits:3,color:'#b794ff',good:1},
  policy_loss:{label:'Policy loss',unit:'',digits:4,color:'#49d7ff',good:1},
  value_loss:{label:'Value loss',unit:'',digits:4,color:'#ff5d6c',good:-1},
  train_loss:{label:'BC train loss',unit:'',digits:4,color:'#49d7ff',good:-1},
  val_loss:{label:'BC val loss',unit:'',digits:4,color:'#ffcf5c',good:-1},
  teacher_conditional:{label:'Cible teacher',unit:'',digits:4,color:'#39ff9a',good:-1},
};
function fmt(n,d=1){return n==null||Number.isNaN(Number(n))?'—':Number(n).toFixed(d)}
function signed(n,d=3,suffix=''){if(n==null||Number.isNaN(Number(n)))return '—';const v=Number(n);const cls=v>0?'ok':(v<0?'bad':'');return `<span class="${cls}">${v>=0?'+':''}${v.toFixed(d)}${suffix}</span>`}
function pct(n){return n==null?'—':`${fmt(n,1)}%`}
function fmtTime(s){if(s==null)return '—';s=Math.max(0,Math.round(Number(s)));const h=Math.floor(s/3600),m=Math.floor((s%3600)/60),sec=s%60;return h?`${h}h${String(m).padStart(2,'0')}`:`${m}m${String(sec).padStart(2,'0')}s`}
function fmtAxis(v){const a=Math.abs(v);if(a>=1000)return v.toFixed(0);if(a>=100)return v.toFixed(1);if(a>=10)return v.toFixed(2);return v.toFixed(3)}
function metricInfo(){return METRICS[chart.metric]||METRICS.reward_mean}
function kpi(label,value,sub='',cls=''){return `<div class="kpi"><div class="k">${label}</div><div class="v ${cls}">${value}</div><div class="s">${sub}</div></div>`}

/* ----------------------------- chart ----------------------------- */
const chart={
  canvas:null,ctx:null,wrap:null,tooltip:null,
  history:[],metric:'reward_mean',candles:[],layout:null,
  viewStart:0,viewEnd:null,autoFollow:true,robust:true,drag:null,target:null,
};
function initChart(){
  chart.canvas=$('chart'); chart.ctx=chart.canvas.getContext('2d');
  chart.wrap=$('chart-wrap'); chart.tooltip=$('tooltip');
  const sel=$('metric');
  for(const [key,info] of Object.entries(METRICS)){
    const opt=document.createElement('option'); opt.value=key; opt.textContent=info.label; sel.appendChild(opt);
  }
  sel.value=chart.metric;
  sel.addEventListener('change',()=>{chart.metric=sel.value; drawChart();});
  $('zoom-in').onclick=()=>zoomChart(0.7);
  $('zoom-out').onclick=()=>zoomChart(1.4);
  $('reset').onclick=()=>{chart.autoFollow=true;chart.viewStart=0;chart.viewEnd=null;drawChart();};
  $('robust').onclick=()=>{chart.robust=!chart.robust;$('robust').classList.toggle('active',chart.robust);drawChart();};
  chart.canvas.addEventListener('wheel',onWheel,{passive:false});
  chart.canvas.addEventListener('mousedown',onDragStart);
  window.addEventListener('mousemove',onDragMove);
  window.addEventListener('mouseup',onDragEnd);
  chart.canvas.addEventListener('mousemove',onHover);
  chart.canvas.addEventListener('mouseleave',()=>{chart.tooltip.style.display='none';});
  chart.canvas.addEventListener('dblclick',()=>{chart.autoFollow=true;chart.viewStart=0;chart.viewEnd=null;drawChart();});
  if(window.ResizeObserver){new ResizeObserver(()=>drawChart()).observe(chart.wrap);}else{window.addEventListener('resize',drawChart);}
}
function clampView(){
  const n=chart.history.length;
  if(!n){chart.viewStart=0;chart.viewEnd=0;return;}
  let start=Number(chart.viewStart??0), end=Number(chart.viewEnd??n);
  const minSpan=Math.min(4,n);
  if(end-start<minSpan){end=start+minSpan;if(end>n){end=n;start=Math.max(0,n-minSpan);}}
  start=Math.max(0,Math.min(start,n-1));
  end=Math.max(start+1,Math.min(end,n));
  chart.viewStart=start;chart.viewEnd=end;
}
function resizeCanvas(){
  const rect=chart.wrap.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  chart.canvas.width=Math.max(320,Math.floor(rect.width*dpr));
  chart.canvas.height=Math.max(200,Math.floor(rect.height*dpr));
  chart.canvas.style.width=rect.width+'px';
  chart.canvas.style.height=rect.height+'px';
  chart.ctx.setTransform(dpr,0,0,dpr,0,0);
  chart.w=rect.width;chart.h=rect.height;
}
function aggregate(visible,bucket){
  const out=[];
  for(let i=0;i<visible.length;i+=bucket){
    const chunk=visible.slice(i,i+bucket);
    const vals=chunk.map(r=>Number(r[chart.metric])).filter(Number.isFinite);
    if(!vals.length)continue;
    out.push({
      open:vals[0],close:vals[vals.length-1],
      high:Math.max(...vals),low:Math.min(...vals),
      iter0:chunk[0].iteration??(i+1),iter1:chunk[chunk.length-1].iteration??(i+chunk.length),
      last:chunk[chunk.length-1],chunk,
    });
  }
  return out;
}
function drawChart(){
  if(!chart.ctx)return;
  resizeCanvas();
  const ctx=chart.ctx,W=chart.w,H=chart.h;
  ctx.clearRect(0,0,W,H);
  const n=chart.history.length;
  if(!n){
    ctx.fillStyle='#5b7386';ctx.font='13px monospace';ctx.fillText('En attente des données d’entraînement…',24,40);
    chart.candles=[];chart.layout=null;return;
  }
  clampView();
  const start=Math.floor(chart.viewStart),end=Math.ceil(chart.viewEnd);
  const visible=chart.history.slice(start,end);
  const bucket=Math.max(1,Math.ceil(visible.length/90));
  const candles=aggregate(visible,bucket);
  if(!candles.length)return;
  const padL=58,padR=18,padT=18,padB=30;
  const plotW=W-padL-padR,plotH=H-padT-padB;
  let yMin=Math.min(...candles.map(c=>c.low));
  let yMax=Math.max(...candles.map(c=>c.high));
  if(chart.robust && candles.length>=8){
    const all=candles.flatMap(c=>[c.low,c.high]).sort((a,b)=>a-b);
    yMin=all[Math.floor(all.length*0.02)];
    yMax=all[Math.floor(all.length*0.98)];
  }
  if(chart.target!=null && Number.isFinite(Number(chart.target))){
    yMin=Math.min(yMin,Number(chart.target));
    yMax=Math.max(yMax,Number(chart.target));
  }
  if(!Number.isFinite(yMin)||!Number.isFinite(yMax)||yMin===yMax){yMin=(yMin||0)-1;yMax=(yMax||0)+1;}
  const pad=(yMax-yMin)*0.08;yMin-=pad;yMax+=pad;
  const x=i=>padL+(candles.length===1?plotW/2:(i/(candles.length-1))*plotW);
  const y=v=>padT+(1-(v-yMin)/(yMax-yMin))*plotH;
  const info=metricInfo();
  // grid
  ctx.strokeStyle='#1d2a38';ctx.lineWidth=1;ctx.font='10px monospace';
  for(let k=0;k<=5;k++){
    const v=yMin+(yMax-yMin)*k/5, yy=y(v);
    ctx.beginPath();ctx.moveTo(padL,yy);ctx.lineTo(W-padR,yy);ctx.stroke();
    ctx.fillStyle='#5b7386';ctx.fillText(fmtAxis(v),4,yy+3);
  }
  if(yMin<0&&yMax>0){
    ctx.strokeStyle='#2f4254';ctx.beginPath();ctx.moveTo(padL,y(0));ctx.lineTo(W-padR,y(0));ctx.stroke();
  }
  if(chart.target!=null && Number.isFinite(Number(chart.target))){
    const ty=y(Number(chart.target));
    ctx.strokeStyle='#39ff9a';ctx.lineWidth=1;ctx.setLineDash([4,4]);
    ctx.beginPath();ctx.moveTo(padL,ty);ctx.lineTo(W-padR,ty);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle='#39ff9a';ctx.font='10px monospace';
    ctx.fillText('cible teacher '+fmt(chart.target,4),padL+6,ty-4);
  }
  // x ticks
  const ticks=Math.min(6,candles.length);
  ctx.fillStyle='#5b7386';
  for(let k=0;k<ticks;k++){
    const idx=Math.round(k*(candles.length-1)/Math.max(1,ticks-1));
    const c=candles[idx];
    ctx.fillText(String(c.iter1),Math.max(2,x(idx)-8),H-8);
  }
  // candles
  const bw=Math.max(2,Math.min(12,plotW/Math.max(1,candles.length)*0.55));
  candles.forEach((c,i)=>{
    const xc=x(i),yo=y(c.open),yc=y(c.close),yh=y(c.high),yl=y(c.low);
    const up=c.close>=c.open;
    ctx.strokeStyle=up?'#39ff9a':'#ff5d6c';ctx.fillStyle=up?'#39ff9a':'#ff5d6c';
    ctx.beginPath();ctx.moveTo(xc,yh);ctx.lineTo(xc,yl);ctx.stroke();
    const top=Math.min(yo,yc),h=Math.max(1,Math.abs(yc-yo));
    ctx.fillRect(xc-bw/2,top,bw,h);
  });
  // close line
  ctx.strokeStyle=info.color;ctx.lineWidth=1.4;ctx.beginPath();
  candles.forEach((c,i)=>{const xc=x(i),yc=y(c.close);if(i===0)ctx.moveTo(xc,yc);else ctx.lineTo(xc,yc);});
  ctx.stroke();
  // last value
  const last=candles[candles.length-1];
  ctx.fillStyle=info.color;ctx.font='bold 11px monospace';
  ctx.fillText(fmt(last.close)+info.unit,W-padR-58,y(last.close)-5);
  chart.candles=candles;
  chart.layout={padL,padR,padT,padB,plotW,plotH,x,y};
}
function zoomChart(factor){
  const n=chart.history.length;if(n<2)return;
  clampView();
  const span=chart.viewEnd-chart.viewStart;
  let newSpan=Math.max(4,Math.min(n,span*factor));
  const center=(chart.viewStart+chart.viewEnd)/2;
  let start=center-newSpan/2,end=center+newSpan/2;
  if(start<0){start=0;end=newSpan;}
  if(end>n){end=n;start=n-newSpan;}
  chart.viewStart=start;chart.viewEnd=end;chart.autoFollow=false;drawChart();
}
function onWheel(e){
  e.preventDefault();
  const n=chart.history.length;if(n<2||!chart.layout)return;
  const rect=chart.canvas.getBoundingClientRect();
  const mx=e.clientX-rect.left;
  const {padL,padR,plotW}=chart.layout;
  const ratio=Math.max(0,Math.min(1,(mx-padL)/plotW));
  clampView();
  const span=chart.viewEnd-chart.viewStart;
  const newSpan=Math.max(4,Math.min(n,span*(e.deltaY<0?0.75:1.33)));
  let start=chart.viewStart+ratio*(span-newSpan);
  let end=start+newSpan;
  if(start<0){start=0;end=newSpan;}
  if(end>n){end=n;start=n-newSpan;}
  chart.viewStart=start;chart.viewEnd=end;chart.autoFollow=false;drawChart();
}
function onDragStart(e){
  if(!chart.layout)return;
  chart.drag={x:e.clientX,start:chart.viewStart,end:chart.viewEnd};
  chart.canvas.style.cursor='grabbing';
}
function onDragMove(e){
  if(!chart.drag||!chart.layout)return;
  const dx=e.clientX-chart.drag.x;
  const span=chart.drag.end-chart.drag.start;
  const shift=-dx/chart.layout.plotW*span;
  const n=chart.history.length;
  let start=chart.drag.start+shift,end=chart.drag.end+shift;
  if(start<0){start=0;end=span;}
  if(end>n){end=n;start=n-span;}
  chart.viewStart=start;chart.viewEnd=end;chart.autoFollow=false;drawChart();
}
function onDragEnd(){
  if(chart.drag){chart.drag=null;chart.canvas.style.cursor='crosshair';}
}
function onHover(e){
  if(chart.drag||!chart.candles.length||!chart.layout)return;
  const rect=chart.canvas.getBoundingClientRect();
  const mx=e.clientX-rect.left;
  const {padL,padR,plotW}=chart.layout;
  if(mx<padL||mx>chart.w-padR){chart.tooltip.style.display='none';return;}
  const ratio=Math.max(0,Math.min(1,(mx-padL)/plotW));
  const idx=Math.max(0,Math.min(chart.candles.length-1,Math.round(ratio*(chart.candles.length-1))));
  const c=chart.candles[idx];
  const info=metricInfo();
  const r=c.last||{};
  if(['train_loss','val_loss','teacher_conditional'].includes(chart.metric)){
    chart.tooltip.innerHTML=`
      <div class="t-title">Epoch ${r.epoch??c.iter1}</div>
      <div class="t-row"><span>Train loss</span><b>${fmt(r.train_loss,4)}</b></div>
      <div class="t-row"><span>Val loss</span><b>${fmt(r.val_loss,4)}</b></div>
      <div class="t-row"><span>Cible teacher</span><b>${fmt(r.teacher_conditional,4)}</b></div>
      <div class="t-row"><span>Gap</span><b>${fmt(r.gap,4)}</b></div>
      <div class="t-row"><span>Acc kind</span><b>${fmt((r.val_acc?.kind||0)*100,1)} %</b></div>`;
  }else{
    chart.tooltip.innerHTML=`
      <div class="t-title">Itérations ${c.iter0} → ${c.iter1}</div>
      <div class="t-row"><span>${info.label}</span><b>${fmt(c.close,info.digits)}${info.unit}</b></div>
      <div class="t-row"><span>open / high</span><b>${fmt(c.open,info.digits)} / ${fmt(c.high,info.digits)}</b></div>
      <div class="t-row"><span>low / close</span><b>${fmt(c.low,info.digits)} / ${fmt(c.close,info.digits)}</b></div>
      <div class="t-row"><span>net épisode</span><b>${fmt(r.net_pct_mean,3)} %</b></div>
      <div class="t-row"><span>drawdown</span><b>${fmt(r.drawdown_mean,3)} %</b></div>
      <div class="t-row"><span>entropie</span><b>${fmt(r.entropy,3)}</b></div>`;
  }
  const wrapRect=chart.wrap.getBoundingClientRect();
  let left=e.clientX-wrapRect.left+14, top=e.clientY-wrapRect.top+14;
  if(left+230>chart.w)left=Math.max(4,left-250);
  if(top+150>chart.h)top=Math.max(4,top-160);
  chart.tooltip.style.left=left+'px';chart.tooltip.style.top=top+'px';chart.tooltip.style.display='block';
}
function setHistory(rows){
  const prevLast=chart.history.length?chart.history[chart.history.length-1].iteration:null;
  const nextLast=rows.length?rows[rows.length-1].iteration:null;
  chart.history=rows;
  if(chart.autoFollow){chart.viewStart=0;chart.viewEnd=rows.length||0;}
  if(nextLast!==prevLast||chart.autoFollow)drawChart();
}

/* ----------------------------- UI ----------------------------- */
function phaseBadge(ph){
  const el=$('phase');el.textContent=ph;
  el.className='badge'+(ph==='ppo'?' live':(ph==='done'?' done':''));
}
function renderStatus(p){
  const ph=p.phase||'idle';phaseBadge(ph);
  let pctv=0,head='',sub='',left='',right='',meta='';
  if(ph==='ppo'){
    const maxS=Number(p.max_seconds||3600),el=Number(p.elapsed_s||0);
    const rem=p.remaining_s!=null?Number(p.remaining_s):Math.max(0,maxS-el);
    if(p.epoch_progress!=null){
      pctv=Math.max(0,Math.min(100,100*Number(p.epoch_progress||0)));
      const ep=Number(p.epoch||1), eta=p.eta_s!=null?fmtTime(p.eta_s):'—';
      head=`PPO · EPOCH ${ep} · ${pctv.toFixed(1)}% · ETA ${eta}`;
      sub=`${p.epoch_episodes??p.episodes_seen??0}/${p.total_train_episodes||'?'} épisodes epoch · total ${p.episodes_seen||0} · ${p.n_envs||'?'} envs × ${p.n_workers||'?'} workers · ${p.total_steps||0} pas · ${p.timeout_episodes||0} timeouts`;
      left=`${fmtTime(el)} écoulées · budget ${fmtTime(rem)}`;right=`epoch ${ep} · ${pctv.toFixed(1)}%`;
    }else{
      pctv=Math.max(0,Math.min(100,100*el/maxS));
      head=`PPO · ITÉRATION ${p.iteration||0} · ${fmtTime(rem)} RESTANT`;
      sub=`${p.episodes||0}/${p.requested_episodes||'?'} épisodes · ${p.total_steps||p.steps||0} pas · ${p.skipped||0} skippés · ${p.bad_episodes||0} bad`;
      left=`${fmtTime(el)} écoulées`;right=`${fmtTime(rem)} restantes`;
    }
    meta=`${p.device||''} · ${p.params||'?'} params · lr ${p.lr??'—'}`;
  }else if(ph==='build'){
    pctv=p.total?100*p.done/p.total:0;
    head=`CONSTRUCTION DATASET FULL · ${p.done||0}/${p.total||0} EPOCHS`;
    sub=`${p.pools||'?'} pools · ${p.bars||0} bars · ${p.message||'bars 5 min'}`;
    left=`${fmtTime(p.elapsed_s)} écoulées`;right=p.current_epoch!=null?`epoch ${p.current_epoch}`:'';
    meta='build bars 5 min';
  }else if(ph==='oracle'||ph==='training'||ph==='backtest'){
    if(ph==='oracle'){
      pctv=p.total?100*p.done/p.total:0;
      head=`BC ORACLE · ${p.done||0}/${p.total||0}`;
      sub=`${p.pools||'?'} pools · ${p.epochs||'?'} epochs · ${fmt(p.episodes_per_s,2)} ep/s`;
      left=`${fmtTime(p.elapsed_s)} écoulées`;right=`${pctv.toFixed(1)}%`;
    }else if(ph==='training'){
      pctv=p.epochs?100*p.epoch/p.epochs:0;
      head=`BC TRAINING · EPOCH ${p.epoch||0}/${p.epochs||0}`;
      const gapText=p.gap==null?'—':`${p.gap>=0?'+':''}${fmt(p.gap,4)}`;
      sub=`val ${fmt(p.val_loss,4)} · cible teacher ${fmt(p.teacher_conditional,4)} · gap ${gapText} · ${p.params||'?'} params`;
      left=`acc kind ${fmt((p.val_acc?.kind||0)*100,1)}%`;right=`${pctv.toFixed(1)}%`;
    }else{
      pctv=p.total?100*p.done/p.total:0;
      head=`BC BACKTEST · ${p.done||0}/${p.total||0}`;
      sub=`test loss ${fmt(p.test_loss,4)}`;
      left=`${p.done||0} épisodes`;right=`${p.total||0}`;
    }
    meta=`${p.device||''} · ${p.params||'?'} params`;
  }else if(ph==='eval'){
    pctv=p.total?100*p.done/p.total:0;
    head=`ÉVALUATION TEST · ${p.done||0}/${p.total||0}`;
    sub=`PPO (${p.model||'best_val'}) vs BC sur les mêmes épisodes test`;
    left=`${p.done||0} épisodes évalués`;right=`${p.total||0} au total`;
    meta=`${p.device||''} · ${p.params||'?'} params`;
  }else if(ph==='done'){
    pctv=100;
    const r=p.results||{},t=r.test||{};
    const isBc=!t.ppo && !!r.backtest;
    if(isBc){
      head='BC FULL TERMINÉ · 95 FEATURES';
      sub=`${r.episodes?.train||0} train · ${r.episodes?.val||0} val · ${r.episodes?.test||0} test · loss ${fmt(r.test_loss,4)} · cible teacher ${fmt(r.teacher?.conditional_mean,4)}`;
      left=`${r.history?.length||0} epochs`;right=`${r.model_params||'?'} params`;
    }else{
      head=r.train?.stopped_early?'RUN ARRÊTÉ · PPO vs BC':'RUN TERMINÉ · PPO vs BC';
      sub=`${t.common_episodes||0} épisodes communs · ${r.train?.iterations||0} itérations · ${r.train?.steps||0} pas`;
      left=`${fmtTime(r.train?.elapsed_s)} d'entraînement`;right=`sélection ${r.selection||'—'}`;
    }
    meta=`${p.device||''} · ${p.params||'?'} params`;
  }else{
    head='En attente du run…';sub='progress.json absent ou phase inconnue';
    left='—';right='—';
  }
  $('headline').textContent=head;$('sub').textContent=sub;
  $('bar').style.width=`${Math.max(0,Math.min(100,pctv))}%`;
  $('progress-left').textContent=left;$('progress-right').textContent=right;$('run-meta').textContent=meta;
}
function renderKpis(p){
  const ph=p.phase||'idle';let html='';
  if(ph==='ppo'){
    html=[
      kpi('REWARD / BOUGIE',signed(p.reward_mean,4),'gain − perte',p.reward_mean>0?'ok':'bad'),
      kpi('GAIN / BOUGIE',signed(p.capital_pct_mean,4,' %'),'rendement du capital',p.capital_pct_mean>0?'ok':'bad'),
      kpi('PERTE / BOUGIE',fmt(p.loss_pct_mean,4)+' %','pénalité λ=1','bad'),
      kpi('NET / ÉPISODE',signed(p.net_pct_mean,3,' %'),'frais − coûts − IL',p.net_pct_mean>0?'ok':'bad'),
      kpi('DRAWDOWN',fmt(p.drawdown_mean,3)+' %','maximum moyen','warn'),
      kpi('ENTROPIE',fmt(p.entropy,3),'exploration','violet'),
      kpi('POLICY LOSS',fmt(p.policy_loss,4),'gradient politique'),
      kpi('VALUE LOSS',fmt(p.value_loss,4),'erreur de valeur'),
      kpi('EPOCH',p.epoch||1,`${fmt((p.epoch_progress||0)*100,1)} % · ${p.epoch_episodes??p.episodes_seen??0}/${p.total_train_episodes||'?'}`,'ok'),
      kpi('ITÉRATION',p.iteration||0,`${p.episodes||0}/${p.requested_episodes||'?'} épisodes`),
      kpi('PAS TOTAUX',p.total_steps||p.steps||0,`${p.timeout_episodes||p.skipped||0} timeouts`),
    ].join('');
  }else if(ph==='build'){
    html=[
      kpi('PHASE','BUILD','bars 5 min'),
      kpi('EPOCHS',`${p.done||0}/${p.total||0}`,'scannées'),
      kpi('POOLS',p.pools||'—','SOL'),
      kpi('BARS',p.bars||0,'lignes'),
      kpi('TEMPS',fmtTime(p.elapsed_s),'écoulé'),
    ].join('');
  }else if(ph==='oracle'||ph==='training'||ph==='backtest'){
    if(ph==='oracle'){
      html=[kpi('PHASE','ORACLE','BC'),kpi('PROGRESSION',`${p.done||0}/${p.total||0}`,'épisodes'),kpi('POOLS',p.pools||'—',''),kpi('EPOCHS',p.epochs||'—',''),kpi('DÉBIT',fmt(p.episodes_per_s,2),'ep/s')].join('');
    }else if(ph==='training'){
      html=[
        kpi('PHASE','BC TRAINING',''),
        kpi('EPOCH',`${p.epoch||0}/${p.epochs||0}`,''),
        kpi('TRAIN LOSS',fmt(p.train_loss,4),''),
        kpi('VAL LOSS',fmt(p.val_loss,4),''),
        kpi('CIBLE TEACHER',fmt(p.teacher_conditional,4),'conditionnelle','ok'),
        kpi('CIBLE MARGINALE',fmt(p.teacher_marginal,4),'baseline','muted'),
        kpi('GAP',signed(p.gap,4),'val − cible',(p.gap||0)<=0?'ok':'bad'),
        kpi('ACC KIND',fmt((p.val_acc?.kind||0)*100,1)+' %',''),
        kpi('ACC WIDTH',fmt((p.val_acc?.width||0)*100,1)+' %',''),
        kpi('PARAMS',p.params||'—',''),
        kpi('DEVICE',p.device||'—',''),
      ].join('');
    }else{
      html=[kpi('PHASE','BC BACKTEST',''),kpi('PROGRESSION',`${p.done||0}/${p.total||0}`,''),kpi('TEST LOSS',fmt(p.test_loss,4),''),kpi('ACC KIND',fmt((p.test_acc?.kind||0)*100,1)+' %',''),kpi('PARAMS',p.params||'—','')].join('');
    }
  }else if(ph==='eval'){
    html=[
      kpi('PHASE','ÉVALUATION',p.model||''),
      kpi('PROGRESSION',`${p.done||0}/${p.total||0}`,'épisodes test'),
      kpi('MODÈLE',p.model||'—','best-val ou last'),
      kpi('PARAMS',p.params||'—',''),
      kpi('DEVICE',p.device||'—',''),
    ].join('');
  }else if(ph==='done'){
    const r=p.results||{},t=r.test||{};
    const isBc=!t.ppo && !!r.backtest;
    if(isBc){
      const acc=r.test_accuracy||{}; const b=r.backtest||{};
      html=[
        kpi('TEST LOSS',fmt(r.test_loss,4),''),
        kpi('ACC KIND',fmt((acc.kind||0)*100,1)+' %',''),
        kpi('CIBLE TEACHER',fmt(r.teacher?.conditional_mean,4),'conditionnelle','ok'),
        kpi('GAP',signed((r.test_loss||0)-(r.teacher?.conditional_mean||0),4),'test − cible','bad'),
        kpi('BACKTEST STUDENT · HEDGÉ',signed(b.student?.net?.mean,3,' %'),'net moyen hedgé',(b.student?.net?.mean||0)>0?'ok':'bad'),
        kpi('ORACLE RULE · HEDGÉ',signed(b.oracle_rule?.net?.mean,3,' %'),'net moyen hedgé','warn'),
        kpi('FIXED 5% · HEDGÉ',signed(b.fixed_5pct?.net?.mean,3,' %'),'net moyen hedgé','muted'),
        kpi('KEEP','0 %','baseline'),
        kpi('PARAMS',r.model_params||'—',''),
        kpi('DEVICE',r.device||'—',''),
      ].join('');
    }else{
      const ppo=t.ppo||{},bc=t.bc||{};
      html=[
        kpi('PPO NET',signed(ppo.net?.mean,3,' %'),'moyenne test',(ppo.net?.mean||0)>0?'ok':'bad'),
        kpi('BC NET',signed(bc.net?.mean,3,' %'),'référence',(bc.net?.mean||0)>0?'ok':'bad'),
        kpi('PPO CVaR 5%',signed(ppo.net?.cvar_5,3,' %'),'queue de perte','bad'),
        kpi('BC CVaR 5%',signed(bc.net?.cvar_5,3,' %'),'queue de perte','bad'),
        kpi('PPO DD',fmt(ppo.drawdown?.mean,3)+' %','drawdown moyen','warn'),
        kpi('BC DD',fmt(bc.drawdown?.mean,3)+' %','drawdown moyen','warn'),
        kpi('PPO REWARD/BAR',signed(ppo.mean_reward_per_bar,4),'objectif PPO',(ppo.mean_reward_per_bar||0)>0?'ok':'bad'),
        kpi('BC REWARD/BAR',signed(bc.mean_reward_per_bar,4),'objectif BC',(bc.mean_reward_per_bar||0)>0?'ok':'bad'),
        kpi('ÉPISODES COMMUNS',t.common_episodes||0,`sur ${t.episodes||0}`),
        kpi('SÉLECTION',r.selection||'—',`${r.train?.iterations||0} itérations`),
      ].join('');
    }
  }else{
    html=kpi('STATUT','idle','en attente de progress.json');
  }
  $('kpis').innerHTML=html;
}
function renderSummary(p){
  const ph=p.phase||'idle';let html='';
  if(ph==='ppo'){
    const rem=p.remaining_s!=null?p.remaining_s:Math.max(0,(p.max_seconds||3600)-(p.elapsed_s||0));
    const epochLine=p.epoch_progress!=null?`<div class="summary-line"><span class="lbl">Epoch</span><span class="val">${p.epoch||1} · ${fmt((p.epoch_progress||0)*100,1)} % · ${p.epoch_episodes??p.episodes_seen??0}/${p.total_train_episodes||'?'} épisodes · ETA ${fmtTime(p.eta_s)}</span></div>`:'';
    html=`
      ${epochLine}
      <div class="summary-line"><span class="lbl">Objectif</span><span class="val">reward = gain % par bougie − 1,0 × perte % par bougie.</span></div>
      <div class="summary-line"><span class="lbl">Dernière iter</span><span class="val">${p.iteration||0} · ${p.episodes||0} épisodes · ${p.total_steps||p.steps||0} pas.</span></div>
      <div class="summary-line"><span class="lbl">Validation</span><span class="val">${p.val_reward!=null?`reward/bar ${signed(p.val_reward,4)} · net ${signed(p.val_net,3,' %')} (${p.val_episodes||0} ép.)`:'pas encore évaluée'}</span></div>
      <div class="summary-line"><span class="lbl">Statut</span><span class="val">En cours · budget ${fmtTime(rem)} restant.</span></div>`;
  }else if(ph==='build'){
    html=`
      <div class="summary-line"><span class="lbl">Étape</span><span class="val">Construction des bars 5 min depuis global_events.</span></div>
      <div class="summary-line"><span class="lbl">Progression</span><span class="val">${p.done||0}/${p.total||0} epochs · ${p.pools||'?'} pools · ${p.bars||0} bars.</span></div>
      <div class="summary-line"><span class="lbl">Ensuite</span><span class="val">Indexation puis PPO full (epoch, ETA, courbe).</span></div>`;
  }else if(ph==='oracle'||ph==='training'||ph==='backtest'){
    if(ph==='training'){
      const hist=(p.history||[]).slice(-10);
      const rows=hist.map(r=>`<tr><td>${r.epoch}</td><td>${fmt(r.train_loss,4)}</td><td>${fmt(r.val_loss,4)}</td><td>${fmt(r.teacher_conditional,4)}</td><td>${signed(r.gap,4)}</td><td>${fmt((r.val_acc?.kind||0)*100,1)}%</td></tr>`).join('');
      html=`
        <div class="summary-line"><span class="lbl">Loss</span><span class="val">val ${fmt(p.val_loss,4)} · cible teacher ${fmt(p.teacher_conditional,4)} · gap ${signed(p.gap,4)} · baseline marginale ${fmt(p.teacher_marginal,4)}</span></div>
        <div class="summary-line"><span class="lbl">Progression</span><span class="val">${p.done||0}/${p.total||0} épisodes · epoch ${p.epoch||0}/${p.epochs||0}</span></div>
        <table style="margin-top:8px"><thead><tr><th>Epoch</th><th>Train</th><th>Val</th><th>Cible teacher</th><th>Gap</th><th>Acc kind</th></tr></thead><tbody>${rows}</tbody></table>
        <div class="small" style="margin-top:6px">Cible conditionnelle = entropie estimée par bins des entrées de la règle ; cible marginale = baseline sans état. Le modèle doit réduire le gap.</div>`;
    }else{
      html=`
        <div class="summary-line"><span class="lbl">Étape</span><span class="val">${ph==='oracle'?'Oracle BC (teacher)':'Backtest BC'}</span></div>
        <div class="summary-line"><span class="lbl">Progression</span><span class="val">${p.done||0}/${p.total||0}</span></div>
        <div class="summary-line"><span class="lbl">Ensuite</span><span class="val">PPO full 8 h sur le dataset fidèle (TVL réelle, vrais swaps, 95 features).</span></div>`;
    }
  }else if(ph==='eval'){
    html=`
      <div class="summary-line"><span class="lbl">Étape</span><span class="val">Évaluation du modèle ${p.model||'—'} sur les épisodes test.</span></div>
      <div class="summary-line"><span class="lbl">Progression</span><span class="val">${p.done||0} / ${p.total||0} épisodes.</span></div>
      <div class="summary-line"><span class="lbl">But</span><span class="val">Comparer PPO et BC sur exactement les mêmes bougies.</span></div>`;
  }else if(ph==='done'){
    const r=p.results||{},t=r.test||{};
    const isBc=!t.ppo && !!r.backtest;
    if(isBc){
      const acc=r.test_accuracy||{}; const b=r.backtest||{};
      html=`
        <div class="summary-line"><span class="lbl">Run</span><span class="val">${r.episodes?.train||0} train · ${r.episodes?.val||0} val · ${r.episodes?.test||0} test · ${r.history?.length||0} epochs.</span></div>
        <div class="summary-line"><span class="lbl">Test</span><span class="val">loss ${fmt(r.test_loss,4)} · acc kind ${fmt((acc.kind||0)*100,1)} % · cible teacher ${fmt(r.teacher?.conditional_mean,4)} · gap ${signed((r.test_loss||0)-(r.teacher?.conditional_mean||0),4)}.</span></div>
        <div class="summary-line"><span class="lbl">Backtest</span><span class="val">net hedgé : student ${signed(b.student?.net?.mean,3,' %')} · oracle ${signed(b.oracle_rule?.net?.mean,3,' %')} · fixed ${signed(b.fixed_5pct?.net?.mean,3,' %')}.</span></div>
        <div class="summary-line"><span class="lbl">Suite</span><span class="val">Full BC terminé ; PPO non lancé.</span></div>`;
    }else{
      const ppo=t.ppo||{},bc=t.bc||{};
      const better=(ppo.net?.mean||0)>(bc.net?.mean||0);
      html=`
        <div class="summary-line"><span class="lbl">Run</span><span class="val">${r.train?.stopped_early?'Arrêté':'Terminé'} à ${fmtTime(r.train?.elapsed_s)} · ${r.train?.epochs_done??'?'} epoch(s) · ${r.train?.episodes_seen??'?'} épisodes · ${r.train?.iterations||0} itérations.</span></div>
        <div class="summary-line"><span class="lbl">Sélection</span><span class="val">${r.selection||'—'}</span></div>
        <div class="summary-line"><span class="lbl">Verdict</span><span class="val">Sur ${t.common_episodes||0} épisodes communs, le PPO est ${better?'meilleur':'moins bon'} que le BC sur le net moyen (${signed(ppo.net?.mean,3,' %')} vs ${signed(bc.net?.mean,3,' %')}).</span></div>
        <div class="summary-line"><span class="lbl">À retenir</span><span class="val">Le gain/bar reste ${ppo.mean_capital_pct_per_bar<0?'négatif':'positif'} : le LP coûte plus qu'il ne rapporte sur cette période.</span></div>`;
    }
  }else{
    html='<div class="summary-line"><span class="lbl">Statut</span><span class="val">En attente du run.</span></div>';
  }
  $('summary').innerHTML=html;
}
function policyRow(name,s,cls){
  if(!s)return '';
  const n=s.net||{},d=s.drawdown||{};
  return `<tr><td class="${cls}">${name}</td><td class="num">${signed(n.mean,3,' %')}</td><td class="num">${signed(n.median,3,' %')}</td><td class="num">${signed(n.cvar_5,3,' %')}</td><td class="num">${fmt(d.mean,3)} %</td><td class="num">${signed(s.mean_capital_pct_per_bar,4,' %')}</td><td class="num">${fmt(s.mean_loss_pct_per_bar,4)} %</td><td class="num">${signed(s.mean_reward_per_bar,4)}</td><td class="num">${fmt(s.pct_positive_bars*100,1)} %</td></tr>`;
}
function renderComparison(p){
  const r=p.results||{},t=r.test;
  if(r.backtest && !t?.ppo){
    const b=r.backtest;
    const row=(name,s,cls)=>{if(!s)return '';const n=s.net||{},d=s.drawdown||{};return `<tr><td class="${cls}">${name}</td><td class="num">${signed(n.mean,3,' %')}</td><td class="num">${signed(n.median,3,' %')}</td><td class="num">${signed(n.cvar_5,3,' %')}</td><td class="num">${fmt(d.mean,3)} %</td><td class="num">${fmt(n.pct_profitable,1)} %</td></tr>`;};
    const head=`<table><thead><tr><th>Politique</th><th class="num">Net moyen hedgé</th><th class="num">Médian hedgé</th><th class="num">CVaR 5% hedgé</th><th class="num">DD moyen hedgé</th><th class="num">Épisodes net &gt; 0</th></tr></thead><tbody>`;
    const rows=row('BC student',b.student,'ok')+row('Oracle règle',b.oracle_rule,'warn')+row('Fixed 5%',b.fixed_5pct,'muted')+row('Keep',b.keep,'muted');
    const foot=`</tbody></table><div class="small" style="margin-top:7px">Test 10 % : ${r.episodes?.test||0} épisodes · test loss ${fmt(r.test_loss,4)} · acc kind ${fmt((r.test_accuracy?.kind||0)*100,1)} % · cible teacher ${fmt(r.teacher?.conditional_mean,4)} · backtest ${r.episodes?.backtest||0} épisodes.</div><div class="note" style="margin-top:7px">Nets <b>hedgés</b> (exposition au prix du token neutralisée) : frais − coûts − IL. <b>Net moyen</b> = moyenne arithmétique, sensible aux extrêmes · <b>Net médian</b> = épisode typique · <b>CVaR 5 %</b> = moyenne des 5 % pires · <b>Épisodes net &gt; 0</b> = part des épisodes avec net final &gt; 0, pas le % de bougies ni le win rate par trade.</div>`;
    $('comparison').innerHTML=head+rows+foot;
    return;
  }
  if(t&&t.ppo&&t.bc){
    const head=`<table><thead><tr><th>Politique</th><th class="num">Net moyen</th><th class="num">Médian</th><th class="num">CVaR 5%</th><th class="num">DD moyen</th><th class="num">Gain/bar</th><th class="num">Perte/bar</th><th class="num">Reward/bar</th><th class="num">Bougies +</th></tr></thead><tbody>`;
    const rows=policyRow('PPO',t.ppo,'ok')+policyRow('BC',t.bc,'warn');
    const foot=`</tbody></table><div class="small" style="margin-top:7px">${t.common_episodes||0} épisodes communs sur ${t.episodes||0} · sélection ${r.selection||''} · ${r.train?.iterations||0} itérations · ${fmtTime(r.train?.elapsed_s)}</div>`;
    const sub15=(t.ppo_15&&t.bc_15)?`<div class="small" style="margin-top:4px">Sous-ensemble test : PPO net ${signed(t.ppo_15.net.mean,3,' %')} · BC net ${signed(t.bc_15.net.mean,3,' %')} · PPO CVaR ${signed(t.ppo_15.net.cvar_5,3,' %')} · BC CVaR ${signed(t.bc_15.net.cvar_5,3,' %')}</div>`:'';
    $('comparison').innerHTML=head+rows+foot+sub15;
    return;
  }
  const bc=p.bc_reference;
  if(bc&&bc.backtest_15){
    const b=bc.backtest_15.student||{};
    $('comparison').innerHTML=`<div class="note">Référence BC publiée (15 épisodes test) : net moyen <b class="${(b.net?.mean||0)<0?'bad':'ok'}">${signed(b.net?.mean,3,' %')}</b> · CVaR 5% ${signed(b.net?.cvar_5,3,' %')} · drawdown ${fmt(b.drawdown?.mean,3)} % · ${bc.model_params||'—'} params.</div><div class="small" style="margin-top:7px">La comparaison PPO / BC sur les mêmes épisodes s'affichera ici à la fin du run.</div>`;
    return;
  }
  $('comparison').innerHTML='<div class="note">Comparaison disponible à la fin du run.</div>';
}
function renderSystem(s){
  $('cpu').textContent=pct(s.cpu?.usage);$('load').textContent='load '+(s.cpu?.load||[]).join(' / ');
  $('mem').textContent=pct(s.mem?.pct);$('mem2').textContent=`${fmt(s.mem?.used_gb)} / ${fmt(s.mem?.total_gb)} Go`;
  $('gpu').textContent=pct(s.gpu?.busy);$('gpu2').textContent=`${fmt(s.gpu?.mem_used_gb,2)} / ${fmt(s.gpu?.mem_total_gb,2)} Go · ${s.gpu?.name||''}`;
  $('temp').textContent=s.gpu?.temp_c!=null?`${fmt(s.gpu.temp_c)}°C`:'—';
  $('procs').innerHTML=(s.processes||[]).map(r=>`<tr><td>${r.pid}</td><td class="num">${r.cpu}</td><td class="num">${r.mem}</td><td>${r.comm}</td></tr>`).join('');
  $('log').textContent=(s.log||[]).join('\n');$('log').scrollTop=$('log').scrollHeight;
}
function render(s){
  $('clock').textContent=s.time||'--:--:--';
  const p=s.progress||{};
  renderStatus(p);renderKpis(p);renderSummary(p);renderComparison(p);renderSystem(s);
}
async function tick(){
  try{
    const [sres,hres]=await Promise.all([
      fetch('/api/status',{cache:'no-store'}),
      fetch('/api/history',{cache:'no-store'}),
    ]);
    const s=await sres.json();const h=await hres.json();
    render(s);
    const phase=s.progress?.phase;
    const bcMetrics=['train_loss','val_loss','teacher_conditional'];
    if(phase==='training' && s.progress?.history?.length){
      if(!bcMetrics.includes(chart.metric)){chart.metric='val_loss';$('metric').value='val_loss';}
      chart.target=s.progress.teacher?.conditional_mean ?? s.progress.teacher_conditional ?? null;
      setHistory(s.progress.history);
    }else if(phase==='done' && s.progress?.results?.history?.length && !s.progress?.results?.test?.ppo){
      if(!bcMetrics.includes(chart.metric)){chart.metric='val_loss';$('metric').value='val_loss';}
      chart.target=s.progress.results.teacher?.conditional_mean ?? null;
      setHistory(s.progress.results.history);
    }else{
      chart.target=null;
      if(phase==='ppo' && bcMetrics.includes(chart.metric)){chart.metric='reward_mean';$('metric').value='reward_mean';}
      setHistory(h.history||[]);
    }
  }catch(e){$('phase').textContent='OFFLINE';}
}
initChart();tick();setInterval(tick,1500);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "MeteoraTraining/3.0"
    progress_path: pathlib.Path = DEFAULT_PROGRESS
    history_path: pathlib.Path = DEFAULT_HISTORY
    log_path: pathlib.Path = DEFAULT_LOG

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/status"):
            payload = status(self.progress_path, self.log_path)
            self._send(200, json.dumps(payload).encode(), "application/json")
            return
        if self.path.startswith("/api/history"):
            payload = {"history": read_history(self.history_path), "updated_at": time.time()}
            self._send(200, json.dumps(payload).encode(), "application/json")
            return
        if self.path in ("/", "/index.html"):
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain")

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--progress", type=pathlib.Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--history", type=pathlib.Path, default=DEFAULT_HISTORY)
    parser.add_argument("--log", type=pathlib.Path, default=DEFAULT_LOG)
    args = parser.parse_args()
    Handler.progress_path = args.progress
    Handler.history_path = args.history
    Handler.log_path = args.log
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"training dashboard on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
