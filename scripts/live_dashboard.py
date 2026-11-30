"""Dashboard live : prix 2 s, ranges LP, HODL et LP vs HODL."""

from __future__ import annotations

import json
import pathlib
import time

from flask import Flask, jsonify

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "live_paper"
STATUS = RUN / "status.json"
TICKER = RUN / "ticker.json"
app = Flask(__name__)


def read_json(path: pathlib.Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


@app.route("/api/status")
def api_status():
    return jsonify(read_json(STATUS))


@app.route("/api/ticker")
def api_ticker():
    return jsonify(read_json(TICKER))


@app.route("/")
def index():
    return HTML


HTML = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LP Live — top 10 Meteora</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root { --bg:#0b1020; --panel:#131a2e; --line:#26314d; --text:#e7ecf7; --muted:#8b97b2; --green:#35d49a; --red:#ff6b7a; --blue:#6ea8ff; --yellow:#f7c948; }
* { box-sizing:border-box; }
body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
header { padding:16px 22px; border-bottom:1px solid var(--line); display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
h1 { font-size:18px; margin:0; }
.badge { font-size:12px; padding:4px 9px; border-radius:999px; border:1px solid var(--line); color:var(--muted); }
.badge.run { color:var(--green); border-color:#1f6b52; background:#0c2a22; }
.badge.done { color:var(--blue); border-color:#274b7a; background:#0c1a2a; }
main { padding:16px 22px 40px; max-width:1600px; margin:0 auto; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:10px; margin-bottom:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.card .label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.6px; }
.card .value { font-size:21px; margin-top:5px; font-variant-numeric:tabular-nums; }
.card .sub { color:var(--muted); font-size:10px; margin-top:3px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; margin-bottom:14px; }
.panel h2 { font-size:12px; margin:0 0 8px; color:var(--muted); text-transform:uppercase; letter-spacing:.4px; }
table { width:100%; border-collapse:collapse; font-size:11px; font-variant-numeric:tabular-nums; }
th,td { padding:6px 7px; border-bottom:1px solid var(--line); text-align:right; }
th:first-child,td:first-child { text-align:left; }
th { color:var(--muted); font-weight:500; position:sticky; top:0; background:var(--panel); }
.green{color:var(--green)} .red{color:var(--red)} .muted{color:var(--muted)} .yellow{color:var(--yellow)}
.charts { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media(max-width:1000px){ .charts{grid-template-columns:1fr;} }
.chartbox { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.chartbox .title { display:flex; justify-content:space-between; gap:8px; font-size:12px; margin-bottom:6px; }
.chartbox .title b { font-weight:600; }
.chartbox .meta { color:var(--muted); font-size:10px; }
.chartbox .canvas { height:170px; }
.note { background:#0f1628; border:1px solid var(--line); border-radius:9px; padding:9px 11px; color:var(--muted); font-size:11px; margin-bottom:12px; line-height:1.5; }
footer { color:var(--muted); font-size:11px; padding:0 22px 24px; max-width:1600px; margin:0 auto; }
</style>
</head>
<body>
<header>
  <h1>LP Live · top 10 Meteora</h1>
  <span id="state" class="badge">—</span>
  <span id="clock" class="muted" style="font-size:11px"></span>
</header>
<main>
  <div class="note">
    <b>100 $ / token.</b> Dashboard interrogé toutes les 2 s ; prix Meteora actualisés dès que l'API répond (quelques secondes) ; décisions du modèle toutes les 5 min. <b>HODL</b> = 50 % SOL / 50 % token + gas, sans LP. <b>LP vs HODL</b> = equity − HODL. Le range est la bande sur le graphe (prix bas → haut). Les bins sont rafraichis pour les frais, pas pour l'IL ; pas de flux add/remove/swap entre snapshots.
  </div>
  <div class="cards">
    <div class="card"><div class="label">Capital</div><div class="value" id="total">—</div><div class="sub" id="initial">—</div></div>
    <div class="card"><div class="label">PnL total</div><div class="value" id="pnl">—</div><div class="sub">vs 100 $ / token</div></div>
    <div class="card"><div class="label">HODL sans LP</div><div class="value" id="hodl">—</div><div class="sub">50/50 + gas</div></div>
    <div class="card"><div class="label">LP vs HODL</div><div class="value" id="lp_pnl">—</div><div class="sub">frais − IL − coûts</div></div>
    <div class="card"><div class="label">Cycle</div><div class="value" id="cycle">—</div><div class="sub" id="eta">—</div></div>
    <div class="card"><div class="label">Positions</div><div class="value" id="positions">—</div><div class="sub">ouvertes</div></div>
    <div class="card"><div class="label">Frais</div><div class="value" id="fees">—</div><div class="sub">cumulés</div></div>
  </div>
  <div class="panel">
    <h2>Tokens</h2>
    <table>
      <thead><tr><th>Token</th><th>Prix</th><th>Action</th><th>Range (prix)</th><th>Largeur</th><th>In-range</th><th>Equity</th><th>HODL</th><th>LP vs HODL</th><th>Frais</th><th>Repos</th><th>Chute</th></tr></thead>
      <tbody id="rows"><tr><td colspan="12" class="muted">initialisation…</td></tr></tbody>
    </table>
  </div>
  <div class="charts" id="charts"></div>
</main>
<footer id="footer">—</footer>
<script>
const $=id=>document.getElementById(id);
let statusData={}, tickerData={}, localHistory=[];
const chartMap={};
const fmt=(v,d=2)=>(v===null||v===undefined||Number.isNaN(Number(v)))?"—":Number(v).toFixed(d);
const money=v=>(v>=0?"+":"")+fmt(v,2)+" $";
const signedPct=v=>((v>=0?"+":"")+fmt(v,2)+" %");

async function loadStatus(){ try{ statusData=await (await fetch('/api/status')).json(); render(); }catch(e){} }
async function loadTicker(){
  try{
    tickerData=await (await fetch('/api/ticker')).json();
    if(!localHistory.length && Array.isArray(tickerData.history)) localHistory=tickerData.history.slice(-900);
    const last=localHistory[localHistory.length-1];
    if(tickerData.t && (!last || last.t!==tickerData.t)) localHistory.push({t:tickerData.t,tokens:tickerData.tokens||[]});
    if(localHistory.length>900) localHistory=localHistory.slice(-900);
    render();
  }catch(e){}
}

function statusToken(name){ return (statusData.tokens||[]).find(t=>t.name===name)||{}; }
function tickerTokens(){ return tickerData.tokens && tickerData.tokens.length ? tickerData.tokens : (statusData.tokens||[]); }

function render(){
  const tk=tickerTokens();
  const running=statusData.running;
  $('state').textContent=running?'LIVE':(statusData.cycle?'TERMINÉ':'EN ATTENTE');
  $('state').className='badge '+(running?'run':'done');
  $('clock').textContent=tickerData.t?`maj ${new Date(tickerData.t*1000).toLocaleTimeString()}`:'';
  const total=tk.reduce((a,t)=>a+Number(t.equity_usd||0),0);
  const hodl=tk.reduce((a,t)=>a+Number(t.hodl_usd||0),0);
  const initial=Number(statusData.total_initial_usd||100*tk.length||0);
  $('total').textContent=tk.length?fmt(total,2)+' $':'—';
  $('initial').textContent=initial?`initial ${fmt(initial,2)} $`:'';
  const pnl=total-initial;
  $('pnl').textContent=tk.length?money(pnl):'—'; $('pnl').className='value '+(pnl>=0?'green':'red');
  $('hodl').textContent=tk.length?fmt(hodl,2)+' $':'—';
  const lp=total-hodl;
  $('lp_pnl').textContent=tk.length?money(lp):'—'; $('lp_pnl').className='value '+(lp>=0?'green':'red');
  $('cycle').textContent=statusData.cycle!==undefined?`${statusData.cycle}/${statusData.cycles}`:'—';
  $('eta').textContent=running&&statusData.ends_at?`fin ${new Date(statusData.ends_at*1000).toLocaleTimeString()}`:'';
  $('positions').textContent=tk.filter(t=>t.has_position||statusToken(t.name).has_position).length;
  $('fees').textContent=fmt(tk.reduce((a,t)=>a+Number(t.fees_usd||0),0),2)+' $';
  const rows=$('rows'); rows.innerHTML='';
  for(const t of tk){
    const s=statusToken(t.name);
    const has=t.has_position||s.has_position;
    const range=has?(t.lower_price!=null?`${fmt(t.lower_price,8)} → ${fmt(t.upper_price,8)}`:`${s.lower??'?'} → ${s.upper??'?'}`):'—';
    const rp=has?`${fmt(t.range_pct,2)} % · ${t.bins??s.bins??'?'} bins`:'—';
    const inRange=has && t.lower_price!=null && t.upper_price!=null
      ? (Number(t.price)>=Number(t.lower_price) && Number(t.price)<=Number(t.upper_price))
      : Boolean(s.in_range);
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${t.name}</td><td>${fmt(t.price,8)}</td><td>${s.last_action||'—'}</td>`+
      `<td>${range}</td><td>${rp}</td><td class="${inRange?'green':'muted'}">${inRange?'oui':'non'}</td>`+
      `<td>${fmt(t.equity_usd,2)} $</td><td>${fmt(t.hodl_usd,2)} $</td>`+
      `<td class="${Number(t.lp_pnl_usd)>=0?'green':'red'}">${money(Number(t.lp_pnl_usd||0))}</td>`+
      `<td>${fmt(t.fees_usd,2)} $</td><td>${s.repositions??'—'}</td><td class="${s.chute?'yellow':'muted'}">${s.chute?'oui':'non'}</td>`;
    rows.appendChild(tr);
  }
  if(!tk.length) rows.innerHTML='<tr><td colspan="12" class="muted">initialisation…</td></tr>';
  $('footer').textContent=`${statusData.model||''} · ${statusData.note||''}`;
  drawCharts();
}

function drawCharts(){
  const history=localHistory;
  const tokens=tickerData.tokens||[];
  if(!history.length||!tokens.length) return;
  const container=$('charts');
  for(const t of tokens){
    let box=document.getElementById('box_'+t.name);
    if(!box){
      box=document.createElement('div'); box.className='chartbox'; box.id='box_'+t.name;
      box.innerHTML=`<div class="title"><b>${t.name}</b><span class="meta" id="meta_${t.name}"></span></div><div class="canvas"><canvas id="chart_${t.name}"></canvas></div>`;
      container.appendChild(box);
    }
    const prices=[]; const lowers=[]; const uppers=[]; const labels=[];
    for(const h of history){
      const row=(h.tokens||[]).find(x=>x.name===t.name);
      labels.push(new Date(h.t*1000).toLocaleTimeString());
      prices.push(row?row.price:null);
      lowers.push(row && row.has_position ? row.lower_price : null);
      uppers.push(row && row.has_position ? row.upper_price : null);
    }
    const meta=$('meta_'+t.name);
    meta.textContent=`${fmt(t.price,8)} · ${t.has_position?`bande ${fmt(t.lower_price,8)} → ${fmt(t.upper_price,8)} · ${fmt(t.range_pct,2)} % / ${t.bins} bins`:'pas de position'}`;
    if(chartMap[t.name]){
      const c=chartMap[t.name]; c.data.labels=labels; c.data.datasets[0].data=prices; c.data.datasets[1].data=lowers; c.data.datasets[2].data=uppers; c.update('none'); continue;
    }
    chartMap[t.name]=new Chart($('chart_'+t.name),{
      type:'line',
      data:{labels,datasets:[
        {label:'prix',data:prices,borderColor:'#6ea8ff',backgroundColor:'rgba(110,168,255,.08)',borderWidth:1.8,pointRadius:0,tension:.2,fill:false},
        {label:'bas range',data:lowers,borderColor:'rgba(0,0,0,0)',pointRadius:0,fill:false},
        {label:'range',data:uppers,borderColor:'rgba(0,0,0,0)',backgroundColor:'rgba(53,212,154,.18)',pointRadius:0,fill:'-1'}
      ]},
      options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},
        plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${fmt(c.parsed.y,8)}`}}},
        scales:{x:{ticks:{color:'#8b97b2',maxTicksLimit:6,font:{size:9}},grid:{color:'rgba(38,49,77,.4)'}},
                y:{ticks:{color:'#8b97b2',font:{size:9}},grid:{color:'rgba(38,49,77,.4)'}}}}
    });
  }
}
loadStatus(); loadTicker(); setInterval(loadTicker,2000); setInterval(loadStatus,5000);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False, use_reloader=False, threaded=True)
