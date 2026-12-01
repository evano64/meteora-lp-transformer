#!/usr/bin/env python3
"""Dashboard web local : generation dataset + debit disque + training."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
DATA_DIRS = [pathlib.Path("/data/meteora"), pathlib.Path("/home/legrandmonarqque/meteora-data")]
BYTES_PER_EPISODE = 87_000
LAST = {"t": None, "sizes": {}, "sectors": {}}

HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Meteora progress</title>
<style>
body{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,Menlo,monospace;margin:24px}
h1{font-size:20px;color:#58a6ff} h2{font-size:14px;color:#8b949e;margin-top:24px}
.cards{display:flex;gap:12px;flex-wrap:wrap}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;min-width:180px}
.card .v{font-size:22px;color:#3fb950}.card .l{font-size:11px;color:#8b949e}
table{width:100%;border-collapse:collapse;margin-top:8px;font-size:12px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #21262d}
th{color:#8b949e;font-weight:500}
.bar{background:#21262d;height:10px;border-radius:5px;overflow:hidden;min-width:120px}
.bar>div{height:100%;background:linear-gradient(90deg,#238636,#3fb950)}
canvas{background:#161b22;border:1px solid #30363d;border-radius:8px;margin-top:8px}
.small{color:#8b949e;font-size:11px}
</style></head><body>
<h1>Meteora — generation / disques / training</h1>
<div style="margin:8px 0 16px 0">
  <button onclick="ctl('pause')" style="padding:8px 14px;margin-right:8px">Pause training</button>
  <button onclick="ctl('resume')" style="padding:8px 14px">Reprendre</button>
  <span id="trainState" class="small" style="margin-left:12px"></span>
</div>
<div id="trainBanner" class="small" style="display:none;padding:10px 12px;margin-bottom:12px;border-radius:8px;background:#3d1d1d;color:#ffb3b3;border:1px solid #6e2c2c"></div>
<div class="cards" style="margin-bottom:10px">
 <div class="card"><div class="v" id="trainProg">—</div><div class="l">training iteration</div></div>
 <div class="card"><div class="v" id="trainEq">—</div><div class="l">best val equity (held-out)</div></div>
 <div class="card"><div class="v" id="trainScore">—</div><div class="l">best val score (ret - ½DD)</div></div>
 <div class="card"><div class="v" id="trainReps">—</div><div class="l">val repos / switches</div></div>
 <div class="card"><div class="v" id="trainEta">—</div><div class="l">training ETA</div></div>
</div>
<div class="bar" style="height:14px;margin-bottom:16px"><div id="trainBar" style="width:0%"></div></div>
<div class="cards">
 <div class="card"><div class="v" id="gen">—</div><div class="l">generation MB/s</div></div>
 <div class="card"><div class="v" id="hdd">—</div><div class="l">HDD write MB/s</div></div>
 <div class="card"><div class="v" id="ssd">—</div><div class="l">SSD write MB/s</div></div>
 <div class="card"><div class="v" id="total">—</div><div class="l">dataset total</div></div>
 <div class="card"><div class="v" id="eta">—</div><div class="l">ETA</div></div>
</div>
<canvas id="chart" width="900" height="120"></canvas>
<h2>Generations</h2><table id="genT"></table>
<h2>Shards</h2><div id="shards" class="small"></div>
<h2>Processus</h2><table id="procT"></table>
<h2>Training</h2><table id="trainT"></table>
<div class="small" id="ts"></div>
<script>
const hist={g:[],h:[],s:[]};
function fmt(n,u){if(n===null||n===undefined)return '—';let x=n;for(const z of ['B','KB','MB','GB','TB']){if(Math.abs(x)<1024||z==='TB')return x.toFixed(1)+z;x/=1024}return x.toFixed(1)+'TB'}
function pct(a,b){return b>0?Math.min(100,100*a/b):0}
function bar(p){return `<div class="bar"><div style="width:${p.toFixed(1)}%"></div></div>`}
function draw(){const c=document.getElementById('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 const all=[...hist.g,...hist.h,...hist.s];const m=Math.max(1,...all);
 const series=[['#3fb950',hist.g],['#f0883e',hist.h],['#58a6ff',hist.s]];
 for(const [col,arr] of series){if(arr.length<2)continue;x.strokeStyle=col;x.lineWidth=2;x.beginPath();
  arr.forEach((v,i)=>{const px=i/(arr.length-1)*(c.width-10)+5,py=c.height-5-(v/m)*(c.height-15);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()}}
async function ctl(cmd){try{await fetch('/api/train/'+cmd,{method:'POST'});}catch(e){};tick();}
async function tick(){try{const r=await fetch('/api/status');const d=await r.json();
 document.getElementById('trainState').textContent='training: '+d.train_state;
 const banner=document.getElementById('trainBanner');
 if(d.train_state==='stopped'){banner.style.display='block';banner.textContent='⚠️ Training arrêté : aucun process actif. Dernier checkpoint conservé. Le dashboard ne progresse plus tant qu\'un nouveau run n\'est pas lancé.';}
 else if(d.train_state==='paused'){banner.style.display='block';banner.style.background='#3d2f1d';banner.style.color='#ffd479';banner.textContent='⏸ Training en pause — clique sur Reprendre.';}
 else {banner.style.display='none';}
 const tr=(d.training||[])[0];
 if(tr){const total=tr.total_iterations||2000;const pct=Math.min(100,100*tr.iteration/total);
  document.getElementById('trainProg').textContent=tr.iteration+' / '+total;
  document.getElementById('trainBar').style.width=pct.toFixed(1)+'%';
  const ve=tr.val_equity, vs=tr.val_score, vr=tr.val_reps, vsw=tr.val_switches;
  document.getElementById('trainEq').textContent=ve!=null?Number(ve).toFixed(3):'—';
  document.getElementById('trainScore').textContent=vs!=null?Number(vs).toFixed(2):'—';
  document.getElementById('trainReps').textContent=vr!=null?(Number(vr).toFixed(1)+' / '+Number(vsw??0).toFixed(1)):'—';
  document.getElementById('trainEta').textContent=tr.eta_s?Math.round(tr.eta_s/60)+' min':'—';
 }
 document.getElementById('gen').textContent=(d.speed.gen_mbps).toFixed(1);
 document.getElementById('hdd').textContent=(d.speed.hdd_mbps).toFixed(1);
 document.getElementById('ssd').textContent=(d.speed.ssd_mbps).toFixed(1);
 document.getElementById('total').textContent=fmt(d.generation.reduce((a,g)=>a+g.size,0));
 const etas=d.generation.map(g=>g.eta_s).filter(x=>x>0);document.getElementById('eta').textContent=etas.length?Math.min(...etas).toFixed(0)+' min':'—';
 hist.g.push(d.speed.gen_mbps);hist.h.push(d.speed.hdd_mbps);hist.s.push(d.speed.ssd_mbps);
 for(const k of ['g','h','s'])if(hist[k].length>120)hist[k].shift();draw();
 let h='<tr><th>run</th><th>taille</th><th>%</th><th>episodes</th><th>MB/s</th><th>ETA</th><th></th></tr>';
 for(const g of d.generation){h+=`<tr><td>${g.name}</td><td>${fmt(g.size)} / ${fmt(g.target)}</td><td>${g.pct.toFixed(1)}%</td><td>${g.episodes_est.toFixed(0)} / ${g.target_episodes}</td><td>${g.mbps.toFixed(1)}</td><td>${g.eta_s>0?Math.round(g.eta_s/60)+' min':'—'}</td><td>${bar(g.pct)}</td></tr>`}
 document.getElementById('genT').innerHTML=h;
 let s='';for(const sh of d.shards.slice(0,64))s+=`<span style="display:inline-block;margin:2px 6px 2px 0">${sh.name} ${sh.pct.toFixed(0)}%</span>`;
 document.getElementById('shards').innerHTML=s;
 h='<tr><th>pid</th><th>elapsed</th><th>cpu</th><th>mem</th><th>cmd</th></tr>';
 for(const p of d.processes)h+=`<tr><td>${p.pid}</td><td>${p.elapsed}</td><td>${p.cpu}%</td><td>${p.mem}%</td><td>${p.cmd}</td></tr>`;
 document.getElementById('procT').innerHTML=h||'<tr><td>aucun</td></tr>';
 h='<tr><th>run</th><th>phase</th><th>iter</th><th>val eq</th><th>val score</th><th>val DD</th><th>val pos</th><th>ETA</th></tr>';
 for(const t of d.training)h+=`<tr><td>${t.name}</td><td>${t.phase}</td><td>${t.iteration}</td><td>${t.val_equity!=null?Number(t.val_equity).toFixed(3):'—'}</td><td>${t.val_score!=null?Number(t.val_score).toFixed(2):'—'}</td><td>${t.val_dd_pct!=null?Number(t.val_dd_pct).toFixed(1)+'%':'—'}</td><td>${t.val_positive_pct!=null?Number(t.val_positive_pct).toFixed(0)+'%':'—'}</td><td>${t.eta_s}s</td></tr>`;
 document.getElementById('trainT').innerHTML=h||'<tr><td>aucun</td></tr>';
 document.getElementById('ts').textContent='maj '+d.now+' | HDD '+fmt(d.disks.hdd.used)+'/'+fmt(d.disks.hdd.total)+' | SSD '+fmt(d.disks.ssd.used)+'/'+fmt(d.disks.ssd.total);
 }catch(e){document.getElementById('ts').textContent='erreur: '+e}}
tick();setInterval(tick,2000);
</script></body></html>"""


def train_pid():
    out = cmd_out(["ps", "-eo", "pid=,cmd="])
    for line in out.splitlines():
        line = line.strip()
        if "scripts/train_portfolio_ppo.py" in line and "python" in line and "pgrep" not in line and "bash -c" not in line:
            try:
                return int(line.split(None, 1)[0])
            except Exception:
                pass
    return None


def train_state():
    pid = train_pid()
    if pid is None:
        return "stopped"
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("State:"):
                st = line.split()[1]
                return "paused" if st in ("T", "t") else "running"
    except Exception:
        return "unknown"
    return "unknown"


def cmd_out(cmd, timeout=10):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout)
    except Exception:
        return ""


def sectors_written(dev: str) -> int:
    try:
        for line in open("/proc/diskstats"):
            parts = line.split()
            if len(parts) > 9 and parts[2] == dev:
                return int(parts[9])
    except Exception:
        pass
    return 0


def gen_dirs():
    out = []
    for base in DATA_DIRS:
        if not base.exists():
            continue
        for d in sorted(base.glob("synthetic_v2_*")):
            if d.is_dir():
                out.append(d)
    return out


def gen_target(d: pathlib.Path) -> int:
    plan = d / "plan.json"
    if plan.exists():
        try:
            return int(json.loads(plan.read_text()).get("episodes_requested", 0))
        except Exception:
            return 0
    return 0


def collect():
    now = time.time()
    sizes = {}
    shards = []
    generation = []
    for d in gen_dirs():
        total = 0
        target_ep = gen_target(d)
        dshards = sorted(d.glob("shard_*"))
        for s in dshards:
            f = s / "bars.jsonl"
            sz = f.stat().st_size if f.exists() else 0
            total += sz
            shards.append({"name": f"{d.name}/{s.name}", "size": sz, "target": 0, "pct": 0.0})
        target = target_ep * BYTES_PER_EPISODE
        per_shard = target / max(1, len(dshards))
        for sh in shards[-len(dshards):] if dshards else []:
            sh["target"] = per_shard
            sh["pct"] = 100.0 * sh["size"] / per_shard if per_shard else 0.0
        sizes[str(d)] = total
        generation.append({
            "name": d.name, "size": total, "target": target,
            "pct": 100.0 * total / target if target else 0.0,
            "episodes_est": total / BYTES_PER_EPISODE,
            "target_episodes": target_ep,
            "shards": len(dshards),
        })
    cur_sectors = {"sda": sectors_written("sda"), "nvme0n1": sectors_written("nvme0n1")}
    dt = (now - LAST["t"]) if LAST["t"] else 0
    gen_mbps = 0.0
    if dt > 0 and LAST["sizes"]:
        delta = sum(sizes.values()) - sum(LAST["sizes"].values())
        gen_mbps = max(0.0, delta / dt / 1e6)
    hdd_mbps = ssd_mbps = 0.0
    if dt > 0 and LAST["sectors"]:
        hdd_mbps = max(0.0, (cur_sectors["sda"] - LAST["sectors"].get("sda", cur_sectors["sda"])) * 512 / dt / 1e6)
        ssd_mbps = max(0.0, (cur_sectors["nvme0n1"] - LAST["sectors"].get("nvme0n1", cur_sectors["nvme0n1"])) * 512 / dt / 1e6)
    for g in generation:
        old = LAST["sizes"].get(str(next((d for d in gen_dirs() if d.name == g["name"]), pathlib.Path())), g["size"])
        g["mbps"] = max(0.0, (g["size"] - old) / dt / 1e6) if dt > 0 else 0.0
        g["eta_s"] = (g["target"] - g["size"]) / max(g["mbps"] * 1e6, 1) if g["mbps"] > 0 and g["target"] > g["size"] else 0.0
        g["episodes_est"] = g["size"] / BYTES_PER_EPISODE
    # processes
    processes = []
    ps = cmd_out(["ps", "-eo", "pid,etimes,pcpu,pmem,cmd", "--sort=-pcpu"])
    for line in ps.splitlines()[1:]:
        if any(k in line for k in ("generate_synthetic_v2", "train_", "finetune", "evaluate_selected", "train_ppo")):
            p = line.split(None, 4)
            if len(p) == 5:
                pid, et, cpu, mem, cmd = p
                h, rem = divmod(int(et), 3600); m, s = divmod(rem, 60)
                processes.append({"pid": pid, "elapsed": f"{h:02d}:{m:02d}:{s:02d}", "cpu": cpu, "mem": mem, "cmd": cmd[:100]})
    # training
    training = []
    for p in ROOT.glob("runs/**/progress.json"):
        try:
            if now - p.stat().st_mtime > 12 * 3600:
                continue
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("val_equity") is None:
            bp = p.parent / "best.json"
            if bp.exists():
                try:
                    b = json.loads(bp.read_text()); v = b.get("val") or b
                    d.update({"val_equity": v.get("equity"), "val_score": v.get("score"),
                              "val_ret_pct": v.get("ret_pct"), "val_dd_pct": v.get("dd_pct"),
                              "val_positive_pct": v.get("positive_pct"),
                              "val_reps": v.get("reps"), "val_switches": v.get("switches")})
                except Exception:
                    pass
        it = int(d.get("iteration") or 0); elapsed = float(d.get("elapsed_s") or 0)
        total = int(d.get("total_iterations") or 2000)
        eta = ((total - it) * elapsed / it) if it > 0 and total > it else 0
        training.append({"name": p.parent.name, "phase": d.get("phase"), "iteration": d.get("iteration"),
                         "epoch": d.get("epoch"), "elapsed_s": round(elapsed),
                         "eta_s": round(eta),
                         "total_iterations": total,
                         "mean_equity": d.get("mean_equity"), "mean_reps": d.get("mean_reps"),
                         "mean_switches": d.get("mean_switches"), "mean_out": d.get("mean_out"),
                         "val_equity": d.get("val_equity"), "val_score": d.get("val_score"),
                         "val_ret_pct": d.get("val_ret_pct"), "val_dd_pct": d.get("val_dd_pct"),
                         "val_positive_pct": d.get("val_positive_pct"),
                         "val_reps": d.get("val_reps"), "val_switches": d.get("val_switches"),
                         "policy_loss": d.get("policy_loss"), "mtime": p.stat().st_mtime})
    training.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    # disks
    hdd = shutil.disk_usage("/data/meteora") if pathlib.Path("/data/meteora").exists() else shutil.disk_usage("/")
    ssd = shutil.disk_usage("/")
    LAST.update({"t": now, "sizes": sizes, "sectors": cur_sectors})
    return {
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
        "speed": {"gen_mbps": gen_mbps, "hdd_mbps": hdd_mbps, "ssd_mbps": ssd_mbps},
        "generation": generation, "shards": shards, "processes": processes,
        "training": training,
        "train_pid": train_pid(),
        "train_state": train_state(),
        "disks": {
            "hdd": {"used": hdd.used, "total": hdd.total, "free": hdd.free},
            "ssd": {"used": ssd.used, "total": ssd.total, "free": ssd.free},
        },
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body = json.dumps(collect()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path in ("/", "/index.html"):
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path in ("/api/train/pause", "/api/train/resume"):
            pid = train_pid()
            if pid is None:
                body = json.dumps({"ok": False, "state": "stopped"}).encode()
            else:
                try:
                    os.kill(pid, signal.SIGSTOP if self.path.endswith("pause") else signal.SIGCONT)
                    body = json.dumps({"ok": True, "state": train_state()}).encode()
                except Exception as e:
                    body = json.dumps({"ok": False, "error": str(e)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404); self.end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
