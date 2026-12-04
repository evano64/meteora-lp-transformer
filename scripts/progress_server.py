#!/usr/bin/env python3
"""Dashboard ops : runs d'entrainement, process, GPU/RAM, dataset, disques."""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
DATA_DIRS = [pathlib.Path("/data/meteora"), pathlib.Path("/home/legrandmonarqque/meteora-data")]
BYTES_PER_EPISODE = 87_000
LAST = {"t": None, "sizes": {}, "sectors": {}, "cpu": None, "proc": {}}
RUN_GLOB = "runs/**/progress.json"
STATUS_GLOB = "runs/**/status.json"


def cmd_out(cmd, timeout=10):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout)
    except Exception:
        return ""


def running_runs():
    out = {}
    ps = cmd_out(["ps", "-eo", "pid=,stat=,cmd="])
    for line in ps.splitlines():
        if "python" not in line or "bash -c" in line:
            continue
        if not any(k in line for k in ("train_portfolio_ppo.py", "train_general.py",
                                       "train_rl_v2.py", "train_ppo_fidelity")):
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, stat, cmd = parts
        m = re.search(r"--out(?:dir)?[= ]+(\S+)", cmd)
        if m:
            name = pathlib.Path(m.group(1)).name
        else:
            name = pathlib.Path(cmd.split()[1]).stem if len(cmd.split()) > 1 else f"pid{pid}"
        state = "paused" if stat.startswith("T") else "running"
        mw = re.search(r"--(env-workers|n-workers)[= ]+(\d+)", cmd)
        workers = int(mw.group(2)) if mw else None
        out[name] = {"pid": int(pid), "state": state, "cmd": cmd, "workers": workers}
    return out


def proc_state(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("State:"):
                st = line.split()[1]
                return "paused" if st in ("T", "t") else "running"
    except Exception:
        pass
    return "unknown"


def best_info(run_dir: pathlib.Path):
    bp = run_dir / "best.json"
    if not bp.exists():
        return None, None
    try:
        b = json.loads(bp.read_text())
        v = b.get("val") or b
        return v, b.get("iteration")
    except Exception:
        return None, None


def _fmt_ts(ts):
    try:
        return time.strftime("%m-%d %H:%M:%S", time.localtime(float(ts)))
    except Exception:
        return "—"


def training_runs(now):
    runs = running_runs()
    out = []
    seen = set()
    for p in ROOT.glob(RUN_GLOB):
        d = p.parent
        if d.name in seen:
            continue
        try:
            if now - p.stat().st_mtime > 7 * 86400:
                continue
            raw = json.loads(p.read_text())
        except Exception:
            continue
        seen.add(d.name)
        r = runs.get(d.name, {})
        state = r.get("state")
        if state is None:
            state = "done" if (d / "done.json").exists() else "stopped"
        it = int(raw.get("iteration") or 0)
        total = int(raw.get("total_iterations") or 2000)
        elapsed = float(raw.get("elapsed_s") or 0)
        eta = ((total - it) * elapsed / it) if state == "running" and it > 0 and total > it else 0
        best, best_it = best_info(d)
        val = raw
        if raw.get("val_equity") is None and best:
            val = dict(raw)
            for k in ("equity", "score", "ret_pct", "dd_pct", "positive_pct",
                      "reps", "switches", "hedged"):
                val[f"val_{k}"] = best.get(k)
        out.append({
            "name": d.name, "kind": "portfolio", "phase": raw.get("phase"),
            "status": state, "pid": r.get("pid"), "iteration": it,
            "total_iterations": total, "pct": 100.0 * it / max(total, 1),
            "elapsed_s": elapsed, "eta_s": eta,
            "val_equity": val.get("val_equity"), "val_ret_pct": val.get("val_ret_pct"),
            "val_dd_pct": val.get("val_dd_pct"), "val_score": val.get("val_score"),
            "val_positive_pct": val.get("val_positive_pct"),
            "val_reps": val.get("val_reps"), "val_switches": val.get("val_switches"),
            "val_hedged": val.get("val_hedged"),
            "val_net_t5": val.get("val_net_t5_pct"),
            "train_net_t5": raw.get("train_net_t5_pct"),
            "train_equity": raw.get("mean_equity"), "train_hedged": raw.get("mean_hedged"),
            "train_reps": raw.get("mean_reps"), "train_switches": raw.get("mean_switches"),
            "train_out": raw.get("mean_out"), "policy_loss": raw.get("policy_loss"),
            "best_iteration": best_it, "best_equity": (best or {}).get("equity"),
            "best_score": (best or {}).get("score"),
            "best_net_t5": (best or {}).get("net_t5_pct"),
            "params": raw.get("params") or (best or {}).get("params"),
            "batch": raw.get("batch"), "workers": r.get("workers"),
            "mtime": p.stat().st_mtime,
        })
    # train_general status.json (837k pipeline)
    for p in ROOT.glob(STATUS_GLOB):
        d = p.parent
        if d.name in seen:
            continue
        try:
            if now - p.stat().st_mtime > 7 * 86400:
                continue
            raw = json.loads(p.read_text())
        except Exception:
            continue
        seen.add(d.name)
        r = runs.get(d.name, {})
        fresh = (now - p.stat().st_mtime) < 120
        state = r.get("state") or ("running" if (raw.get("running") and fresh) else "stopped")
        it = int(raw.get("iteration") or 0)
        total = int(raw.get("iterations") or 1)
        last = raw.get("last") or {}
        out.append({
            "name": d.name, "kind": "general", "phase": "ppo", "status": state,
            "pid": r.get("pid"), "iteration": it, "total_iterations": total,
            "pct": 100.0 * it / max(total, 1),
            "elapsed_s": float(raw.get("elapsed_s") or 0),
            "eta_s": float(raw.get("eta_s") or 0),
            "val_equity": None, "val_ret_pct": last.get("net_pct_median"),
            "val_dd_pct": last.get("max_drawdown_pct_mean"),
            "val_score": None, "val_positive_pct": None,
            "val_reps": last.get("repositions_mean"),
            "val_switches": None, "val_hedged": last.get("hedged_return_mean"),
            "val_net_t5": None, "train_net_t5": None, "best_net_t5": None,
            "train_equity": None, "train_hedged": last.get("hedged_return_mean"),
            "train_reps": last.get("repositions_mean"), "train_switches": None,
            "train_out": None, "policy_loss": last.get("policy_loss"),
            "best_iteration": None, "best_equity": None,
            "best_score": raw.get("best_pnl_pct_median"),
            "params": raw.get("params"), "batch": raw.get("n_envs"),
            "workers": r.get("workers") or raw.get("n_workers"),
            "mtime": p.stat().st_mtime,
            "pnl_median": last.get("pnl_pct_median"),
            "net_median": last.get("net_pct_median"),
        })
    out.sort(key=lambda x: (0 if x["status"] in ("running", "paused") else 1,
                            -float(x.get("mtime") or 0)))
    return out


def gpu_stats():
    out = {"gpu_pct": None, "vram_used": None, "vram_total": None}
    for p in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        try:
            out["gpu_pct"] = int(pathlib.Path(p).read_text().strip())
            base = pathlib.Path(p).parent
            if (base / "mem_info_vram_used").exists():
                out["vram_used"] = int((base / "mem_info_vram_used").read_text().strip())
                out["vram_total"] = int((base / "mem_info_vram_total").read_text().strip())
            break
        except Exception:
            pass
    return out


def cpu_times():
    try:
        parts = open("/proc/stat").readline().split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + vals[4]
        return idle, sum(vals)
    except Exception:
        return 0, 0


def proc_ticks(pid):
    try:
        parts = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
        return int(parts[13]) + int(parts[14])
    except Exception:
        return 0


def system_stats():
    total = avail = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except Exception:
        pass
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0, 0, 0)
    return {"load1": load[0], "load5": load[1], "cores": os.cpu_count() or 1,
            "ram_total": total, "ram_used": max(0, total - avail)}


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
        generation.append({"name": d.name, "size": total, "target": target,
                           "pct": 100.0 * total / target if target else 0.0,
                           "episodes_est": total / BYTES_PER_EPISODE,
                           "target_episodes": target_ep, "shards": len(dshards)})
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

    processes = []
    ps = cmd_out(["ps", "-eo", "pid,etimes,pcpu,pmem,rss,stat,cmd", "--sort=-pcpu"])
    for line in ps.splitlines()[1:]:
        if "bash -c" in line:
            continue
        if any(k in line for k in ("train_portfolio_ppo", "train_general", "train_rl_v2",
                                   "train_ppo_fidelity", "eval_portfolio", "eval_real_per_pool",
                                   "generate_synthetic_v2", "progress_server", "cloudflared",
                                   "inference_dashboard", "live_dashboard", "live_paper",
                                   "dashboard_hypr")):
            if "bash -c" in line and "train_" in line:
                continue
            p = line.split(None, 6)
            if len(p) < 7:
                continue
            pid, et, cpu, mem, rss, stat, cmd = p
            h, rem = divmod(int(et), 3600); m, s = divmod(rem, 60)
            processes.append({"pid": pid, "elapsed": f"{h:02d}:{m:02d}:{s:02d}",
                              "cpu": cpu, "mem": mem, "rss_mb": int(rss) // 1024,
                              "state": "paused" if stat.startswith("T") else "running",
                              "cmd": cmd[:120]})

    idle, total_cpu = cpu_times()
    cpu_pct = None
    if LAST.get("cpu") is not None and dt > 0:
        idle0, total0 = LAST["cpu"]
        dtot = total_cpu - total0
        didle = idle - idle0
        if dtot > 0:
            cpu_pct = max(0.0, min(100.0, 100.0 * (1.0 - didle / dtot)))
    LAST["cpu"] = (idle, total_cpu)
    clk = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    new_proc = {}
    for p in processes:
        try:
            ticks = proc_ticks(int(p["pid"]))
            old = LAST["proc"].get(int(p["pid"]))
            if old is not None and dt > 0:
                p["cpu_now"] = round(max(0.0, 100.0 * (ticks - old) / clk / dt), 1)
            else:
                p["cpu_now"] = None
            new_proc[int(p["pid"])] = ticks
        except Exception:
            p["cpu_now"] = None
    LAST["proc"] = new_proc
    training = training_runs(now)
    primary = training[0] if training else None
    hdd = shutil.disk_usage("/data/meteora") if pathlib.Path("/data/meteora").exists() else shutil.disk_usage("/")
    ssd = shutil.disk_usage("/")
    LAST.update({"t": now, "sizes": sizes, "sectors": cur_sectors})
    return {
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
        "speed": {"gen_mbps": gen_mbps, "hdd_mbps": hdd_mbps, "ssd_mbps": ssd_mbps},
        "generation": generation, "shards": shards, "processes": processes,
        "training": training, "primary": primary,
        "train_pid": primary.get("pid") if primary else None,
        "train_state": primary.get("status") if primary else "stopped",
        "gpu": gpu_stats(), "system": {**system_stats(), "cpu_pct": cpu_pct},
        "disks": {
            "hdd": {"used": hdd.used, "total": hdd.total, "free": hdd.free},
            "ssd": {"used": ssd.used, "total": ssd.total, "free": ssd.free},
        },
    }


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Meteora ops</title>
<style>
body{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,Menlo,monospace;margin:20px}
h1{font-size:20px;color:#58a6ff} h2{font-size:13px;color:#8b949e;margin:22px 0 8px}
.cards{display:flex;gap:10px;flex-wrap:wrap}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 12px;min-width:150px}
.card .v{font-size:19px;color:#3fb950}.card .l{font-size:10px;color:#8b949e}
.top{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0 14px}
.pill{padding:4px 9px;border-radius:12px;background:#21262d;font-size:12px}
.running{color:#3fb950}.paused{color:#ffd479}.stopped{color:#ff7b72}.done{color:#58a6ff}
.runs{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}
.run{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px}
.run.running{border-color:#238636}.run.paused{border-color:#9e6a03}.run.stopped{border-color:#6e2c2c}
.run .head{display:flex;justify-content:space-between;gap:8px;align-items:center}
.run .name{font-weight:700;color:#e6edf3;font-size:13px}.run .meta{font-size:10px;color:#8b949e}
.badge{padding:2px 7px;border-radius:10px;font-size:10px;background:#21262d}
.kv{display:grid;grid-template-columns:1fr 1fr;gap:2px 12px;font-size:11px;margin-top:8px}
.kv span{color:#8b949e}.kv b{color:#c9d1d9;font-weight:500}
.bar{background:#21262d;height:10px;border-radius:5px;overflow:hidden;min-width:100px}
.bar>div{height:100%;background:linear-gradient(90deg,#238636,#3fb950)}
table{width:100%;border-collapse:collapse;margin-top:6px;font-size:11px}
th,td{text-align:left;padding:4px 7px;border-bottom:1px solid #21262d;vertical-align:top}
th{color:#8b949e;font-weight:500}
.small{color:#8b949e;font-size:10px}
canvas{background:#161b22;border:1px solid #30363d;border-radius:8px;margin-top:8px;max-width:100%}
button{padding:6px 10px;background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:6px}
button:hover{background:#30363d}
</style></head><body>
<h1>Meteora — ops dashboard</h1>
<div class="top">
  <span id="primaryPill" class="pill">—</span>
  <span id="gpuPill" class="pill">GPU —</span>
  <span id="cpuPill" class="pill">CPU —</span>
  <span id="ramPill" class="pill">RAM —</span>
  <button onclick="ctl('pause')">Pause</button>
  <button onclick="ctl('resume')">Reprendre</button>
</div>
<div class="cards" id="sysCards"></div>
<h2>Runs d'entrainement</h2>
<div class="runs" id="runs"></div>
<h2>Processus</h2><table id="procT"></table>
<h2>Dataset</h2><table id="genT"></table><div id="shards" class="small"></div>
<canvas id="chart" width="1000" height="120"></canvas>
<div class="small" id="ts"></div>
<script>
const hist={g:[],h:[],s:[]};
function fmt(n){if(n===null||n===undefined)return '—';let x=Number(n);for(const z of ['B','KB','MB','GB','TB']){if(Math.abs(x)<1024||z==='TB')return x.toFixed(1)+z;x/=1024}return x.toFixed(1)+'TB'}
function num(n,d=2){return n===null||n===undefined?'—':Number(n).toFixed(d)}
function pct(a,b){return b>0?Math.min(100,100*a/b):0}
function bar(p){return `<div class="bar"><div style="width:${Math.min(100,p).toFixed(1)}%"></div></div>`}
function statusClass(s){return s==='running'?'running':s==='paused'?'paused':s==='done'?'done':'stopped'}
function statusText(s){return s==='running'?'● running':s==='paused'?'⏸ paused':s==='done'?'✓ done':'■ stopped'}
function draw(){const c=document.getElementById('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 const all=[...hist.g,...hist.h,...hist.s];const m=Math.max(1,...all);
 const series=[['#3fb950',hist.g],['#f0883e',hist.h],['#58a6ff',hist.s]];
 for(const [col,arr] of series){if(arr.length<2)continue;x.strokeStyle=col;x.lineWidth=2;x.beginPath();
  arr.forEach((v,i)=>{const px=i/(arr.length-1)*(c.width-10)+5,py=c.height-5-(v/m)*(c.height-15);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()}}
async function ctl(cmd){try{await fetch('/api/train/'+cmd,{method:'POST'});}catch(e){};tick();}
function runCard(t){
 const sc=statusClass(t.status);
 const val=(t.val_equity!=null)?`<div class="kv">
   <span>val equity</span><b>${num(t.val_equity,4)}</b>
   <span>val ret</span><b>${num(t.val_ret_pct,2)}%</b>
   <span>val DD</span><b>${num(t.val_dd_pct,2)}%</b>
   <span>val score</span><b>${num(t.val_score,2)}</b>
   <span>val positif</span><b>${num(t.val_positive_pct,1)}%</b>
   <span>val hedged</span><b>${num(t.val_hedged,2)}</b>
   <span>val NET_t5</span><b>${num(t.val_net_t5,2)}%</b></div>`:`<div class="kv">
   <span>pnl median</span><b>${num(t.pnl_median,2)}%</b>
   <span>net median</span><b>${num(t.net_median,2)}%</b>
   <span>hedged</span><b>${num(t.train_hedged,2)}</b>
   <span>repos</span><b>${num(t.train_reps,1)}</b></div>`;
 const best=(t.best_iteration!=null)?`<div class="small">best #${t.best_iteration} · eq ${num(t.best_equity,4)} · NET_t5 ${num(t.best_net_t5,2)}% · score ${num(t.best_score,2)}</div>`:'';
 const train=(t.train_equity!=null)?`<div class="small">train eq ${num(t.train_equity,4)} · NET_t5 ${num(t.train_net_t5,2)}% · hedged ${num(t.train_hedged,2)} · reps/sw ${num(t.train_reps,1)}/${num(t.train_switches,1)} · out ${num(t.train_out,1)}</div>`:`<div class="small">train hedged ${num(t.train_hedged,2)} · repos ${num(t.train_reps,1)}</div>`;
 return `<div class="run ${sc}">
  <div class="head"><div class="name">${t.name}</div><span class="badge ${sc}">${statusText(t.status)}</span></div>
  <div class="meta">${t.kind} · ${t.phase||'—'} · pid ${t.pid??'—'} · ${t.params??'—'} params · batch ${t.batch??'—'} · workers ${t.workers??'—'}</div>
  <div style="display:flex;gap:8px;align-items:center;margin-top:8px">${bar(t.pct)}<span class="small">${t.iteration}/${t.total_iterations}</span></div>
  <div class="small">ETA ${t.eta_s>0?Math.round(t.eta_s/60)+' min':'—'} · elapsed ${Math.round((t.elapsed_s||0)/60)} min · maj ${t.mtime?new Date(t.mtime*1000).toLocaleTimeString():'—'}</div>
  ${val}${train}${best}
 </div>`;
}
async function tick(){try{const r=await fetch('/api/status');const d=await r.json();
 const p=d.primary;
 document.getElementById('primaryPill').innerHTML=p?`<span class="${statusClass(p.status)}">${statusText(p.status)}</span> ${p.name}`:'aucun run';
 document.getElementById('gpuPill').textContent='GPU '+(d.gpu.gpu_pct??'—')+'% · VRAM '+(d.gpu.vram_used?fmt(d.gpu.vram_used):'—')+' / '+(d.gpu.vram_total?fmt(d.gpu.vram_total):'—');
 document.getElementById('cpuPill').textContent='CPU '+(d.system.cpu_pct!=null?num(d.system.cpu_pct,1)+'%':'—')+' · load '+num(d.system.load1,2);
 document.getElementById('ramPill').textContent='RAM '+fmt(d.system.ram_used)+' / '+fmt(d.system.ram_total);
 document.getElementById('sysCards').innerHTML=
  `<div class="card"><div class="v">${p&&p.best_net_t5!=null?num(p.best_net_t5,2)+'%':'—'}</div><div class="l">primary NET_t5 (best)</div></div>
   <div class="card"><div class="v">${d.gpu.gpu_pct??'—'}%</div><div class="l">GPU busy</div></div>
   <div class="card"><div class="v">${d.gpu.vram_used?fmt(d.gpu.vram_used):'—'}</div><div class="l">VRAM used</div></div>
   <div class="card"><div class="v">${d.system.cpu_pct!=null?num(d.system.cpu_pct,1)+'%':'—'}</div><div class="l">CPU busy total / ${d.system.cores} cores</div></div>
   <div class="card"><div class="v">${num(d.system.load1,2)}</div><div class="l">load 1m</div></div>
   <div class="card"><div class="v">${fmt(d.system.ram_used)}</div><div class="l">RAM used / ${fmt(d.system.ram_total)}</div></div>
   <div class="card"><div class="v">${fmt(d.disks.hdd.free)}</div><div class="l">HDD free</div></div>
   <div class="card"><div class="v">${fmt(d.disks.ssd.free)}</div><div class="l">SSD free</div></div>`;
 document.getElementById('runs').innerHTML=(d.training||[]).map(runCard).join('')||'<div class="small">aucun run</div>';
 let h='<tr><th>pid</th><th>state</th><th>elapsed</th><th>cpu</th><th>mem</th><th>rss</th><th>cmd</th></tr>';
 for(const p of d.processes)h+=`<tr><td>${p.pid}</td><td class="${p.state==='paused'?'paused':'running'}">${p.state}</td><td>${p.elapsed}</td><td>${p.cpu_now!=null?p.cpu_now+'%':p.cpu+'%'}</td><td>${p.mem}%</td><td>${p.rss_mb} MB</td><td>${p.cmd}</td></tr>`;
 document.getElementById('procT').innerHTML=h||'<tr><td>aucun</td></tr>';
 h='<tr><th>run</th><th>taille</th><th>%</th><th>episodes</th><th>MB/s</th><th>ETA</th><th></th></tr>';
 for(const g of d.generation)h+=`<tr><td>${g.name}</td><td>${fmt(g.size)} / ${fmt(g.target)}</td><td>${g.pct.toFixed(1)}%</td><td>${g.episodes_est.toFixed(0)} / ${g.target_episodes}</td><td>${g.mbps.toFixed(1)}</td><td>${g.eta_s>0?Math.round(g.eta_s/60)+' min':'—'}</td><td>${bar(g.pct)}</td></tr>`;
 document.getElementById('genT').innerHTML=h;
 let s='';for(const sh of d.shards.slice(0,64))s+=`<span style="display:inline-block;margin:2px 6px 2px 0">${sh.name} ${sh.pct.toFixed(0)}%</span>`;
 document.getElementById('shards').innerHTML=s;
 hist.g.push(d.speed.gen_mbps);hist.h.push(d.speed.hdd_mbps);hist.s.push(d.speed.ssd_mbps);
 for(const k of ['g','h','s'])if(hist[k].length>120)hist[k].shift();draw();
 document.getElementById('ts').textContent='maj '+d.now+' · HDD '+fmt(d.disks.hdd.used)+'/'+fmt(d.disks.hdd.total)+' · SSD '+fmt(d.disks.ssd.used)+'/'+fmt(d.disks.ssd.total);
 }catch(e){document.getElementById('ts').textContent='erreur: '+e}}
tick();setInterval(tick,2000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/status"):
            self._send(json.dumps(collect()).encode())
        elif self.path in ("/", "/index.html"):
            self._send(HTML.encode(), "text/html; charset=utf-8")
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path in ("/api/train/pause", "/api/train/resume"):
            pid = None
            for r in running_runs().values():
                pid = r["pid"]; break
            if pid is None:
                body = json.dumps({"ok": False, "state": "stopped"}).encode()
            else:
                try:
                    os.kill(pid, signal.SIGSTOP if self.path.endswith("pause") else signal.SIGCONT)
                    body = json.dumps({"ok": True, "state": proc_state(pid)}).encode()
                except Exception as e:
                    body = json.dumps({"ok": False, "error": str(e)}).encode()
            self._send(body)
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
