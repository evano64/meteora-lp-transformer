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


def bot_level(v):
    if v is None:
        return None, "—", "#8b949e"
    if v < 0:
        return 0, "N0 — perdant", "#ff7b72"
    if v < 1.0:
        return 1, "N1 — marginal", "#ffd479"
    if v < 2.5:
        return 2, "N2 — fragile", "#f0883e"
    if v < 5.0:
        return 3, "N3 — viable", "#3fb950"
    if v < 10.0:
        return 4, "N4 — bon", "#2ea043"
    return 5, "N5 — excellent (vérifier outliers)", "#58a6ff"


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
        if state not in ("running", "paused"):
            low = d.name.lower()
            if any(x in low for x in ("smoke", "bench", "subproc", "p0.")) or now - p.stat().st_mtime > 24 * 3600:
                continue
        it = int(raw.get("iteration") or 0)
        total = int(raw.get("total_iterations") or 2000)
        elapsed = float(raw.get("elapsed_s") or 0)
        start_it = int(raw.get("start_iter") or 0)
        done_it = max(1, it - start_it)
        eta = ((total - it) * elapsed / done_it) if state == "running" and total > it else 0
        best, best_it = best_info(d)
        val = raw
        if raw.get("val_equity") is None and best:
            val = dict(raw)
            for k in ("equity", "score", "ret_pct", "dd_pct", "positive_pct",
                      "reps", "switches", "hedged", "net_t5_pct"):
                val[f"val_{k}"] = best.get(k)
        out.append({
            "name": d.name, "kind": "portfolio", "phase": raw.get("phase"),
            "status": state, "pid": r.get("pid"), "iteration": it,
            "total_iterations": total, "pct": 100.0 * it / max(total, 1),
            "elapsed_s": elapsed, "start_iter": start_it, "eta_s": eta,
            "val_equity": val.get("val_equity"), "val_ret_pct": val.get("val_ret_pct"),
            "val_dd_pct": val.get("val_dd_pct"), "val_score": val.get("val_score"),
            "val_positive_pct": val.get("val_positive_pct"),
            "val_reps": val.get("val_reps"), "val_switches": val.get("val_switches"),
            "val_hedged": val.get("val_hedged"),
            "val_net_t5": val.get("val_net_t5_pct"),
            "train_net_t5": raw.get("train_net_t5_pct"),
            "test_net_t5": None,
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
        # test metric if a test.json exists
        tj = d / "test.json"
        if tj.exists():
            try:
                td = json.loads(tj.read_text())
                out[-1]["test_net_t5"] = (td.get("net_t5_pct") or
                                          (td.get("summary") or {}).get("net_t5_pct"))
            except Exception:
                pass
        prim = out[-1].get("test_net_t5")
        if prim is None:
            prim = out[-1].get("val_net_t5")
        if prim is None:
            prim = out[-1].get("train_net_t5")
        if prim is None:
            prim = out[-1].get("best_net_t5")
        lv, label, color = bot_level(prim)
        out[-1].update({"primary_net_t5": prim, "level": lv,
                        "level_label": label, "level_color": color})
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
            "primary_net_t5": None, "level": None, "level_label": "—", "level_color": "#8b949e",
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
<html><head><meta charset="utf-8"><title>Meteora bot level</title>
<style>
body{background:#0b0f14;color:#d7e2ee;font-family:ui-monospace,Menlo,monospace;margin:24px;max-width:1100px}
h1{font-size:18px;color:#58a6ff;margin:0 0 4px}
.sub{color:#7d8c9d;font-size:11px;margin-bottom:18px}
.hero{background:#111820;border:1px solid #253244;border-radius:14px;padding:20px 22px;display:flex;gap:28px;align-items:center;flex-wrap:wrap}
.big{font-size:54px;font-weight:800;line-height:1;letter-spacing:-2px}
.big.ok{color:#3fb950}.big.warn{color:#ffd479}.big.bad{color:#ff7b72}
.hero .lab{font-size:11px;color:#7d8c9d;text-transform:uppercase;letter-spacing:1px}
.badge{display:inline-block;padding:6px 12px;border-radius:999px;font-weight:700;font-size:13px;background:#1b2633}
.hero .desc{color:#9fb0c3;font-size:12px;max-width:390px;line-height:1.5}
.scale{margin-top:12px;width:100%}
.scale .bar{height:12px;border-radius:8px;background:linear-gradient(90deg,#ff7b72 0 12%,#ffd479 12% 28%,#f0883e 28% 45%,#3fb950 45% 68%,#2ea043 68% 86%,#58a6ff 86% 100%);position:relative}
.scale .mark{position:absolute;top:-5px;width:2px;height:22px;background:#fff;box-shadow:0 0 0 2px #0b0f14}
.scale .ticks{display:flex;justify-content:space-between;font-size:10px;color:#7d8c9d;margin-top:5px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.card{background:#111820;border:1px solid #253244;border-radius:10px;padding:12px 14px}
.card .v{font-size:24px;font-weight:700;color:#e6edf3}.card .l{font-size:10px;color:#7d8c9d;margin-top:3px}
.primary{background:#111820;border:1px solid #253244;border-radius:10px;padding:14px 16px;margin-top:14px}
.row{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center}
.bar{background:#1b2633;height:14px;border-radius:7px;overflow:hidden;margin:9px 0 6px}
.bar>div{height:100%;background:linear-gradient(90deg,#238636,#3fb950)}
.small{font-size:10px;color:#7d8c9d}
table{width:100%;border-collapse:collapse;font-size:11px;margin-top:6px}
th,td{text-align:left;padding:5px 7px;border-bottom:1px solid #1b2633}
th{color:#7d8c9d;font-weight:500}
details{background:#111820;border:1px solid #253244;border-radius:10px;padding:10px 14px;margin-top:14px}
summary{cursor:pointer;color:#9fb0c3;font-size:12px}
button{padding:6px 10px;background:#1b2633;color:#d7e2ee;border:1px solid #2d3f55;border-radius:6px;font-family:inherit}
.pill{display:inline-block;padding:3px 8px;border-radius:999px;background:#1b2633;font-size:10px}
.green{color:#3fb950}.red{color:#ff7b72}.amber{color:#ffd479}.dim{color:#7d8c9d}
</style></head><body>
<h1>Meteora — Bot Level</h1>
<div class="sub">La valeur unique est <b>NET_t5</b> : rendement net 24 h, moyenne tronquée à 5 % des queues. Train = échantillon fixe du train. Val = synthétique held-out. Test = réel.</div>
<div class="top" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
  <span id="statePill" class="pill">—</span>
  <span id="gpuPill" class="pill">—</span>
  <span id="cpuPill" class="pill">—</span>
  <button onclick="ctl('pause')">Pause</button>
  <button onclick="ctl('resume')">Reprendre</button>
</div>
<div class="hero" style="margin-top:12px">
  <div>
    <div class="lab" id="heroLab">NET_t5 — val</div>
    <div class="big" id="heroNet">—</div>
  </div>
  <div>
    <div id="heroLevel" class="badge">—</div>
    <div class="desc" id="heroDesc" style="margin-top:8px">—</div>
  </div>
  <div style="flex:1;min-width:260px">
    <div class="scale">
      <div class="bar"><div class="mark" id="mark" style="left:0%"></div></div>
      <div class="ticks"><span>N0 &lt;0</span><span>N1 0–1</span><span>N2 1–2.5</span><span>N3 2.5–5</span><span>N4 5–10</span><span>N5 &gt;10</span></div>
    </div>
    <div class="small" id="scaleNote" style="margin-top:6px">—</div>
  </div>
</div>
<div class="cards" id="metricCards"></div>
<div class="primary" id="primary"></div>
<h2 style="font-size:13px;color:#8b949e;margin:20px 0 6px">Autres runs</h2>
<table id="runsT"></table>
<details><summary>Système, processus, dataset</summary>
  <div class="cards" id="sysCards" style="margin-top:10px"></div>
  <table id="procT"></table>
  <table id="genT"></table>
  <div class="small" id="ts"></div>
</details>
<script>
const LEVELS=[
 {max:0,label:'N0 — perdant',cls:'bad',desc:'NET_t5 négatif : le bot perd après frais. Ne pas déployer.',color:'#ff7b72'},
 {max:1,label:'N1 — marginal',cls:'warn',desc:'Edge très faible. Paper uniquement, pas de live.',color:'#ffd479'},
 {max:2.5,label:'N2 — fragile',cls:'warn',desc:'Positif mais fragile. Petit live seulement, taille minimale.',color:'#f0883e'},
 {max:5,label:'N3 — viable',cls:'ok',desc:'Edge viable. Live limité possible, surveiller le DD.',color:'#3fb950'},
 {max:10,label:'N4 — bon',cls:'ok',desc:'Bon edge. Live/scale possible si le test réel confirme.',color:'#2ea043'},
 {max:Infinity,label:'N5 — excellent',cls:'ok',desc:'Très fort. Vérifier les outliers et le test réel avant de scale.',color:'#58a6ff'}
];
function levelFor(v){if(v===null||v===undefined)return null;return LEVELS.find(l=>v<l.max)||LEVELS[LEVELS.length-1]}
function num(n,d=2){return n===null||n===undefined?'—':Number(n).toFixed(d)}
function fmt(n){if(n===null||n===undefined)return '—';let x=Number(n);for(const z of ['B','KB','MB','GB','TB']){if(Math.abs(x)<1024||z==='TB')return x.toFixed(1)+z;x/=1024}return x.toFixed(1)+'TB'}
function pct(a,b){return b>0?Math.min(100,100*a/b):0}
function bar(p){return `<div class="bar"><div style="width:${Math.min(100,p).toFixed(1)}%"></div></div>`}
async function ctl(cmd){try{await fetch('/api/train/'+cmd,{method:'POST'});}catch(e){};tick();}
function metricChoice(p){
 if(!p)return [null,'—'];
 if(p.test_net_t5!=null)return [p.test_net_t5,'test réel'];
 if(p.val_net_t5!=null)return [p.val_net_t5,'val synthétique'];
 if(p.train_net_t5!=null)return [p.train_net_t5,'train'];
 if(p.best_net_t5!=null)return [p.best_net_t5,'best val'];
 return [null,'—'];
}
async function tick(){try{const r=await fetch('/api/status');const d=await r.json();const p=d.primary;
 const [net,src]=metricChoice(p);const lv=levelFor(net);
 document.getElementById('statePill').innerHTML=p?`<span class="${p.status==='running'?'green':p.status==='paused'?'amber':'red'}">● ${p.status}</span> ${p.name}`:'aucun run';
 document.getElementById('gpuPill').textContent='GPU '+(d.gpu.gpu_pct??'—')+'% · VRAM '+(d.gpu.vram_used?fmt(d.gpu.vram_used):'—');
 document.getElementById('cpuPill').textContent='CPU '+(d.system.cpu_pct!=null?num(d.system.cpu_pct,1)+'%':'—')+' · load '+num(d.system.load1,2);
 document.getElementById('heroLab').textContent='NET_t5 — '+src;
 document.getElementById('heroNet').textContent=net!=null?num(net,2)+'%':'—';
 document.getElementById('heroNet').className='big '+(lv?lv.cls:'');
 document.getElementById('heroLevel').textContent=lv?lv.label:'—';
 document.getElementById('heroLevel').style.color=lv?lv.color:'#7d8c9d';
 document.getElementById('heroDesc').textContent=lv?lv.desc:'Pas encore de valeur.';
 const mark=Math.max(0,Math.min(100,(net==null?0:net)/10*100));
 document.getElementById('mark').style.left=mark+'%';
 document.getElementById('scaleNote').textContent=p?`Niveau calculé sur ${src}. Le niveau final de déploiement doit être calculé sur le test réel.`:'—';
 const cards=[
  ['Train NET_t5',p&&p.train_net_t5!=null?num(p.train_net_t5,2)+'%':'—'],
  ['Val NET_t5',p&&p.val_net_t5!=null?num(p.val_net_t5,2)+'%':'—'],
  ['Test NET_t5',p&&p.test_net_t5!=null?num(p.test_net_t5,2)+'%':'pas encore'],
  ['Drawdown val',p&&p.val_dd_pct!=null?num(p.val_dd_pct,2)+'%':'—'],
  ['Épisodes positifs',p&&p.val_positive_pct!=null?num(p.val_positive_pct,1)+'%':'—'],
  ['Repos / switches',p&&p.val_reps!=null?num(p.val_reps,1)+' / '+num(p.val_switches,1):'—']
 ];
 document.getElementById('metricCards').innerHTML=cards.map(([l,v])=>`<div class="card"><div class="v">${v}</div><div class="l">${l}</div></div>`).join('');
 if(p){
  const total=p.total_iterations||1,it=p.iteration||0;
  document.getElementById('primary').innerHTML=`<div class="row"><b>${p.name}</b><span class="small">${p.status} · pid ${p.pid??'—'} · batch ${p.batch??'—'} · ${p.params??'—'} params</span></div>
   ${bar(pct(it,total))}
   <div class="row"><span class="small">${it} / ${total} · ETA ${p.eta_s>0?Math.round(p.eta_s/60)+' min':'—'} · elapsed ${Math.round((p.elapsed_s||0)/60)} min</span>
   <span class="small">best #${p.best_iteration??'—'} · NET_t5 ${num(p.best_net_t5,2)}% · eq ${num(p.best_equity,4)}</span></div>
   <div class="small">train eq ${num(p.train_equity,4)} · train NET_t5 ${num(p.train_net_t5,2)}% · hedged ${num(p.train_hedged,2)} · reps/sw ${num(p.train_reps,1)}/${num(p.train_switches,1)}</div>`;
 } else document.getElementById('primary').innerHTML='<span class="small">aucun run</span>';
 let h='<tr><th>run</th><th>statut</th><th>iter</th><th>NET_t5</th><th>niveau</th></tr>';
 for(const t of d.training){const l=levelFor(t.primary_net_t5);h+=`<tr><td>${t.name}</td><td>${t.status}</td><td>${t.iteration}/${t.total_iterations}</td><td>${t.primary_net_t5!=null?num(t.primary_net_t5,2)+'%':'—'}</td><td style="color:${l?l.color:'#7d8c9d'}">${l?l.label:'—'}</td></tr>`}
 document.getElementById('runsT').innerHTML=h;
 document.getElementById('sysCards').innerHTML=`<div class="card"><div class="v">${d.gpu.gpu_pct??'—'}%</div><div class="l">GPU</div></div><div class="card"><div class="v">${fmt(d.system.ram_used)}</div><div class="l">RAM / ${fmt(d.system.ram_total)}</div></div><div class="card"><div class="v">${fmt(d.disks.hdd.free)}</div><div class="l">HDD free</div></div><div class="card"><div class="v">${fmt(d.disks.ssd.free)}</div><div class="l">SSD free</div></div>`;
 let ph='<tr><th>pid</th><th>état</th><th>cpu</th><th>mem</th><th>cmd</th></tr>';
 for(const x of d.processes)ph+=`<tr><td>${x.pid}</td><td>${x.state}</td><td>${x.cpu_now!=null?x.cpu_now+'%':x.cpu+'%'}</td><td>${x.mem}%</td><td>${x.cmd}</td></tr>`;
 document.getElementById('procT').innerHTML=ph;
 let gh='<tr><th>dataset</th><th>taille</th><th>%</th></tr>';
 for(const g of d.generation)gh+=`<tr><td>${g.name}</td><td>${fmt(g.size)}</td><td>${g.pct.toFixed(1)}%</td></tr>`;
 document.getElementById('genT').innerHTML=gh;
 document.getElementById('ts').textContent='maj '+d.now;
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
