(() => {
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => {
    n = Number(n || 0);
    return n.toLocaleString("fr-FR").replace(/\u202f/g, " ");
  };
  const fmtCompact = (n) => {
    n = Number(n || 0);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " Md";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
    return fmt(n);
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const CIRC = 2 * Math.PI * 92;

  const state = {
    prev: {},
    workerHistory: new Map(),
    lastFetch: 0,
    fails: 0,
    data: null,
    fetchTime: 0,
    maxSlots: 0,
    maxPct: 0,
    maxEvents: 0,
  };

  function tween(key, el, to, duration = 900, formatter = fmt) {
    const from = Number(state.prev[key] ?? 0);
    state.prev[key] = to;
    const start = performance.now();
    function frame(now) {
      const t = clamp((now - start) / duration, 0, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = formatter(from + (to - from) * eased);
      if (t < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function setText(id, text) {
    const el = $(id);
    if (el) el.textContent = text;
  }

  function clock() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    setText("clock", `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())} UTC`);
  }
  setInterval(clock, 1000);
  clock();

  // ---------- background particles ----------
  const canvas = $("bg");
  const ctx = canvas.getContext("2d");
  let particles = [];
  function resize() {
    canvas.width = window.innerWidth * devicePixelRatio;
    canvas.height = window.innerHeight * devicePixelRatio;
    canvas.style.width = window.innerWidth + "px";
    canvas.style.height = window.innerHeight + "px";
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    const count = Math.min(90, Math.floor(window.innerWidth / 18));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      vx: (Math.random() - 0.5) * 0.22,
      vy: (Math.random() - 0.5) * 0.22,
      r: Math.random() * 1.6 + 0.4,
      c: Math.random() > 0.6 ? "0,240,255" : Math.random() > 0.5 ? "139,92,255" : "255,45,149",
    }));
  }
  window.addEventListener("resize", resize);
  resize();

  function drawParticles() {
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > window.innerWidth) p.vx *= -1;
      if (p.y < 0 || p.y > window.innerHeight) p.vy *= -1;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${p.c},0.55)`;
      ctx.fill();
    }
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const a = particles[i], b = particles[j];
        const dx = a.x - b.x, dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < 13000) {
          const alpha = (1 - d2 / 13000) * 0.12;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = `rgba(0,240,255,${alpha})`;
          ctx.lineWidth = 0.6;
          ctx.stroke();
        }
      }
    }
    requestAnimationFrame(drawParticles);
  }
  drawParticles();

  // ---------- sparkline ----------
  function drawSpark(canvas, values, color) {
    const w = canvas.clientWidth || 220;
    const h = canvas.clientHeight || 26;
    const dpr = devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    if (!values.length) return;
    const max = Math.max(...values, 1);
    const min = Math.min(...values, 0);
    const span = Math.max(max - min, 1);
    const step = values.length > 1 ? w / (values.length - 1) : w;
    c.beginPath();
    values.forEach((v, i) => {
      const x = i * step;
      const y = h - 3 - ((v - min) / span) * (h - 6);
      if (i === 0) c.moveTo(x, y);
      else c.lineTo(x, y);
    });
    c.strokeStyle = color;
    c.lineWidth = 1.4;
    c.shadowColor = color;
    c.shadowBlur = 6;
    c.stroke();
    c.lineTo(w, h);
    c.lineTo(0, h);
    c.closePath();
    const grad = c.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, color.replace("1)", "0.22)"));
    grad.addColorStop(1, color.replace("1)", "0)"));
    c.fillStyle = grad;
    c.fill();
  }

  // ---------- render ----------
  function renderTotals(t) {
    const pct = clamp(Number(t.percent || 0), 0, 100);
    $("ring").style.strokeDashoffset = String(CIRC * (1 - pct / 100));
    setText("slots-total", "/ " + fmt(t.slots_total || 0));
    tween("rate", $("rate"), Number(t.slots_per_s || 0), 800, (v) => v.toFixed(1));
    tween("synced", $("synced"), Number(t.synced_epochs || 0), 700, fmt);
    tween("errors", $("errors"), Number(t.errors || 0), 700, fmt);

    const avgEpoch = Number(t.avg_epoch_progress || 0);
    $("ring2").style.strokeDashoffset = String(452 * (1 - clamp(avgEpoch, 0, 1)));
    setText("epoch-live", `EPOCH ${(avgEpoch * 100).toFixed(0)}%`);

    const active = t.workers_active || 0;
    const total = t.workers_total || 12;
    setText("fleet-sub", `${active} / ${total} ACTIVE · ${t.epochs_done || 0} EPOCHS DONE`);
    setText("epoch-sub", `695 → 763 · ${t.epochs_total || 69} EPOCHS · ${t.synced_epochs || 0} SYNCED`);
    const qr = t.quota_remaining != null ? `${(t.quota_remaining / 1e6).toFixed(1)}M LEFT` : "—";
    const qm = t.quota_margin != null ? `${t.quota_margin >= 0 ? "+" : ""}${Math.round(t.quota_margin / 1000)}k` : "—";
    setText("key-sub", `${(t.keys || 33)} KEYS · ${qr} · ${qm}`);
    setText("hdd-sub", `${(t.synced_gb || 0).toFixed(2)} GB SYNCED`);
    setText("hdd-gb", `${(t.synced_gb || 0).toFixed(2)} GB`);
    const liquid = clamp(((t.synced_gb || 0) / 25) * 100, 0.6, 100);
    $("liquid").style.height = liquid.toFixed(2) + "%";

    const live = $("live-pill");
    const led = $("live-led");
    const stale = t.age_s != null && t.age_s > 180;
    led.classList.toggle("off", stale);
    live.style.borderColor = stale ? "rgba(255,77,94,.35)" : "";
    live.style.background = stale ? "rgba(255,77,94,.07)" : "";
    live.style.color = stale ? "var(--red)" : "";
    setText("live-text", stale ? "STALE" : "LIVE");

    const upd = $("updated");
    if (upd) {
      upd.textContent = t.age_s == null ? "—" : `UPDATED ${Math.max(0, t.age_s).toFixed(0)}s AGO · ${new Date().toLocaleTimeString("fr-FR")}`;
    }
  }

  function renderWorkers(workers) {
    const grid = $("vps-grid");
    if (!grid) return;
    if (grid.children.length !== workers.length) {
      grid.innerHTML = "";
      workers.forEach((w) => {
        const card = document.createElement("div");
        card.className = "vps-card";
        card.dataset.idx = w.index;
        card.innerHTML = `
          <div class="vps-head">
            <span class="vps-idx">${String(w.index).padStart(2, "0")}</span>
            <span class="vps-ip">${w.ip}</span>
            <span class="vps-led"></span>
          </div>
          <div class="vps-epoch"><span>EPOCH <b class="epoch">—</b></span><span class="pct">0%</span></div>
          <div class="bar"><i style="width:0%"></i></div>
          <div class="vps-metrics">
            <span class="rate">0.0 sl/s</span>
            <span class="ev">0 ev</span>
            <span class="err">0 err</span>
          </div>
          <canvas class="spark"></canvas>`;
        grid.appendChild(card);
      });
    }
    workers.forEach((w) => {
      const card = grid.querySelector(`[data-idx="${w.index}"]`);
      if (!card) return;
      card.classList.toggle("active", !!w.active);
      card.classList.toggle("down", !w.active);
      card.querySelector(".vps-led").classList.toggle("off", !w.active);
      const live = !!w.active;
      card.querySelector(".epoch").textContent = live ? (w.epoch ?? "—") : "—";
      card.querySelector(".pct").textContent = live ? `${Math.round((w.epoch_progress || 0) * 100)}%` : "OFFLINE";
      card.querySelector(".bar > i").style.width = live ? `${clamp((w.epoch_progress || 0) * 100, 0, 100)}%` : "0%";
      card.querySelector(".rate").textContent = live ? (w.stale ? "STALE" : `${(w.slots_per_s || 0).toFixed(1)} sl/s`) : "OFFLINE";
      card.querySelector(".ev").textContent = fmtCompact(w.events || 0) + " ev";
      card.querySelector(".err").textContent = `${w.errors || 0} err`;
      const hist = state.workerHistory.get(w.index) || [];
      hist.push(Number(w.slots_per_s || 0));
      if (hist.length > 40) hist.shift();
      state.workerHistory.set(w.index, hist);
      drawSpark(card.querySelector(".spark"), hist, w.active ? "rgba(0,240,255,1)" : "rgba(255,77,94,1)");
    });
  }

  function renderEpochs(epochs) {
    const grid = $("epoch-grid");
    if (!grid) return;
    if (grid.children.length !== epochs.length) {
      grid.innerHTML = epochs
        .map((e) => `<div class="epoch-cell" data-e="${e.epoch}">${e.epoch}</div>`)
        .join("");
    }
    epochs.forEach((e) => {
      const cell = grid.querySelector(`[data-e="${e.epoch}"]`);
      if (!cell) return;
      cell.className = "epoch-cell " + e.status;
      cell.title = `Epoch ${e.epoch} · worker ${e.worker} · ${e.ip} · ${e.status}`;
    });
  }

  function keyBadge(k) {
    if (k.remaining != null) return `${Math.round(k.remaining / 1000)}k`;
    return `${k.usage || 0}×`;
  }

  function keyTitle(k) {
    if (k.remaining == null) return "";
    const used = k.used != null ? Number(k.used).toLocaleString("fr-FR") : "?";
    const left = Number(k.remaining).toLocaleString("fr-FR");
    return `slot ${k.slot || ""} · ${k.project || "compte"} · used ${used} · left ${left}`;
  }

  function renderKeys(keys) {
    const grid = $("key-grid");
    if (!grid) return;
    if (grid.children.length !== keys.length) {
      grid.innerHTML = keys
        .map(
          (k) =>
            `<div class="key-chip" title="${keyTitle(k)}"><span class="dot"></span><span>${k.masked}</span><span class="u">${keyBadge(k)}</span></div>`
        )
        .join("");
    } else {
      keys.forEach((k, i) => {
        const chip = grid.children[i];
        if (!chip) return;
        chip.title = keyTitle(k);
        const u = chip.querySelector(".u");
        if (u) u.textContent = keyBadge(k);
      });
    }
  }

  function renderFeed(workers, totals) {
    const feed = $("feed");
    if (!feed) return;
    const now = new Date();
    const p = (n) => String(n).padStart(2, "0");
    const t = `${p(now.getUTCHours())}:${p(now.getUTCMinutes())}:${p(now.getUTCSeconds())}`;
    const lines = [];
    lines.push({ cls: "", w: "FLEET", m: `${totals.workers_active}/${totals.workers_total} active · ${totals.slots_per_s} sl/s · ${totals.errors} errors · ETA ${totals.eta_hours}h` });
    lines.push({ cls: "", w: "SYNC", m: `${totals.synced_epochs}/${totals.epochs_total} epochs on HDD · ${totals.synced_gb} GB · ${totals.epochs_done} done` });
    workers
      .slice()
      .sort((a, b) => a.index - b.index)
      .forEach((w) => {
        if (!w.active) {
          lines.push({ cls: "err", w: `W${String(w.index).padStart(2, "0")}`, m: `DOWN · ${w.ip} · no heartbeat` });
          return;
        }
        const last = w.last || `${w.slots}/${432000} slots`;
        lines.push({ cls: "", w: `W${String(w.index).padStart(2, "0")}`, m: `${w.ip} · ${last}` });
      });
    feed.innerHTML = lines
      .slice(0, 14)
      .map((l) => `<div class="feed-line ${l.cls}"><span class="t">${t}</span><span class="w">${l.w}</span><span class="m">${l.m}</span></div>`)
      .join("");
  }


  function tick() {
    const d = state.data;
    if (!d) return;
    const t = d.totals || {};
    const total = Number(t.slots_total || 1);
    const rate = Number(t.slots_per_s || 0);
    const sinceFetch = (Date.now() - state.fetchTime) / 1000;
    const localAge = Number(t.age_s || 0) + sinceFetch;
    const projected = Math.min(total, Number(t.slots_scanned || 0) + rate * Math.max(0, localAge));
    const pct = total ? (projected / total) * 100 : 0;
    $("ring").style.strokeDashoffset = String(CIRC * (1 - pct / 100));
    $("pct").textContent = pct.toFixed(2);
    $("slots").textContent = fmt(Math.round(projected));
    $("events").textContent = fmtCompact(Math.round(projected * Number(t.event_rate || 0)));
    const eta = rate > 0 ? (total - projected) / rate / 3600 : 0;
    $("eta").textContent = eta > 0 ? eta.toFixed(0) : "--";
    const stale = localAge > 300;
    const led = $("live-led");
    const live = $("live-pill");
    led.classList.toggle("off", stale);
    live.style.borderColor = stale ? "rgba(255,77,94,.35)" : "";
    live.style.background = stale ? "rgba(255,77,94,.07)" : "";
    live.style.color = stale ? "var(--red)" : "";
    setText("live-text", stale ? "STALE" : "LIVE");
    const upd = $("updated");
    if (upd) upd.textContent = `UPDATED ${Math.max(0, localAge).toFixed(0)}s AGO · ${new Date().toLocaleTimeString("fr-FR")}`;
  }

  async function refresh() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) throw new Error("http " + res.status);
      const data = await res.json();
      state.fails = 0;
      state.lastFetch = Date.now();
      renderTotals(data.totals);
      renderWorkers(data.workers || []);
      renderEpochs(data.epochs || []);
      renderKeys(data.keys || []);
      renderFeed(data.workers || [], data.totals || {});
      $("pipe-sub").textContent = `VPS → GZIP → RSYNC → HDD · ${data.totals.synced_gb} GB`;
      state.data = data;
      state.fetchTime = Date.now();
      tick();
    } catch (e) {
      state.fails++;
      setText("live-text", "OFFLINE");
      $("live-led").classList.add("off");
    }
  }

  refresh();
  setInterval(refresh, 5000);
  setInterval(tick, 1000);
})();
