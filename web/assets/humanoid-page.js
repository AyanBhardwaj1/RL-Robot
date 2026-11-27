// Humanoid push lab page: click to shove, animate capture-point recovery, live push envelopes.
(function () {
  "use strict";
  const H = window.Humanoid;
  const $ = (s) => document.querySelector(s);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const n0 = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });
  const n2 = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
  const pct = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
  const canvas = $("#hum-canvas");
  const ctx = canvas.getContext("2d");
  let SCALE = 260; // px per metre; zoomed in on narrow screens so the robot stays legible
  const fitScale = () => { SCALE = canvas.clientWidth && canvas.clientWidth < 600 ? 380 : 260; };
  fitScale();
  window.addEventListener("resize", () => { fitScale(); if (last.result) play(last.result); });
  const COLORS = { ground: "#17161b", grid: "#221f27", foot: "#5d5866", footNew: "#8a8494", com: "#f3eee8", cp: "#f47b25", push: "#f99a55", base: "#3a3641", wheel: "#8a8494" };
  let anim = null;
  let shownCom = null; // screen position of the drawn centre of mass, for click-to-shove
  let last = { dir: -90, result: null };

  // Design levers (mirrors breakpoint/design.py): applied to the biped only.
  const LEVERS = {
    swing: (r) => ({ min_swing: r.min_swing * 0.85 }),
    lateral: (r) => ({ max_lateral_step: r.max_lateral_step + 0.10 }),
    foot: (r) => ({ foot_half_length: r.foot_half_length + 0.02 }),
    reach: (r) => ({ max_step: r.max_step + 0.10 }),
    ankle: (r) => ({ ankle_torque: r.ankle_torque * 1.25 }),
    hip: () => ({ hip_torque: 120 }), // pendulum plus flywheel: a torso swing shifts the centroidal moment pivot
  };
  // the learned residual stepping policy (python -m breakpoint humanoid-rl), loaded from stepper.json
  let learned = null, hardened = null, audited = null; // published; adversarially trained; audit-trained (4 rounds)
  // read once at start-up: the URL is rewritten as soon as anything moves, before the policies have loaded
  const START_Q = new URLSearchParams(location.search);
  const START_CTRL = START_Q.get("ctrl"), START_LTEST = (START_Q.get("ltest") || "").split(",");
  const ctrlValue = () => (document.querySelector('input[name="ctrl"]:checked') || {}).value;
  const NETS = () => ({ learned, hardened, audited });
  const useLearned = () => !!NETS()[ctrlValue()];
  function biped() {
    const on = [...document.querySelectorAll('input[name="lever"]:checked')].map((i) => i.value);
    const r = on.reduce((acc, k) => Object.assign(acc, LEVERS[k](acc)), Object.assign({}, H.BIPED, { kind: "biped" }));
    if (useLearned()) {
      const t = new Set([...document.querySelectorAll('input[name="ltest"]:checked')].map((i) => i.value));
      const P = window.BreakpointPolicy;
      const net = NETS()[ctrlValue()];
      let s = t.has("attack") ? P.adversarialStepper(net, 0.02) : net; // humanoid_rl.adversarial_stepper
      if (t.has("shield")) s = P.shielded(s, r, 0.10); // humanoid_rl.shielded: Simplex-style runtime assurance
      r.stepper = s;
    }
    return r;
  }
  function bodyKind() { return document.querySelector('input[name="body"]:checked').value; }
  const onWheels = () => bodyKind() !== "biped"; // wheeled base or wheel-legged hybrid: drives instead of stepping
  function body() { return onWheels() ? bodyKind() : biped(); }
  function cond() {
    return { payload_kg: +$("#payload").value, payload_reach: +$("#reach").value, friction: +$("#friction").value, latency_s: (+$("#latency").value + +$("#chunk").value) / 1000, // a shove at the worst moment waits a whole chunk
      actuator_strength: +$("#strength").value, floor_step_m: +$("#step").value };
  }

  // ---------- drawing (robot faces up; its left is screen left) ----------
  function toScreen(x, y, origin) {
    return [canvas.width / 2 + origin.sx - y * SCALE, canvas.height * 0.62 + origin.sy - x * SCALE];
  }

  function drawFrame(res, k, origin) {
    const W = canvas.width, Hh = canvas.height;
    ctx.fillStyle = COLORS.ground; ctx.fillRect(0, 0, W, Hh);
    ctx.fillStyle = COLORS.grid;
    for (let gx = -10; gx <= 10; gx++) { const [sx] = toScreen(0, gx * 0.25, origin); ctx.fillRect(sx, 0, 1, Hh); }
    for (let gy = -10; gy <= 10; gy++) { const [, sy] = toScreen(gy * 0.25, 0, origin); ctx.fillRect(0, sy, W, 1); }
    k = Math.max(0, k);
    const t = res.com.length ? res.com[Math.min(k, res.com.length - 1)][0] : 0;
    const wheeled = onWheels();
    if (wheeled) {
      const W = bodyKind() === "wheel-legged" ? H.WHEEL_LEGGED : H.WHEELED;
      const b = res.footsteps.length ? res.footsteps[Math.max(0, Math.min(k, res.footsteps.length - 1))] : [0, 0, 0];
      const [cx, cy] = toScreen(b[1], b[2], origin);
      const hw = W.half_width * SCALE, hl = W.half_length * SCALE, legged = W === H.WHEEL_LEGGED;
      const wr = Math.max(7, 0.045 * SCALE); // wheel half-length on screen
      // wheels (or wheel-feet) at the four corners; the hybrid's legs reach out to them
      const wheels = [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([sx, sy]) => [cx + sx * (hw + (legged ? 22 : 0)), cy + sy * (hl + (legged ? 14 : 0))]);
      if (legged) {
        ctx.strokeStyle = COLORS.wheel; ctx.lineWidth = 5; ctx.lineCap = "round";
        wheels.forEach(([wx, wy]) => { ctx.beginPath(); ctx.moveTo(cx + Math.sign(wx - cx) * hw * 0.6, cy + Math.sign(wy - cy) * hl * 0.6); ctx.lineTo(wx, wy); ctx.stroke(); });
      }
      ctx.fillStyle = COLORS.base;
      ctx.fillRect(cx - hw, cy - hl, 2 * hw, 2 * hl);
      ctx.fillStyle = COLORS.wheel;
      wheels.forEach(([wx, wy]) => ctx.fillRect(wx - 5, wy - wr, 10, 2 * wr));
    } else {
      // starting stance: two feet
      const bp = biped(); // drawn with the design levers applied, so a longer foot shows
      const fl = bp.foot_half_length * SCALE, fw = bp.foot_half_width * SCALE;
      for (const side of [1, -1]) {
        const [fx, fy] = toScreen(0, side * bp.stance_half_width, origin);
        ctx.fillStyle = COLORS.foot; ctx.fillRect(fx - fw, fy - fl, 2 * fw, 2 * fl);
      }
      res.footsteps.filter((f) => f[0] <= t + 1e-9).forEach((f, i) => {
        const [fx, fy] = toScreen(f[1], f[2], origin);
        const since = t - f[0]; // a touchdown ripple for the first 0.35 s after the foot lands
        if (since < 0.35 && !reduced) {
          const u = since / 0.35, grow = 4 + 26 * (1 - (1 - u) ** 3);
          ctx.strokeStyle = `rgba(244,123,37,${(1 - u).toFixed(3)})`; ctx.lineWidth = 3;
          ctx.strokeRect(fx - fw - grow, fy - fl - grow, 2 * (fw + grow), 2 * (fl + grow));
        }
        ctx.fillStyle = COLORS.footNew; ctx.fillRect(fx - fw, fy - fl, 2 * fw, 2 * fl);
        ctx.fillStyle = COLORS.ground; ctx.font = "800 18px Schibsted Grotesk, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), fx, fy);
      });
    }
    // centre-of-mass trail: recent path bright, older path fading out
    const trail = res.com.slice(0, k + 1);
    ctx.lineWidth = 3; ctx.lineCap = "butt"; // butt caps: no beads where translucent segments overlap
    for (let i = 1; i < trail.length; i++) {
      const age = t - trail[i][0];
      ctx.strokeStyle = `rgba(243,238,232,${Math.max(0.18, 1 - age / 1.2).toFixed(3)})`;
      const [ax, ay] = toScreen(trail[i - 1][1], trail[i - 1][2], origin), [bx, by] = toScreen(trail[i][1], trail[i][2], origin);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    }
    if (res.com.length) {
      const c = res.com[Math.min(k, res.com.length - 1)];
      const [sx, sy] = toScreen(c[1], c[2], origin);
      shownCom = [sx, sy];
      ctx.fillStyle = COLORS.com; ctx.beginPath(); ctx.arc(sx, sy, 14, 0, Math.PI * 2); ctx.fill();
      const cp = res.capture[Math.min(k, res.capture.length - 1)];
      const [px, py] = toScreen(cp[1], cp[2], origin);
      // tether: the capture point leads the centre of mass; the stepping chases it
      ctx.strokeStyle = COLORS.cp; ctx.lineWidth = 2; ctx.setLineDash([6, 5]);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(px, py); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = COLORS.cp; ctx.beginPath(); ctx.arc(px, py, 9, 0, Math.PI * 2); ctx.fill();
      // redraw the body on top of the tether
      ctx.fillStyle = COLORS.com; ctx.beginPath(); ctx.arc(sx, sy, 14, 0, Math.PI * 2); ctx.fill();
    } else {
      const [sx, sy] = toScreen(0, 0, origin);
      shownCom = [sx, sy];
      ctx.fillStyle = COLORS.com; ctx.beginPath(); ctx.arc(sx, sy, 14, 0, Math.PI * 2); ctx.fill();
    }
    // the shove: an arrow arriving from the side it came from, for the first 0.4 s
    if (t < 0.4 && last.result && !reduced) {
      const a = last.dir * Math.PI / 180;
      const [ex, ey] = toScreen(0, 0, origin);
      const len = 70 + Math.min(1, +$("#imp").value / 200) * 110;
      // ease in over the first 0.12 s (the arrow strikes), then fade out by 0.4 s
      const strike = 1 - (1 - Math.min(1, t / 0.12)) ** 3, gap = 30 + (1 - strike) * 60;
      ctx.globalAlpha = t < 0.12 ? 1 : Math.max(0, 1 - (t - 0.12) / 0.28);
      const sx = ex - (-Math.sin(a)) * (len + gap), sy = ey - (-Math.cos(a)) * (len + gap);
      const tx = ex - (-Math.sin(a)) * gap, ty = ey - (-Math.cos(a)) * gap;
      ctx.strokeStyle = COLORS.push; ctx.lineWidth = 8; ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(tx, ty); ctx.stroke();
      const hd = Math.atan2(ty - sy, tx - sx);
      ctx.fillStyle = COLORS.push; ctx.beginPath(); ctx.moveTo(tx + Math.cos(hd) * 6, ty + Math.sin(hd) * 6);
      ctx.lineTo(tx - Math.cos(hd - 0.5) * 26, ty - Math.sin(hd - 0.5) * 26); ctx.lineTo(tx - Math.cos(hd + 0.5) * 26, ty - Math.sin(hd + 0.5) * 26); ctx.fill();
      ctx.globalAlpha = 1;
    }
    ctx.fillStyle = COLORS.com; ctx.font = "600 20px Schibsted Grotesk, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText(`t ${t.toFixed(2)} s`, 18, 16);
    if (res.alarm != null && t >= res.alarm) { // the fall predictor's alarm, from the moment it fires
      ctx.fillStyle = "#ffb08a"; ctx.font = "800 20px Schibsted Grotesk, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`Fall predicted at ${res.alarm.toFixed(2)} s`, W - 18, 16);
    }
  }

  function originFor(res) {
    // keep the action on screen: centre between start and where the CoM ends up
    if (!res || !res.com.length) return { sx: 0, sy: 0 };
    const end = res.com[res.com.length - 1];
    const mx = Math.max(-0.9, Math.min(0.9, end[1] / 2)), my = Math.max(-1.2, Math.min(1.2, end[2] / 2));
    return { sx: my * SCALE, sy: mx * SCALE };
  }

  function followOrigin(res, k) {
    // camera follows the centre of mass so a fall or a long recovery stays in view
    if (!res.com.length) return { sx: 0, sy: 0 };
    const c = res.com[Math.max(0, Math.min(k, res.com.length - 1))];
    return { sx: c[2] * SCALE * 0.85, sy: c[1] * SCALE * 0.85 };
  }

  function play(res) {
    if (anim) cancelAnimationFrame(anim);
    const origin = originFor(res);
    if (reduced || !res.com.length) { drawFrame(res, res.com.length - 1, res.com.length ? followOrigin(res, res.com.length - 1) : origin); return; }
    const start = performance.now();
    const dt = res.com.length > 1 ? res.com[1][0] - res.com[0][0] : 0.02;
    const tick = (now) => {
      const k = Math.max(0, Math.floor((now - start) / 1000 / dt)); // rAF time can precede start
      drawFrame(res, k, followOrigin(res, k));
      if (k < res.com.length - 1) anim = requestAnimationFrame(tick);
    };
    anim = requestAnimationFrame(tick);
  }

  function describe(r, dir, imp) {
    const gap = (d) => Math.abs(((dir - d + 540) % 360) - 180);
    const side = Object.entries(H.DIRECTIONS).reduce((best, e) => (gap(e[1]) < gap(best[1]) ? e : best))[0];
    if (r.recovered) return [r.steps ? `Saved in ${r.steps} step${r.steps > 1 ? "s" : ""}` : "Held", `${n0.format(imp)} N·s from the ${side}: ${onWheels() ? "the base drove under the capture point" : r.steps ? "it stepped where the capture point was heading" : "ankles alone kept the capture point inside the support"}.`];
    const reason = r.reason.charAt(0).toUpperCase() + r.reason.slice(1);
    return [r.reason.startsWith("blocked") ? "Blocked" : "Fell", `${n0.format(imp)} N·s from the ${side}. ${reason}.`];
  }

  // ---------- live fall prediction (python -m breakpoint fall-predict): biped only ----------
  let fallModel = null;
  fetch("/assets/data/fall_predict.json").then((r) => (r.ok ? r.json() : null)).then((d) => { if (d && d.model) fallModel = d.model; }).catch(() => {});
  // first time the learned predictor raises an alarm (same features as fall_predict.py), or null
  function firstAlarm(r) {
    if (!fallModel || onWheels() || !r.com.length || fallModel.threshold == null) return null;
    const w = Math.sqrt(9.81 / H.effective(H.BIPED, Object.assign({}, H.CONDITIONS, cond())).z);
    let prev = null;
    for (let i = 0; i < r.com.length; i++) {
      const [t, cx, cy] = r.com[i], [, px, py] = r.capture[i];
      const feet = r.footsteps.filter((f) => f[0] <= t + 1e-9);
      const [sx, sy] = feet.length ? [feet[feet.length - 1][1], feet[feet.length - 1][2]] : [0, 0];
      const dx = px - sx, dy = py - sy;
      const speed = prev ? Math.hypot(px - prev[0], py - prev[1]) / 0.02 : 0;
      prev = [px, py];
      const x = [Math.abs(dx), Math.abs(dy), Math.hypot(dx, dy), Math.abs(cx - sx), Math.abs(cy - sy), speed / w, feet.length, t];
      let s = fallModel.b;
      x.forEach((v, k) => { s += ((v - fallModel.mean[k]) / fallModel.std[k]) * fallModel.w[k]; });
      if (1 / (1 + Math.exp(-s)) >= fallModel.threshold) return t;
    }
    return null;
  }

  function shove(dir) {
    const imp = +$("#imp").value;
    last.dir = dir;
    writeUrl();
    const r = H.recover(body(), imp, dir, cond(), true);
    last.result = r;
    r.alarm = firstAlarm(r);
    const [word, why] = describe(r, dir, imp);
    $("#h-verdict").textContent = word;
    $("#h-why").textContent = r.alarm == null ? why
      : r.recovered ? `${why} (The fall predictor raised a false alarm at ${r.alarm.toFixed(2)} s.)`
        : `${why} The fall predictor called it at ${r.alarm.toFixed(2)} s, ${n0.format(Math.max(0, r.time_s - r.alarm) * 1000)} ms before the fall.`;
    $(".hum-result").classList.toggle("fail", !r.recovered);
    play(r);
  }

  // ---------- live envelopes ----------
  let envTimer = null;
  function polar(biped, wheel, hybrid) {
    const svg = $("#h-polar");
    const order = ["front", "front-right", "right", "rear-right", "rear", "rear-left", "left", "front-left"];
    const max = Math.max(60, ...Object.values(biped), ...Object.values(wheel), ...Object.values(hybrid));
    const R = 88;
    const pt = (name, v) => { const a = H.DIRECTIONS[name] * Math.PI / 180; const r = R * Math.min(1, v / max); return `${(Math.sin(a) * r).toFixed(1)},${(Math.cos(a) * r).toFixed(1)}`; };
    let out = "";
    for (const f of [0.5, 1]) out += `<circle class="ring" r="${R * f}"></circle>`;
    for (const name of order) {
      const a = H.DIRECTIONS[name] * Math.PI / 180;
      if (["front", "rear", "left", "right"].includes(name)) out += `<text class="lbl" x="${(Math.sin(a) * (R + 12)).toFixed(1)}" y="${(Math.cos(a) * (R + 12) + 3).toFixed(1)}" text-anchor="middle">${name}</text>`;
    }
    out += `<text class="lbl" x="${(R * 0.5 * 0.71 + 3).toFixed(1)}" y="${(-R * 0.5 * 0.71).toFixed(1)}">${n0.format(max / 2)}</text><text class="lbl" x="${(R * 0.71 + 3).toFixed(1)}" y="${(-R * 0.71).toFixed(1)}">${n0.format(max)}</text>`;
    out += `<polygon class="wheel" points="${order.map((n) => pt(n, wheel[n])).join(" ")}"></polygon>`;
    out += `<polygon class="hybrid" points="${order.map((n) => pt(n, hybrid[n])).join(" ")}"></polygon>`;
    out += `<polygon class="biped" points="${order.map((n) => pt(n, biped[n])).join(" ")}"></polygon>`;
    svg.innerHTML = out;
    const dl = $("#h-env"); dl.replaceChildren();
    for (const [k, label] of [["front", "From the front"], ["rear", "From the rear"], ["left", "From the left"], ["right", "From the right"]]) {
      const dt = document.createElement("dt"); dt.textContent = label;
      const dd = document.createElement("dd"); dd.textContent = `${n0.format(biped[k])} / ${n0.format(wheel[k])} / ${n0.format(hybrid[k])} N·s`;
      dl.append(dt, dd);
    }
  }
  // ---------- capturability map ----------
  const CAP_N = 37, CAP_V = 1.6;
  const CAP_COLORS = { "-1": "#0b0a0d", 0: "#3a3641", 1: "#7b4a2c", 2: "#b55e22", 3: "#f99a55" };
  function drawCapMap() {
    const cv = $("#cap-canvas");
    if (!cv) return;
    const g = H.capturabilityMap(body(), cond(), CAP_N, CAP_V);
    const c2 = cv.getContext("2d");
    const cell = cv.width / CAP_N;
    const counts = { "-1": 0, 0: 0, 1: 0, 2: 0, 3: 0 };
    g.forEach((row, i) => row.forEach((v, j) => {
      counts[v] = (counts[v] || 0) + 1;
      c2.fillStyle = CAP_COLORS[v] || CAP_COLORS[3];
      c2.fillRect(Math.floor(j * cell), Math.floor(i * cell), Math.ceil(cell), Math.ceil(cell));
    }));
    // axes through the centre (standing still) and speed rings every 0.5 m/s
    c2.strokeStyle = "rgba(243,238,232,.35)"; c2.lineWidth = 1;
    c2.beginPath(); c2.moveTo(cv.width / 2, 0); c2.lineTo(cv.width / 2, cv.height); c2.moveTo(0, cv.height / 2); c2.lineTo(cv.width, cv.height / 2); c2.stroke();
    for (const v of [0.5, 1.0, 1.5]) { c2.beginPath(); c2.arc(cv.width / 2, cv.height / 2, v / CAP_V * cv.width / 2, 0, Math.PI * 2); c2.stroke(); }
    c2.fillStyle = "#f3eee8"; c2.font = "600 15px Schibsted Grotesk, sans-serif"; c2.textAlign = "center";
    c2.fillText("forward", cv.width / 2, 18); c2.fillText("backward", cv.width / 2, cv.height - 8);
    c2.textAlign = "left"; c2.fillText("left", 8, cv.height / 2 - 8); c2.textAlign = "right"; c2.fillText("right", cv.width - 8, cv.height / 2 - 8);
    const total = CAP_N * CAP_N, ok = total - counts["-1"];
    $("#cap-stats").textContent = onWheels()
      ? `${pct.format(ok / total)} of shoves up to 1.6 m/s are recoverable by driving under the capture point (the base takes no steps).`
      : `${pct.format(ok / total)} of shoves up to 1.6 m/s are recoverable: ${counts[0]} with ankles only, ${counts[1]} with 1 step, ${counts[2]} with 2, ${counts[3]} with 3.`;
  }

  function refreshEnvelope() {
    clearTimeout(envTimer);
    envTimer = setTimeout(() => { polar(H.envelope(biped(), cond(), 9), H.envelope("wheeled", cond(), 9), H.envelope("wheel-legged", cond(), 9)); drawCapMap(); }, 60);
  }

  // ---------- jobs table (from the Python run) ----------
  const WHY = {
    "line-side kitting": "Sealed concrete, totes up to 16 kg, people nearby.",
    "tote handling": "Spills down to μ 0.3, totes up to 25 kg.",
    "trailer unloading": "Trailer lips and debris up to 6 cm; ramps of ±5°.",
    "home care": "Thresholds and stairs up to 18 cm on half the routes.",
    "teleoperated data collection": "40–250 ms of network latency on every command.",
  };
  fetch("/assets/data/humanoid.json").then((r) => r.json()).then((d) => {
    const tb = $("#jobs-table tbody");
    Object.entries(d.jobs).forEach(([job, row]) => {
      const tr = document.createElement("tr");
      const cell = (txt, cls) => { const td = document.createElement("td"); td.textContent = txt; if (cls) td.className = cls; return td; };
      const fmt = (r) => (r ? `${pct.format(r.failure_rate)} (≤ ${pct.format(r.failure_rate_upper_95)})` : "–");
      const odds = (r) => cell(fmt(r), "num" + (r && r.failure_rate > 0.05 ? " bad" : ""));
      tr.append(cell(job.charAt(0).toUpperCase() + job.slice(1)), odds(row.biped), odds(row.wheeled), odds(row["wheel-legged"]), cell(WHY[job] || ""));
      tb.appendChild(tr);
    });
  }).catch(() => { $("#jobs-table tbody").innerHTML = "<tr><td colspan=5>Run python -m breakpoint humanoid to produce this table.</td></tr>"; });

  // ---------- learned stepping policy audit (from python -m breakpoint humanoid-rl) ----------
  fetch("/assets/data/rl.json").then((r) => r.json()).then((d) => {
    const ev = d.evaluation, tb = $("#rl-table tbody");
    // learning curve: the curriculum's average shove scale climbs as the policy learns
    const hist = (d.training || []).filter((h) => typeof h.shove_scale === "number"); // PPO iterations only
    const sc0 = (d.other_modes || {}).scratch;
    // an imitation policy has no PPO curve of its own: show the reward-only run's instead
    const fromScratch = hist.length <= 1;
    const curve = !fromScratch ? hist : (sc0 && sc0.curve && sc0.curve.length > 1 ? sc0.curve.map((v) => ({ shove_scale: v })) : []);
    if (curve.length <= 1) $("#rl-curve").closest("figure").hidden = true;
    if (curve.length > 1) {
      const hist = curve; // eslint-disable-line no-shadow
      const W = 640, Hh = 200, pad = 28, xs = (i) => pad + (i / (hist.length - 1)) * (W - 2 * pad);
      const maxY = Math.max(1, ...hist.map((h) => h.shove_scale)), ys = (v) => Hh - pad - (v / maxY) * (Hh - 2 * pad);
      const pts = hist.map((h, i) => `${xs(i).toFixed(1)},${ys(h.shove_scale).toFixed(1)}`).join(" ");
      $("#rl-curve").innerHTML = `<line class="axis" x1="${pad}" y1="${Hh - pad}" x2="${W - pad}" y2="${Hh - pad}"></line>`
        + `<line class="ref" x1="${pad}" y1="${ys(1)}" x2="${W - pad}" y2="${ys(1)}"></line>`
        + `<text class="lbl" x="${W - pad}" y="${ys(1) - 6}" text-anchor="end">analytic controller's limit</text>`
        + `<polyline class="curve" points="${pts}"></polyline>`
        + `<text class="lbl" x="${pad}" y="${Hh - 8}">iteration 1</text><text class="lbl" x="${W - pad}" y="${Hh - 8}" text-anchor="end">${hist.length}</text>`;
      $("#rl-curve-cap").textContent = `${fromScratch ? "The reward-only (PPO from scratch) run, for comparison: shove size" : "Shove size"} the policy keeps up with, averaged over directions, relative to the analytic controller: ${hist[0].shove_scale.toFixed(2)} at the start, ${hist[hist.length - 1].shove_scale.toFixed(2)} after ${hist.length} iterations of ${n0.format((fromScratch ? sc0.episodes_per_iteration : d.episodes_per_iteration) || 128)} episodes.`;
    }
    const td = (txt, cls) => { const c = document.createElement("td"); c.textContent = txt; if (cls) c.className = cls; return c; };
    const MODE = { residual: ["a correction to the capture-point footstep", "Learned residual (RL)"],
      scratch: ["the whole footstep, from scratch: it never sees the analytic step", "Learned from scratch (RL)"],
      hip: ["the torso swing on top of analytic stepping", "Learned hip strategy (RL)"] }[ev.mode || "residual"];
    if (d.method === "imitation") { // the same scratch-mode network, trained by imitating the analytic controller
      const rounds = (d.training || []).filter((h) => "round" in h).length - 1;
      MODE[0] = `the whole footstep without ever seeing the analytic one, trained first by imitating the analytic controller (behaviour cloning, then ${rounds} DAgger rounds)${hist.length ? ` and then by reward (${hist.length} PPO iterations)` : ""}`;
      MODE[1] = `Learned by imitation${hist.length ? " + PPO" : ""}`;
    }
    $("#rl-mode").textContent = `The published policy learns ${MODE[0]}.`;
    const rows = [["Capture point (analytic)", "analytic"], [MODE[1], "learned"]];
    if (ev.envelope.in_place) rows.unshift(["Stepping in place (before learning)", "in_place"]);
    if (ev.envelope.no_hip) rows.unshift(["No hip strategy", "no_hip"]);
    const om = d.other_modes || {}, im = om.imitation, sc = om.scratch;
    const envs = { ...ev.envelope, ...(im ? { imitation: im.envelope } : {}), ...(sc ? { scratch: sc.envelope } : {}) };
    if (sc) rows.push(["Learned from scratch by reward alone (PPO)", "scratch"]);
    if (im) rows.push([`Learned by imitation (cloning + DAgger${im.finetune_iterations ? ", then PPO" : ""})`, "imitation"]);
    for (const [label, key] of rows) {
      const e = envs[key], tr = document.createElement("tr");
      tr.append(td(label), ...["front", "front-left", "left", "rear"].map((k) => td(n0.format(e[k]), "num")));
      tb.appendChild(tr);
    }
    const j = ev.jobs;
    const shifts = (n) => `${n} shift${n === 1 ? "" : "s"}`;
    const p = (v) => (v < 0.001 ? "< 0.001" : `= ${+v.toPrecision(2)}`);
    $("#rl-note").textContent = `Jobs, ${j.trials_per_job} paired shifts each: the learned policy saves ${shifts(j.fixed)} the analytic controller lost and loses ${shifts(j.broken)} it saved (sign test p ${p(j.p_value)}).`
      + (im && d.method === "imitation" && im.finetune_iterations ? ` Fine-tuned afterwards by PPO (${im.finetune_iterations} iterations), its front limit falls from ${n0.format(ev.envelope.learned.front)} to ${n0.format(im.envelope.front)} N·s and on jobs it saves ${shifts(im.jobs_fixed)} and loses ${shifts(im.jobs_broken)} (p ${p(im.p_value)}): reward fine-tuning made a good imitation worse.` : "")
      + (im && d.method !== "imitation" ? ` The same network trained by imitating the analytic controller instead of by reward: saves ${shifts(im.jobs_fixed)}, loses ${shifts(im.jobs_broken)} (p ${p(im.p_value)}), from ${n0.format(im.samples)} labelled states.` : "")
      + (sc ? ` Trained by reward alone from stepping in place, it saves ${shifts(sc.jobs_fixed)} and loses ${shifts(sc.jobs_broken)} (p ${p(sc.p_value)}).` : "");
    if (ev.holes) { // humanoid_rl.hole_scan: every shove at 0.5 N·s steps, not a bisection
      const NAMES = { front: "the front", "front-left": "the front-left", left: "the left", rear: "the rear" };
      const found = Object.entries(ev.holes).filter(([, h]) => h.holes.length);
      $("#rl-holes").textContent = found.length
        ? `Scanning every shove in 0.5 N·s steps instead of bisecting finds holes: ${found.map(([d, h]) => `from ${NAMES[d] || d} it survives up to ${n0.format(h.largest_survived)} N·s but falls at ${h.holes.map(([a, b]) => (a === b ? `${a}` : `${a}–${b}`)).join(", ")} N·s`).join("; ")}. The analytic controller has none, and a bisected envelope steps right over them.`
        : "Scanning every shove in 0.5 N·s steps finds no holes below the envelope.";
      $("#rl-holes").hidden = false;
      if ((ev.holes.rear || { holes: [] }).holes.some(([a, b]) => a <= 33 && 33 <= b)) $("#rl-holes-try").hidden = false;
    }
    const at = ev.attack, ta = $("#rl-attack tbody");
    if (at) {
      at.rows.forEach((r) => {
        const tr = document.createElement("tr");
        const f = (x) => `${n0.format(x.front)} / ${n0.format(x["front-left"])} / ${n0.format(x.left)} N·s`;
        tr.append(td(r.eps ? `±${Math.round(r.eps * 100)} cm or cm/s` : "none"), td(f(r.random), "num"), td(f(r.adversarial), "num"));
        ta.appendChild(tr);
      });
      $("#rl-attack-note").textContent = `Only the network's copy of the inputs is corrupted (centre of mass, velocity and the capture-point estimate); the analytic controller keeps reading the clean estimate and holds ${n0.format(at.analytic.front)} / ${n0.format(at.analytic["front-left"])} / ${n0.format(at.analytic.left)} N·s. A real sensor fault would corrupt both, so this measures how much the network amplifies an input error, not a fair head-to-head. Adversarial errors are chosen to shorten the learned step (Shi et al., RSS 2024).`;
    } else { $("#rl-attack").hidden = true; }
    const sh = ev.shield;
    if (sh) { // Simplex-style runtime assurance (humanoid_rl.shield_report)
      const a = sh.attack.adversarial, e = sh.envelope, fdl = (x) => `${n0.format(x.front)} / ${n0.format(x["front-left"])} / ${n0.format(x.left)} N·s`;
      $("#rl-shield").textContent = `A monitor compares each learned footstep with the analytic capture-point step the robot computes anyway, and hands control to the analytic step when they differ by more than ${Math.round(sh.tolerance_m * 100)} cm (the Simplex architecture). Behind it the learned policy chooses ${pct.format(sh.authority)} of footsteps on job shifts; the envelope is ${fdl(e)} (front / diagonal / side); on jobs it saves ${shifts(sh.jobs.fixed)} and loses ${shifts(sh.jobs.broken)} against the analytic controller; and a ±${Math.round(sh.attack.eps * 100)} cm adversarial error in the network's inputs leaves ${fdl(a)}, against ${fdl(at.analytic)} for the analytic controller. The shield bounds how far an attacker can move a footstep (the tolerance), not what that costs: where ${Math.round(sh.tolerance_m * 100)} cm matters, it still costs. Its guarantee also assumes the analytic reference itself is not corrupted.`;
      $("#rl-shield").hidden = $("#rl-shield-title").hidden = $("#rl-try").hidden = false;
    }
    if (ev.estimate) { // humanoid_rl.estimate_attack: a corrupted estimate that every controller reads
      const te = $("#rl-est tbody"), clean = (ev.estimate.clean || {}).analytic || ev.envelope.analytic;
      const f3 = (e) => `${n0.format(e.front)} / ${n0.format(e["front-left"])} / ${n0.format(e.left)}`;
      const bad = (e) => (["front", "front-left", "left"].some((k) => e[k] < 0.9 * clean[k]) ? " bad" : "");
      const rowsE = ev.estimate.clean ? [{ kind: "none", ...ev.estimate.clean }, ...ev.estimate.rows] : ev.estimate.rows;
      rowsE.forEach((r) => {
        const tr = document.createElement("tr");
        tr.append(td(r.kind === "none" ? "None" : r.kind === "underestimate" ? `Underestimates the fall by ${Math.round(r.size * 100)}%` : `Random noise ±${Math.round(r.size * 100)} cm`),
          td(f3(r.analytic), "num" + bad(r.analytic)), td(f3(r.learned), "num" + bad(r.learned)), td(f3(r.shielded), "num" + bad(r.shielded)));
        te.appendChild(tr);
      });
      $("#rl-est").hidden = $("#rl-est-title").hidden = $("#rl-est-note").hidden = false;
    }
    if (ev.ood) { // the same controllers as one condition leaves the domain-randomisation range
      const to = $("#rl-ood tbody"), AX = { payload_kg: (v) => `Payload ${n0.format(v)} kg`, friction: (v) => `Friction ${v}` };
      const fs = (e) => `${n0.format(e.front)} / ${n0.format(e.left)}`;
      for (const [axis, list] of Object.entries(ev.ood)) {
        list.forEach((r) => {
          const tr = document.createElement("tr");
          const bad = (e) => (e.front < 0.9 * r.analytic.front || e.left < 0.9 * r.analytic.left ? " bad" : "");
          tr.append(td(`${(AX[axis] || ((v) => `${axis} ${v}`))(r.value)}${r.in_training_range ? "" : " (outside)"}`),
            td(fs(r.analytic), "num"), td(fs(r.learned), "num" + bad(r.learned)), td(fs(r.shielded), "num" + bad(r.shielded)));
          to.appendChild(tr);
        });
      }
      $("#rl-ood").hidden = $("#rl-ood-title").hidden = $("#rl-ood-note").hidden = false;
    }
  }).catch(() => { $("#rl-table tbody").innerHTML = "<tr><td colspan=5>Run python -m breakpoint humanoid-rl to train and audit the policy.</td></tr>"; $("#rl-attack").hidden = true; });

  // ---------- action chunking (from python -m breakpoint chunking) ----------
  fetch("/assets/data/chunking.json").then((r) => r.json()).then((all) => {
    // one table per body (python -m breakpoint chunking writes them all); older files hold a single table
    const tables = all.bodies || { [all.body]: all };
    const NAMES = { biped: "Walking biped", wheeled: "Wheeled base", "wheel-legged": "Wheel-legged" };
    const tb = $("#chunk-table tbody"), tabs = $(".chunk-bodies");
    const render = (name) => {
      const d = tables[name], nd = d.no_delay;
      tb.textContent = "";
      d.rows.forEach((r) => {
        const tr = document.createElement("tr");
        const td = (txt, cls) => { const c = document.createElement("td"); c.textContent = txt; if (cls) c.className = cls; return c; };
        const label = r.scheme === "real-time" ? "Real-time chunking" : r.chunk_ms ? `Synchronous, ${n0.format(r.chunk_ms)} ms chunks` : "No chunking (re-plan every inference)";
        const env = (e) => td(`${n0.format(e.front)} / ${n0.format(e.side)} N·s`, "num" + (e.front < nd.front * 0.5 ? " bad" : ""));
        // the lab adds the chunk to latency; the worst wait is chunk + 2 x inference, so latency = 2 x inference
        const link = document.createElement("a");
        link.textContent = "Try it";
        link.href = `?body=${encodeURIComponent(name)}&chunk=${r.scheme === "real-time" ? 0 : r.chunk_ms}&latency=${Math.min(250, 2 * d.inference_ms)}&dir=180#lab`;
        link.setAttribute("aria-label", `Open ${label.toLowerCase()} in the lab, shoved from the front at the worst moment`);
        const go = td(""); go.appendChild(link);
        tr.append(td(label), td(`${n0.format(r.median.delay_ms)} ms`), env(r.median), td(`${n0.format(r.worst.delay_ms)} ms`), env(r.worst), go);
        tb.appendChild(tr);
      });
      $("#chunk-note").textContent = `${NAMES[name] || name}, ${n0.format(d.inference_ms)} ms inference. With no delay at all it survives ${n0.format(nd.front)} N·s from the front and ${n0.format(nd.side)} from the side.`;
      tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.body === name)));
    };
    Object.keys(tables).forEach((name) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "copy-link"; b.dataset.body = name; b.textContent = NAMES[name] || name;
      b.addEventListener("click", () => render(name));
      tabs.appendChild(b);
    });
    render(Object.keys(tables)[0]);
  }).catch(() => { $("#chunk-table tbody").innerHTML = "<tr><td colspan=5>Run python -m breakpoint chunking --out runs/humanoid/chunking.json to produce this table.</td></tr>"; });

  // ---------- design levers (from python -m breakpoint design) ----------
  // design.py lever keys -> the lab's lever toggles (only some levers have a toggle on the page)
  const LEVER_TOGGLES = { swing_time: ["swing"], lateral_reach: ["lateral"], foot_length: ["foot"], step_reach: ["reach"],
    ankle_torque: ["ankle"], hip: ["hip"], swing_and_lateral: ["swing", "lateral"] };
  function leverLink(l) {
    const cell = document.createElement("td"), keys = LEVER_TOGGLES[l.key];
    if (!keys) return cell;
    const a = document.createElement("a");
    a.textContent = "Try it";
    a.href = `?levers=${keys.join(",")}&dir=-90#lab`; // shoved from the side, where the levers matter most
    a.setAttribute("aria-label", `Open the lab with ${l.title.toLowerCase()}, shoved from the side`);
    cell.appendChild(a);
    return cell;
  }
  fetch("/assets/data/levers.json").then((r) => r.json()).then((d) => {
    const tb = $("#levers-table tbody");
    const most = Math.max(1, ...d.levers.map((l) => l.fixed + l.broken));
    const n = (v) => Math.round(v);
    d.levers.forEach((l) => {
      const tr = document.createElement("tr");
      const td = (txt, cls) => { const c = document.createElement("td"); c.textContent = txt; if (cls) c.className = cls; return c; };
      const flips = td("", "num flips");
      const bar = document.createElement("span"); bar.className = "flip-bar"; bar.setAttribute("aria-hidden", "true");
      const good = document.createElement("span"); good.className = "flip-fixed"; good.style.width = `${(100 * l.fixed) / most}%`;
      const bad = document.createElement("span"); bad.className = "flip-broken"; bad.style.width = `${(100 * l.broken) / most}%`;
      bar.append(good, bad);
      flips.append(`${l.fixed} / ${l.broken}`, bar);
      const env = l.envelope, base = d.baseline.envelope;
      const delta = (k) => (n(env[k]) === n(base[k]) ? `${n(env[k])}` : `${n(env[k])} (${env[k] > base[k] ? "+" : "−"}${Math.abs(n(env[k]) - n(base[k]))})`);
      tr.append(td(l.title), td(l.owner), flips, td(l.p_value < 0.001 ? "< 0.001" : l.p_value.toFixed(3), "num" + (l.p_value < 0.05 ? " good" : "")),
        td(`${delta("left")} / ${delta("front")} N·s`, "num"), leverLink(l));
      tb.appendChild(tr);
    });
    const singles = d.levers.filter((l) => !l.key.includes("_and_"));
    const combo = d.levers.find((l) => l.key.includes("_and_"));
    const top = singles[0];
    const lost = top.broken ? `${top.broken} lost` : "none lost";
    const ankle = d.levers.find((l) => l.key === "ankle_torque");
    const stance = d.levers.find((l) => l.key === "stance_width");
    let note = `Biggest single win: ${top.title.toLowerCase()} (${top.fixed} shifts saved, ${lost}).`;
    const c = combo && combo.combination;
    if (c) {
      const [a, b] = c.components.map((k) => d.levers.find((l) => l.key === k));
      const nested = c.saved_by_both_alone === Math.min(...c.saved_by_each);
      note += ` ${combo.title}: ${combo.fixed} saved.` + (nested ? ` ${b.title} alone only saves shifts ${a.title.toLowerCase()} already saves,` : ` They share ${c.saved_by_both_alone} saved shifts,`)
        + ` but together they save ${c.saved_only_together} that neither saves alone.`;
    }
    if (ankle && ankle.fixed + ankle.broken === 0) note += " Ankle torque is a control that can’t move: in every job the foot edge, not the ankle, limits the centre of pressure.";
    if (stance && stance.fixed && stance.broken) note += ` A wider stance cuts both ways (${stance.fixed} saved, ${stance.broken} lost): the loaded foot sits further out during the swing.`;
    $("#levers-note").textContent = note;
  }).catch(() => { $("#levers-table tbody").innerHTML = "<tr><td colspan=5>Run python -m breakpoint design to produce this table.</td></tr>"; });

  // ---------- wire up ----------
  const outs = { imp: (v) => `${v} N·s`, payload: (v) => `${v} kg`, reach: (v) => `${Math.round(v * 100)} cm`, friction: (v) => `μ ${(+v).toFixed(2)}`, latency: (v) => `${v} ms`, chunk: (v) => (+v ? `${v} ms` : "none"),
    strength: (v) => `${Math.round(v * 100)}%`, step: (v) => `${Math.round(v * 100)} cm` };
  Object.keys(outs).forEach((id) => {
    const el = $("#" + id);
    el.addEventListener("input", () => { $(`#${id}-out`).textContent = outs[id](el.value); if (id !== "imp") refreshEnvelope(); });
  });
  const syncLevers = () => {
    document.querySelectorAll('input[name="lever"]').forEach((c) => { c.disabled = onWheels(); });
    document.querySelectorAll('input[name="ctrl"]').forEach((c) => {
      c.disabled = onWheels() || (c.value !== "analytic" && !NETS()[c.value]);
    });
    document.querySelectorAll('input[name="ltest"]').forEach((c) => { c.disabled = onWheels() || !useLearned(); });
  };
  document.querySelectorAll('input[name="ctrl"]').forEach((c) => c.addEventListener("change", () => { syncLevers(); refreshEnvelope(); shove(last.dir); }));
  document.querySelectorAll('input[name="ltest"]').forEach((c) => c.addEventListener("change", () => { refreshEnvelope(); shove(last.dir); }));
  if (window.BreakpointPolicy) {
    fetch("/assets/data/stepper_audited.json").then((r) => (r.ok ? r.json() : null)).then((w) => {
      if (!w || w.mode === "hip") return;
      audited = window.BreakpointPolicy.makeStepper(w);
      syncLevers();
      if (START_CTRL === "audited") {
        document.querySelector('input[name="ctrl"][value="audited"]').checked = true;
        document.querySelectorAll('input[name="ltest"]').forEach((c) => { c.checked = START_LTEST.includes(c.value); });
        syncLevers(); refreshEnvelope(); shove(last.dir);
      }
    }).catch(() => {});
    fetch("/assets/data/stepper_hardened.json").then((r) => (r.ok ? r.json() : null)).then((w) => {
      if (!w || w.mode === "hip") return;
      hardened = window.BreakpointPolicy.makeStepper(w);
      syncLevers();
      if (START_CTRL === "hardened") {
        document.querySelector('input[name="ctrl"][value="hardened"]').checked = true;
        const lt = START_LTEST;
        document.querySelectorAll('input[name="ltest"]').forEach((c) => { c.checked = lt.includes(c.value); });
        syncLevers(); refreshEnvelope(); shove(last.dir);
      }
    }).catch(() => {});
    fetch("/assets/data/stepper.json").then((r) => (r.ok ? r.json() : null)).then((w) => {
      if (!w || w.mode === "hip") return; // a hip policy commands the torso, not the footstep
      learned = window.BreakpointPolicy.makeStepper(w);
      syncLevers();
      if (START_CTRL === "learned") {
        document.querySelector('input[name="ctrl"][value="learned"]').checked = true;
        const lt = START_LTEST;
        document.querySelectorAll('input[name="ltest"]').forEach((c) => { c.checked = lt.includes(c.value); });
        syncLevers();
        refreshEnvelope(); shove(last.dir);
      }
    }).catch(() => {});
  }
  document.querySelectorAll('input[name="body"]').forEach((r) => r.addEventListener("change", () => { syncLevers(); shove(last.dir); drawCapMap(); }));
  document.querySelectorAll('input[name="lever"]').forEach((c) => c.addEventListener("change", () => { refreshEnvelope(); shove(last.dir); }));
  document.querySelectorAll(".dir-pad button").forEach((b) => b.addEventListener("click", () => shove(+b.dataset.d)));
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    const px = (e.clientX - r.left) * canvas.width / r.width, py = (e.clientY - r.top) * canvas.height / r.height;
    const [cx, cy] = shownCom || toScreen(0, 0, { sx: 0, sy: 0 });
    // click position in the robot frame (x forward = up, y left = screen left); the shove travels from it to the robot
    const X = -(py - cy), Y = -(px - cx);
    const dir = Math.round(Math.atan2(-Y, -X) * 180 / Math.PI);
    shove(dir);
  });
  canvas.addEventListener("keydown", (e) => {
    const map = { ArrowLeft: 90, ArrowRight: -90, ArrowUp: 0, ArrowDown: 180 }; // arrow = way the robot is pushed
    if (e.key in map) { e.preventDefault(); shove(map[e.key]); }
  });
  // ---------- in-page index: highlight the section in view ----------
  const indexLinks = [...document.querySelectorAll(".hum-index a")];
  if ("IntersectionObserver" in window && indexLinks.length) {
    const byId = new Map(indexLinks.map((l) => [l.getAttribute("href").slice(1), l]));
    const io = new IntersectionObserver((entries) => {
      entries.filter((e) => e.isIntersecting).forEach((e) => {
        const id = e.target.id || (e.target.querySelector("h2") || {}).id;
        if (!byId.has(id)) return;
        indexLinks.forEach((l) => l.removeAttribute("aria-current"));
        byId.get(id).setAttribute("aria-current", "true");
      });
    }, { rootMargin: "-80px 0px -60% 0px" });
    byId.forEach((_, id) => { const el = document.getElementById(id); if (el) io.observe(id === "lab" ? el : el.closest("section") || el); });
    // above the lab (back at the intro), nothing is current
    const lab = document.getElementById("lab");
    window.addEventListener("scroll", () => {
      if (lab && lab.getBoundingClientRect().top > 140) indexLinks.forEach((l) => l.removeAttribute("aria-current"));
    }, { passive: true });
  }

  // ---------- shareable scenario links: the controls live in the query string ----------
  const SLIDERS = ["imp", "payload", "reach", "friction", "latency", "chunk", "strength", "step"];
  let urlReady = false; // do not rewrite the address until the link's own state has been applied
  function readUrl() {
    const q = new URLSearchParams(location.search);
    SLIDERS.forEach((id) => {
      const raw = (q.get(id) || "").trim(), el = $("#" + id), v = Number(raw);
      if (/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(raw) && Number.isFinite(v)) { // a plain decimal; "" and hex are ignored
        el.value = String(Math.min(+el.max, Math.max(+el.min, v)));
        $(`#${id}-out`).textContent = outs[id](el.value);
      }
    });
    const b = q.get("body");
    if (b === "wheeled" || b === "wheel-legged") document.querySelector(`input[name="body"][value="${b}"]`).checked = true;
    const on = (q.get("levers") || "").split(",");
    document.querySelectorAll('input[name="lever"]').forEach((c) => { c.checked = on.includes(c.value); });
    const d = Number(q.get("dir"));
    if (!q.has("dir") || !Number.isFinite(d)) return -90;
    const n = ((Math.round(d) % 360) + 360) % 360; // 0..359, then (-180, 180] so 180 stays "from the front"
    return n > 180 ? n - 360 : n;
  }
  function writeUrl() {
    if (!urlReady) return;
    const q = new URLSearchParams();
    SLIDERS.forEach((id) => { const el = $("#" + id); if (el.value !== el.defaultValue) q.set(id, el.value); });
    if (onWheels()) q.set("body", bodyKind());
    if (useLearned()) {
      q.set("ctrl", ctrlValue());
      const lt = [...document.querySelectorAll('input[name="ltest"]:checked')].map((i) => i.value);
      if (lt.length) q.set("ltest", lt.join(","));
    }
    const on = [...document.querySelectorAll('input[name="lever"]:checked')].map((i) => i.value);
    if (on.length) q.set("levers", on.join(","));
    if (last.dir !== -90) q.set("dir", String(last.dir));
    const qs = q.toString();
    try { history.replaceState(null, "", `${location.pathname}${qs ? `?${qs}` : ""}${location.hash}`); } catch (e) { /* sandboxed frames */ }
  }
  document.querySelector(".hum-controls").addEventListener("input", writeUrl);
  document.querySelector(".hum-controls").addEventListener("change", writeUrl);
  const copyBtn = $("#copy-link");
  if (copyBtn) copyBtn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); copyBtn.textContent = "Link copied"; }
    catch (e) { copyBtn.textContent = "Copy the address bar"; }
    setTimeout(() => { copyBtn.textContent = "Copy a link to this scenario"; }, 2000);
  });

  const startDir = readUrl();
  syncLevers();
  drawFrame({ com: [], capture: [], footsteps: [] }, 0, { sx: 0, sy: 0 });
  refreshEnvelope();
  shove(startDir); // the address already describes this state: do not rewrite it on load
  urlReady = true;
})();
