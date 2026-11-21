// Simulation view — replays a simulated run on a map: cars move, conflicts light up.
// Reads data/sim/<scene>.json (made by scripts/export_simulation_data.py). Plain canvas, no libraries.
import { sceneId } from "../data.js";
import { pageHead, callout, esc } from "./ui.js";

const NAMES = {
  safe_interaction: "Safe interaction", potentially_dangerous: "Potentially dangerous",
  near_miss: "Near miss", after_intervention: "After intervention",
};
const ORDER = Object.keys(NAMES);
const BLURB = {
  safe_interaction: "Calm traffic. Few or no conflicts.",
  potentially_dangerous: "Heavier flow with some tight gaps.",
  near_miss: "Aggressive traffic that produces many near misses.",
  after_intervention: "The near-miss junction after a safety fix.",
};
const COL = { high: "#ff5a47", medium: "#ffa21f", car: "#cfcbbd", road: "#2b2c2e", junction: "#343537", bg: "#17181a" };
const SPEEDS = [1, 2, 4, 8];
const cache = new Map();

async function getJson(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(path).then((r) => {
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      return r.json();
    }));
  }
  return cache.get(path);
}

const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export async function renderSimulation(root) {
  let index;
  try {
    index = await getJson("data/sim/index.json");
  } catch {
    root.innerHTML = pageHead("Simulation", "Watch the simulated traffic") +
      `<div class="empty"><p style="font-weight:600;color:var(--ink)">No simulation files yet.</p>
       <p>Run <code>python scripts/export_simulation_data.py</code>, then reload.</p></div>`;
    return;
  }
  const parse = (id) => { const m = id.match(/^(.*)_s(\d+)$/); return { scenario: m[1], seed: m[2] }; };
  const seeds = [...new Set(index.map((id) => parse(id).seed))];
  const st = { ...parse(index.includes(sceneId()) ? sceneId() : index[0]) };
  const view = { t: 0, playing: true, speed: 2, zoom: true, cx: 100, cy: 100, half: 105, data: null, net: null,
                 byId: new Map(), activeKey: "", recorder: null, chunks: [] };

  root.innerHTML = pageHead("Simulation", "Watch the traffic move and see exactly where and why conflicts happen") +
    callout(`<span class="lede">How to read it:</span> grey boxes are cars. When the model flags a conflict, the two
      cars turn <b style="color:${COL.high}">red</b> (high risk) or <b style="color:${COL.medium}">orange</b> (medium risk) and
      are joined by a line. The view zooms in on the conflict automatically. Click any conflict in the list to jump to it.`) +
    `<section class="panel sim-bar">
       <div class="sim-row"><span class="sim-lab">Scenario</span><div class="seg" id="sim-scn"></div></div>
       <div class="sim-row"><span class="sim-lab">Run</span><div class="seg" id="sim-seed"></div>
         <span class="sim-blurb" id="sim-blurb"></span></div>
     </section>
     <div class="sim-grid">
       <section class="panel sim-stage">
         <canvas id="sim-canvas" aria-label="Traffic simulation replay"></canvas>
         <div class="sim-ctl">
           <button class="btn btn-primary" id="sim-play">Pause</button>
           <button class="btn btn-ghost" id="sim-restart">Restart</button>
           <button class="btn btn-ghost" id="sim-next">Next conflict</button>
           <div class="seg" id="sim-speed"></div>
           <label class="sim-check"><input type="checkbox" id="sim-zoom" checked> Auto-zoom</label>
         </div>
         <input type="range" id="sim-scrub" min="0" max="1000" value="0" aria-label="Time">
         <div class="sim-ctl">
           <span class="sim-time" id="sim-time">0:00</span>
           <span style="flex:1"></span>
           <button class="btn btn-ghost" id="sim-snap">Save picture</button>
           <button class="btn btn-ghost" id="sim-rec">Record clip</button>
         </div>
         <div class="sim-why" id="sim-why"></div>
       </section>
       <section class="panel sim-side">
         <p class="sec-title">Conflicts in this run</p>
         <p class="sec-find" id="sim-count"></p>
         <div id="sim-list" class="sim-list"></div>
       </section>
     </div>`;

  const $ = (id) => root.querySelector("#" + id);
  const canvas = $("sim-canvas");
  const ctx = canvas.getContext("2d");

  function buildSeg(el, items, active, onPick) {
    el.innerHTML = items.map(([v, label]) =>
      `<button type="button" data-v="${esc(v)}" class="${String(v) === String(active) ? "on" : ""}">${esc(label)}</button>`).join("");
    el.onclick = (e) => { const b = e.target.closest("button"); if (b) onPick(b.dataset.v); };
  }
  const has = (sc, sd) => index.includes(`${sc}_s${sd}`);
  function drawControls() {
    buildSeg($("sim-scn"), ORDER.filter((s) => seeds.some((sd) => has(s, sd))).map((s) => [s, NAMES[s]]), st.scenario,
      (v) => { st.scenario = v; if (!has(v, st.seed)) st.seed = seeds.find((sd) => has(v, sd)); drawControls(); load(); });
    buildSeg($("sim-seed"), seeds.filter((sd) => has(st.scenario, sd)).map((sd) => [sd, `Run ${sd}`]), st.seed,
      (v) => { st.seed = v; drawControls(); load(); });
    buildSeg($("sim-speed"), SPEEDS.map((s) => [s, `${s}×`]), view.speed, (v) => { view.speed = +v; drawControls(); });
    $("sim-blurb").textContent = BLURB[st.scenario] || "";
  }

  async function load() {
    const id = `${st.scenario}_s${st.seed}`;
    [view.data, view.net] = await Promise.all([getJson(`data/sim/${id}.json`), getJson("data/sim/network.json")]);
    view.byId = new Map(view.data.vehicles.map((v) => [v.id, { ...v, h: 0 }]));
    view.t = 0; view.activeKey = ""; view.playing = true; $("sim-play").textContent = "Pause";
    view.half = 105; view.cx = 100; view.cy = 100;
    const ev = view.data.events;
    const hi = ev.filter((e) => e.level === "high").length;
    $("sim-count").textContent = ev.length
      ? `${ev.length} conflicts (${hi} high risk). Click one to watch it.` : "No conflicts were flagged in this run.";
    $("sim-list").innerHTML = ev.length ? ev.slice().sort((a, b) => a.t0 - b.t0).map((e) =>
      `<button type="button" class="sim-ev" data-id="${esc(e.id)}">
         <span class="pill ${e.level}">${esc(e.level)}</span>
         <span class="sim-ev-t">${esc(e.type)}</span>
         <span class="sim-ev-m">${mmss(e.t0)} · risk ${e.risk}%</span></button>`).join("")
      : `<div class="empty" style="padding:18px">Nothing dangerous happened here, which is the point of this scenario.</div>`;
    $("sim-why").innerHTML = "";
  }

  // ---------- geometry ----------
  function resize() {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(w * 0.72 * dpr);
    canvas.style.height = `${w * 0.72}px`;
  }
  const scale = () => canvas.height / (view.half * 2 * 0.72);                 // px per metre, fits `half` metres vertically
  const sx = (x) => canvas.width / 2 + (x - view.cx) * scale();
  const sy = (y) => canvas.height / 2 - (y - view.cy) * scale();

  function posOf(v, i) {
    const k = i - v.i0;
    if (k < 0 || k > v.x.length - 1) return null;
    const k0 = Math.floor(k), k1 = Math.min(k0 + 1, v.x.length - 1), f = k - k0;
    return [(v.x[k0] + (v.x[k1] - v.x[k0]) * f) / 10, (v.y[k0] + (v.y[k1] - v.y[k0]) * f) / 10, k0, k1];
  }

  function activeEvents(t) {
    return view.data.events.filter((e) => t >= e.t0 && t <= e.t1)
      .sort((a, b) => (a.level === b.level ? b.risk - a.risk : a.level === "high" ? -1 : 1));
  }

  function drawRoad() {
    const s = scale();
    ctx.lineCap = "butt"; ctx.lineJoin = "round";
    for (const l of view.net.lanes) {
      ctx.beginPath();
      l.p.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y))));
      ctx.strokeStyle = COL.road; ctx.lineWidth = l.w * s; ctx.stroke();
    }
    ctx.fillStyle = COL.junction;
    for (const j of view.net.junctions) {
      ctx.beginPath(); j.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y)))); ctx.closePath(); ctx.fill();
    }
  }

  function drawCar(x, y, h, color, glow) {
    const s = scale(), L = 4.6 * s, W = 2.0 * s;
    ctx.save(); ctx.translate(sx(x), sy(y)); ctx.rotate(-h);
    if (glow) { ctx.shadowColor = color; ctx.shadowBlur = 14 * (canvas.width / 900); }
    ctx.fillStyle = color; ctx.beginPath(); ctx.roundRect(-L / 2, -W / 2, L, W, W * 0.3); ctx.fill();
    ctx.restore();
  }

  function frame(now) {
    if (!canvas.isConnected) return;                                    // view was closed: stop the loop
    const dt = Math.min((now - (frame.last || now)) / 1000, 0.1); frame.last = now;
    const d = view.data;
    if (d) {
      if (view.playing) {
        view.t += dt * view.speed;
        if (view.t >= d.duration) view.t = 0;
      }
      draw();
    }
    requestAnimationFrame(frame);
  }

  function draw() {
    const d = view.data, i = view.t / d.dt, act = activeEvents(view.t), lead = act[0];
    // camera: ease toward the conflict or back to the full map
    let tx = 100, ty = 100, th = 105;
    if (view.zoom && lead) {
      const a = view.byId.get(lead.a), b = view.byId.get(lead.b), pa = a && posOf(a, i), pb = b && posOf(b, i);
      if (pa && pb) { tx = (pa[0] + pb[0]) / 2; ty = (pa[1] + pb[1]) / 2; th = Math.max(28, Math.hypot(pa[0] - pb[0], pa[1] - pb[1]) * 1.4); }
    }
    const k = 0.12;
    view.cx += (tx - view.cx) * k; view.cy += (ty - view.cy) * k; view.half += (th - view.half) * k;

    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawRoad();
    const hot = new Map();
    act.forEach((e) => { [e.a, e.b].forEach((id) => { if (!hot.has(id) || e.level === "high") hot.set(id, e.level); }); });

    for (const v of view.byId.values()) {
      const p = posOf(v, i); if (!p) continue;
      const k0 = p[2], k1 = p[3] > k0 ? p[3] : Math.max(k0 - 1, 0);
      const dx = (v.x[k1] - v.x[k0]) * (p[3] > k0 ? 1 : -1), dy = (v.y[k1] - v.y[k0]) * (p[3] > k0 ? 1 : -1);
      if (Math.hypot(dx, dy) > 0.5) v.h = Math.atan2(dy, dx);                // keep last heading when stopped
      const lvl = hot.get(v.id);
      drawCar(p[0], p[1], v.h, lvl ? COL[lvl] : COL.car, !!lvl);
    }
    for (const e of act) {                                                  // conflict links and labels
      const a = view.byId.get(e.a), b = view.byId.get(e.b), pa = a && posOf(a, i), pb = b && posOf(b, i);
      if (!pa || !pb) continue;
      ctx.strokeStyle = COL[e.level]; ctx.lineWidth = Math.max(2, canvas.width / 450); ctx.setLineDash([8, 6]);
      ctx.beginPath(); ctx.moveTo(sx(pa[0]), sy(pa[1])); ctx.lineTo(sx(pb[0]), sy(pb[1])); ctx.stroke(); ctx.setLineDash([]);
      const mx = (sx(pa[0]) + sx(pb[0])) / 2, my = (sy(pa[1]) + sy(pb[1])) / 2, fs = Math.round(canvas.width / 48);
      const txt = `${e.type} · ${e.risk}%`;
      ctx.font = `700 ${fs}px system-ui, sans-serif`; const w = ctx.measureText(txt).width + fs;
      ctx.fillStyle = "rgba(20,20,22,.88)"; ctx.beginPath(); ctx.roundRect(mx - w / 2, my - fs * 2.1, w, fs * 1.5, 6); ctx.fill();
      ctx.fillStyle = COL[e.level]; ctx.textAlign = "center"; ctx.fillText(txt, mx, my - fs * 1.0); ctx.textAlign = "left";
    }
    // HUD (drawn on the canvas so saved pictures and clips include it)
    const fs = Math.round(canvas.width / 46);
    ctx.font = `600 ${fs}px ui-monospace, monospace`; ctx.fillStyle = "rgba(241,238,227,.9)";
    ctx.fillText(`${NAMES[st.scenario]} · run ${st.seed} · ${mmss(view.t)}`, fs * 0.8, fs * 1.6);

    $("sim-time").textContent = `${mmss(view.t)} / ${mmss(d.duration)}`;
    const sc = $("sim-scrub"); if (document.activeElement !== sc) sc.value = String(Math.round((view.t / d.duration) * 1000));
    const key = act.map((e) => e.id).join("|");
    if (key !== view.activeKey) {                                           // update the text panel only when something changes
      view.activeKey = key;
      $("sim-why").innerHTML = lead
        ? `<span class="pill ${lead.level}">${esc(lead.level)} risk ${lead.risk}%</span> <b>${esc(lead.type)}</b>${
            lead.ttc != null ? ` · closest time to collision ${lead.ttc} s` : ""}<br><span class="sim-why-t">${esc(lead.why)}</span>`
        : `<span class="sim-why-t">No conflict right now. Cars drive normally.</span>`;
      root.querySelectorAll(".sim-ev").forEach((b) => b.classList.toggle("now", act.some((e) => e.id === b.dataset.id)));
    }
  }

  // ---------- controls ----------
  const jump = (t) => { view.t = Math.max(0, t); view.half = Math.min(view.half, 105); };
  $("sim-play").onclick = () => { view.playing = !view.playing; $("sim-play").textContent = view.playing ? "Pause" : "Play"; };
  $("sim-restart").onclick = () => jump(0);
  $("sim-next").onclick = () => {
    const nxt = view.data.events.filter((e) => e.t0 - 3 > view.t + 0.5).sort((a, b) => a.t0 - b.t0)[0] || view.data.events.slice().sort((a, b) => a.t0 - b.t0)[0];
    if (nxt) { jump(nxt.t0 - 3); view.playing = true; $("sim-play").textContent = "Pause"; }
  };
  $("sim-zoom").onchange = (e) => { view.zoom = e.target.checked; };
  $("sim-scrub").oninput = (e) => { view.t = (e.target.value / 1000) * view.data.duration; };
  $("sim-list").onclick = (e) => {
    const b = e.target.closest(".sim-ev"); if (!b) return;
    const ev = view.data.events.find((x) => x.id === b.dataset.id);
    if (ev) { jump(ev.t0 - 3); view.playing = true; $("sim-play").textContent = "Pause"; canvas.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  };
  const save = (blob, name) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); };
  $("sim-snap").onclick = () => canvas.toBlob((b) => save(b, `${st.scenario}_s${st.seed}_${mmss(view.t).replace(":", "m")}s.png`));
  $("sim-rec").onclick = () => {
    const btn = $("sim-rec");
    if (view.recorder) { view.recorder.stop(); return; }
    if (!canvas.captureStream || !window.MediaRecorder) { btn.textContent = "Not supported here"; return; }
    view.chunks = []; view.recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm" });
    view.recorder.ondataavailable = (e) => e.data.size && view.chunks.push(e.data);
    view.recorder.onstop = () => { save(new Blob(view.chunks, { type: "video/webm" }), `${st.scenario}_s${st.seed}.webm`); view.recorder = null; btn.textContent = "Record clip"; };
    view.recorder.start(); btn.textContent = "Stop and save";
  };
  window.addEventListener("resize", resize);

  drawControls(); resize(); await load(); requestAnimationFrame(frame);
}
