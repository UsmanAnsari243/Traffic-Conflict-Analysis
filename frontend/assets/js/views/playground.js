// Interactive Risk Calculator — wired strictly to POST /api/predict (no client-side synthetic presets or fake approximations)
import { render, chartColors as C, chartFont } from "../charts.js";
import { data, dataSource, isRealVideoMode } from "../data.js";
import { pageHead, sectionHead, pill, esc, disclosurePanel } from "./ui.js";

function seedFromActiveEvent() {
  const rep = data()?.raw_report;
  const ev = rep?.events?.[0];
  if (ev) {
    return {
      dist: Math.max(2, Math.min(50, Math.round(Number(ev.distance_m ?? 10)))),
      v1: Math.max(0, Math.min(120, Math.round(Number(ev.closing_speed_kmh ?? 40)))),
      v2: 20,
      angleDeg: ev.conflict_type?.toLowerCase().includes("head") ? 175 : (ev.conflict_type?.toLowerCase().includes("cross") ? 90 : 5),
      decel: 2.0,
      inZone: Boolean(ev.conflict_type?.toLowerCase().includes("cross")),
      density: "med",
      sourceNote: `Starting values from event ${ev.event_id} (${ev.conflict_type}); inputs the event does not record are illustrative defaults`,
    };
  }
  return {
    dist: 12,
    v1: 50,
    v2: 30,
    angleDeg: 0,
    decel: 1.5,
    inZone: false,
    density: "med",
    sourceNote: "Manual single-pair parameter sensitivity calculator",
  };
}

function pairGeometryPreview(params) {
  const { dist, v1, v2, angleDeg } = params;
  const s1 = v1 / 3.6;
  const s2 = v2 / 3.6;
  const rad = (angleDeg * Math.PI) / 180.0;
  let dx = dist, dy = 0, vx2 = s2 * Math.cos(rad), vy2 = s2 * Math.sin(rad);
  if (angleDeg < 45) {
    const lat = angleDeg > 20 ? 2.2 : 0.0;
    dx = Math.sqrt(Math.max(dist * dist - lat * lat, 0.25));
    dy = lat;
    vy2 = -s2 * Math.sin(rad);
  } else if (angleDeg <= 135) {
    dx = dist * Math.cos(rad * 0.5);
    dy = -dist * Math.sin(rad * 0.5);
  }
  const closingSpeedMs = -(dx * (vx2 - s1) + dy * vy2) / Math.max(dist, 0.1);
  return { dist, dx, dy, vx2, vy2, s1, closingSpeed: +(closingSpeedMs * 3.6).toFixed(1) };
}

export function renderPlayground(root) {
  const seeded = seedFromActiveEvent();
  const draftKey = `tca_calc_draft_${isRealVideoMode() ? (dataSource().job_id || "real") : "default"}`;
  let savedDraft = null;
  try {
    const raw = sessionStorage.getItem(draftKey);
    if (raw) savedDraft = JSON.parse(raw);
  } catch { /* ignore */ }
  const initialParams = {
    dist: seeded.dist,
    v1: seeded.v1,
    v2: seeded.v2,
    angleDeg: seeded.angleDeg,
    decel: seeded.decel,
    inZone: seeded.inZone,
    density: seeded.density,
  };
  let currentParams = savedDraft && typeof savedDraft === "object"
    ? { ...initialParams, ...savedDraft }
    : { ...initialParams };
  let lastLevel = "safe";

  root.innerHTML = `
    ${pageHead(
      "Risk Sensitivity Calculator",
      isRealVideoMode()
        ? `${esc(seeded.sourceNote)} — interactive single-pair evaluation wired to calibrated HistGBM + TreeSHAP.`
        : "Interactive single-pair kinematic sensitivity explorer backed exclusively by POST /api/predict (HistGBM + TreeSHAP)."
    )}

    <div class="grid c2" style="align-items:start">
      <section class="panel pad-lg">
        ${sectionHead(
          "Pairwise Kinematic Inputs",
          "Adjust distance, speeds, approach angle, braking & context to inspect live model sensitivity",
          `<button type="button" class="btn btn-secondary btn-sm" id="ctrl-reset" title="Reset inputs to seeded event defaults">Reset Defaults</button>`
        )}

        <div style="display:flex;flex-direction:column;gap:18px">
          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-dist">Center-to-Center Gap</label>
              <span class="slider-val" id="val-dist">${currentParams.dist} m</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-dist" min="2" max="50" step="1" value="${currentParams.dist}">
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-v1">Road User #1 Speed</label>
              <span class="slider-val" id="val-v1">${currentParams.v1} km/h</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-v1" min="0" max="120" step="5" value="${currentParams.v1}">
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-v2">Road User #2 Speed</label>
              <span class="slider-val" id="val-v2">${currentParams.v2} km/h</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-v2" min="0" max="120" step="5" value="${currentParams.v2}">
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-angle">Approach Angle</label>
              <span class="slider-val" id="val-angle">${currentParams.angleDeg}°</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-angle" min="0" max="180" step="5" value="${currentParams.angleDeg}">
            <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);font-family:var(--mono)">
              <span>0° Rear-End</span><span>45° Merge</span><span>90° Crossing</span><span>180° Head-on</span>
            </div>
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-decel">Braking Deceleration</label>
              <span class="slider-val" id="val-decel">${currentParams.decel} m/s²</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-decel" min="0" max="8" step="0.5" value="${currentParams.decel}">
          </div>

          <details class="disclosure-inline" id="calc-context-disclosure">
            <summary>Junction Context &amp; Traffic Density Presets</summary>
            <div class="disclosure-inline-body" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
              <label style="display:inline-flex;align-items:center;gap:8px;font-size:13px;font-weight:500;cursor:pointer;color:var(--ink-2)">
                <input type="checkbox" id="ctrl-zone" ${currentParams.inZone ? "checked" : ""}>
                Inside Junction Zone
              </label>

              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                <span style="font-size:12px;color:var(--muted)" id="density-lbl">Pairs in frame:</span>
                <div class="seg" id="ctrl-density-seg" role="group" aria-labelledby="density-lbl">
                  <button type="button" data-d="low" class="${currentParams.density === "low" ? "on" : ""}" aria-pressed="${currentParams.density === "low" ? "true" : "false"}" title="Preset: 8 road-user pairs in the frame">Low (8)</button>
                  <button type="button" data-d="med" class="${currentParams.density === "med" ? "on" : ""}" aria-pressed="${currentParams.density === "med" ? "true" : "false"}" title="Preset: 35 road-user pairs in the frame">Med (35)</button>
                  <button type="button" data-d="high" class="${currentParams.density === "high" ? "on" : ""}" aria-pressed="${currentParams.density === "high" ? "true" : "false"}" title="Preset: 75 road-user pairs in the frame">High (75)</button>
                </div>
              </div>
            </div>
          </details>
        </div>
      </section>

      <div style="display:flex;flex-direction:column;gap:16px">
        <div id="verdict-card" class="panel pad-lg" aria-live="polite"></div>

        <div class="panel pad-lg">
          ${sectionHead("2D Kinematic Approach Vector", "Velocity vectors and separation corridor")}
          <div style="background:#FAF6F1;border:1px solid var(--border);border-radius:14px;padding:10px;display:flex;justify-content:center">
            <canvas id="arena-canvas" width="460" height="210" role="img" aria-label="2D kinematic approach vector arena" style="width:100%;height:auto;display:block"></canvas>
          </div>
        </div>

        ${disclosurePanel({
          id: "calc-shap-disclosure",
          title: "TreeSHAP Feature Attribution",
          subtitle: "Server-computed log-odds contributions per kinematic input.",
          badge: "Live /api/predict",
          open: false,
          bodyHtml: `<div id="factor-chart" class="chart" style="height:200px"></div>`,
        })}
      </div>
    </div>
  `;

  const ctrlDist = root.querySelector("#ctrl-dist");
  const ctrlV1 = root.querySelector("#ctrl-v1");
  const ctrlV2 = root.querySelector("#ctrl-v2");
  const ctrlAngle = root.querySelector("#ctrl-angle");
  const ctrlDecel = root.querySelector("#ctrl-decel");
  const ctrlZone = root.querySelector("#ctrl-zone");
  const densitySeg = root.querySelector("#ctrl-density-seg");

  const valDist = root.querySelector("#val-dist");
  const valV1 = root.querySelector("#val-v1");
  const valV2 = root.querySelector("#val-v2");
  const valAngle = root.querySelector("#val-angle");
  const valDecel = root.querySelector("#val-decel");

  const verdictCard = root.querySelector("#verdict-card");
  const arenaCanvas = root.querySelector("#arena-canvas");
  const factorChartEl = root.querySelector("#factor-chart");

  function drawCarFootprint(ctx, cx, cy, angleRad, color, label, placeBelow = false) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-angleRad);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(-14, -7, 28, 14, 4);
    ctx.fill();
    ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
    ctx.fillRect(3, -5, 6, 10);
    ctx.restore();
    ctx.fillStyle = "#1A1816";
    ctx.font = "600 11px 'Montserrat', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, cx, placeBelow ? cy + 24 : cy - 15);
    ctx.textAlign = "left";
  }

  function drawArena(geom) {
    if (!arenaCanvas) return;
    const ctx = arenaCanvas.getContext("2d");
    const W = arenaCanvas.width, H = arenaCanvas.height;
    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(124, 113, 103, 0.14)";
    ctx.lineWidth = 1;
    for (let x = 40; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 35; y < H; y += 35) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    const centerX = W / 2, centerY = H / 2;
    const pxPerM = Math.min(5.6, 145.0 / Math.max(geom.dist || 10, 6));
    const x1 = Math.max(48, Math.min(W - 48, centerX - 0.5 * geom.dx * pxPerM));
    const y1 = Math.max(34, Math.min(H - 34, centerY + 0.5 * geom.dy * pxPerM));
    const x2 = Math.max(48, Math.min(W - 48, centerX + 0.5 * geom.dx * pxPerM));
    const y2 = Math.max(34, Math.min(H - 34, centerY - 0.5 * geom.dy * pxPerM));

    const clampVec = (vx, vy) => {
      const m = Math.hypot(vx, vy);
      if (m < 0.1) return [0, 0];
      const L = Math.min(m * 1.9, 54);
      return [L * vx / m, L * vy / m];
    };
    const drawArrowTip = (fx, fy, tx, ty, col) => {
      const L = Math.hypot(tx - fx, ty - fy);
      if (L < 6) return;
      const ang = Math.atan2(ty - fy, tx - fx);
      ctx.save();
      ctx.translate(tx, ty);
      ctx.rotate(ang);
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(4, 0);
      ctx.lineTo(-5, -3.5);
      ctx.lineTo(-5, 3.5);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };

    ctx.strokeStyle = "rgba(124, 113, 103, 0.45)";
    ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.setLineDash([]);

    const closePair = Math.hypot(x2 - x1, y2 - y1) < 95;
    const [ax1, ay1] = clampVec(geom.s1, 0);
    ctx.strokeStyle = C.accent; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 + ax1, y1 - ay1); ctx.stroke();
    drawArrowTip(x1, y1, x1 + ax1, y1 - ay1, C.accent);
    drawCarFootprint(ctx, x1, y1, 0, C.accent, "#1 Subject", false);

    const v2Color = geom.level === "high" ? C.high : geom.level === "medium" ? C.medium : C.good;
    const h2 = (Math.abs(geom.vx2) + Math.abs(geom.vy2)) > 0.1
      ? Math.atan2(geom.vy2, geom.vx2)
      : (currentParams.angleDeg * Math.PI) / 180.0;
    const [ax2, ay2] = clampVec(geom.vx2, geom.vy2);
    ctx.strokeStyle = v2Color; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 + ax2, y2 - ay2); ctx.stroke();
    drawArrowTip(x2, y2, x2 + ax2, y2 - ay2, v2Color);
    drawCarFootprint(ctx, x2, y2, h2, v2Color, "#2 Target", closePair);

    const hudTxt = `GAP ${Math.round(geom.dist * 10) / 10} m | CLOSING ${geom.closingSpeed} km/h`;
    ctx.font = "600 11px 'Montserrat', sans-serif";
    const hudW = ctx.measureText(hudTxt).width + 18;
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath(); ctx.roundRect(10, 8, hudW, 24, 12); ctx.fill();
    ctx.strokeStyle = "#D9CABC"; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = "#1A1816";
    ctx.fillText(hudTxt, 19, 24);
  }

  let animGeom = null;
  let animRaf = 0;
  function animateArenaTo(targetGeom) {
    const reduceMotion = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduceMotion || !animGeom) {
      animGeom = { ...targetGeom };
      drawArena(animGeom);
      return;
    }
    const startGeom = { ...animGeom };
    const t0 = performance.now();
    const dur = 160;
    if (animRaf) cancelAnimationFrame(animRaf);
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / dur);
      const ease = 1 - (1 - p) ** 3;
      const lerp = (a, b) => a + (b - a) * ease;
      animGeom = {
        ...targetGeom,
        dist: lerp(startGeom.dist, targetGeom.dist),
        dx: lerp(startGeom.dx, targetGeom.dx),
        dy: lerp(startGeom.dy, targetGeom.dy),
        s1: lerp(startGeom.s1, targetGeom.s1),
        vx2: lerp(startGeom.vx2, targetGeom.vx2),
        vy2: lerp(startGeom.vy2, targetGeom.vy2),
      };
      drawArena(animGeom);
      if (p < 1 && root.isConnected) {
        animRaf = requestAnimationFrame(tick);
      } else {
        animGeom = { ...targetGeom };
        drawArena(animGeom);
      }
    };
    animRaf = requestAnimationFrame(tick);
  }

  let reqSeq = 0;
  let debounceTimer = null;

  function renderTelemetry(res, baseGeom) {
    const lvlStr = String(res.level || "safe").toLowerCase();
    const isMl = res.modelSource === "ml_gbm";
    const sourceLabel = isMl ? "Live ML — HistGBM + TreeSHAP" : "Server Kinematic Rule Scorer";
    const sourceColor = isMl ? "var(--accent-text)" : "var(--muted)";
    const riskColor = lvlStr === "high" ? "var(--high)" : lvlStr === "medium" ? "var(--medium)" : "var(--good)";

    const overrideBadge = res.kinematicOverride
      ? `<div style="margin-top:10px;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          ${pill("medium", "Physical Override Applied")}
          <span class="num" style="font-size:12px;color:var(--ink-2)">Raw ${esc(res.rawModelScore)}% &rarr; Adjusted ${esc(res.riskScore)}%</span>
        </div>`
      : "";

    verdictCard.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
        <div>
          <span style="font-family:var(--font);font-size:10.5px;font-weight:700;letter-spacing:0.08em;color:${sourceColor};text-transform:uppercase">
            ${esc(sourceLabel)}
          </span>
          <h2 style="margin:3px 0 0;font-size:21px;font-weight:700;color:var(--ink)">${esc(res.conflictType)}</h2>
        </div>
        ${pill(lvlStr, `${lvlStr.toUpperCase()} RISK`)}
      </div>
      ${overrideBadge}
      <div class="telemetry-grid">
        <div class="tcard"><div class="tcard-lbl">Risk Score</div><div class="tcard-val" style="color:${riskColor}">${esc(res.riskScore)}%</div></div>
        <div class="tcard"><div class="tcard-lbl">TTC (2D)</div><div class="tcard-val">${res.ttc != null ? `${esc(res.ttc)} s` : "None"}</div></div>
        <div class="tcard"><div class="tcard-lbl">TTC (OBB)</div><div class="tcard-val">${res.ttcObb != null ? `${esc(res.ttcObb)} s` : "None"}</div></div>
        <div class="tcard"><div class="tcard-lbl">MTTC</div><div class="tcard-val">${res.mttc != null ? `${esc(res.mttc)} s` : "None"}</div></div>
        <div class="tcard"><div class="tcard-lbl">Miss Dist</div><div class="tcard-val">${esc(res.missDistance)} m</div></div>
        <div class="tcard"><div class="tcard-lbl">DRAC</div><div class="tcard-val">${esc(res.drac)} m/s²</div></div>
        <div class="tcard"><div class="tcard-lbl">PSD Ratio</div><div class="tcard-val">${res.psd != null && res.psd < 90 ? esc(res.psd) : "Safe"}</div></div>
        <div class="tcard"><div class="tcard-lbl">Impact &Delta;V</div><div class="tcard-val">${esc(res.deltaV)} km/h</div></div>
      </div>
    `;

    lastLevel = lvlStr;
    animateArenaTo({ ...baseGeom, level: lvlStr });

    const entries = Object.entries(res.factors || {}).sort((a, b) => Math.abs(a[1]) - Math.abs(b[1])).slice(-6);
    const shapOption = {
      grid: { left: 16, right: 56, top: 6, bottom: 2, containLabel: true },
      tooltip: { trigger: "axis" },
      xAxis: { type: "value", show: false },
      yAxis: { type: "category", data: entries.map((e) => e[0]), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: C.ink2, fontSize: 12, fontFamily: chartFont } },
      series: [{
        type: "bar",
        data: entries.map((e) => ({ value: e[1], itemStyle: { color: e[1] >= 0 ? C.accent : C.good, borderRadius: [0, 5, 5, 0] } })),
        barMaxWidth: 16,
        label: { show: true, position: "right", distance: 8, color: C.ink, fontSize: 11.5, fontWeight: 600, fontFamily: chartFont, formatter: (p) => `${p.value >= 0 ? "+" : ""}${p.value}` },
      }],
    };
    const shapDisc = root.querySelector("#calc-shap-disclosure");
    root._lastShapOption = shapOption;
    if (!shapDisc || shapDisc.open) {
      render(factorChartEl, shapOption, 200, "TreeSHAP feature attribution bars");
    }
    if (shapDisc && !shapDisc.dataset.shapToggleBound) {
      shapDisc.dataset.shapToggleBound = "1";
      shapDisc.addEventListener("toggle", () => {
        if (shapDisc.open && root._lastShapOption) {
          render(factorChartEl, root._lastShapOption, 200, "TreeSHAP feature attribution bars");
        }
      });
    }
  }

  function persistDraft() {
    try { sessionStorage.setItem(draftKey, JSON.stringify(currentParams)); } catch { /* ignore */ }
  }

  function update() {
    currentParams = {
      ...currentParams,
      dist: +ctrlDist.value,
      v1: +ctrlV1.value,
      v2: +ctrlV2.value,
      angleDeg: +ctrlAngle.value,
      decel: +ctrlDecel.value,
      inZone: ctrlZone.checked,
    };
    persistDraft();
    valDist.textContent = `${currentParams.dist} m`;
    valV1.textContent = `${currentParams.v1} km/h`;
    valV2.textContent = `${currentParams.v2} km/h`;
    valAngle.textContent = `${currentParams.angleDeg}°`;
    valDecel.textContent = `${currentParams.decel} m/s²`;
    ctrlDist.setAttribute("aria-valuetext", `${currentParams.dist} metres`);
    ctrlV1.setAttribute("aria-valuetext", `${currentParams.v1} kilometres per hour`);
    ctrlV2.setAttribute("aria-valuetext", `${currentParams.v2} kilometres per hour`);
    ctrlAngle.setAttribute("aria-valuetext", `${currentParams.angleDeg} degrees`);
    ctrlDecel.setAttribute("aria-valuetext", `${currentParams.decel} metres per second squared`);

    const geom = pairGeometryPreview(currentParams);
    animateArenaTo({ ...geom, level: lastLevel });
    verdictCard?.setAttribute("aria-busy", "true");

    const seq = ++reqSeq;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(async () => {
      try {
        const resp = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(currentParams),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const mlRes = await resp.json();
        if (seq === reqSeq) {
          if (!mlRes || mlRes.riskScore == null) throw new Error("no score returned");
          verdictCard?.removeAttribute("aria-busy");
          if (factorChartEl) factorChartEl.style.visibility = "";
          renderTelemetry(mlRes, geom);
        }
      } catch {
        if (seq === reqSeq && verdictCard) {
          verdictCard.removeAttribute("aria-busy");
          if (factorChartEl) factorChartEl.style.visibility = "hidden";     // it belongs to the previous inputs
          verdictCard.innerHTML = `<div class="empty" role="status" style="padding:18px;text-align:left">
            <p style="font-weight:700;color:var(--ink);margin:0 0 4px">Live ML Scorer Unavailable</p>
            <p style="margin:0;color:var(--muted);font-size:13px">Start <code>api_server.py</code> to compute HistGBM + TreeSHAP predictions via <code>POST /api/predict</code>.</p>
          </div>`;
        }
      }
    }, 65);
  }

  [ctrlDist, ctrlV1, ctrlV2, ctrlAngle, ctrlDecel, ctrlZone].forEach((el) => el.addEventListener("input", update));
  densitySeg.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-d]");
    if (!b) return;
    currentParams.density = b.dataset.d;
    densitySeg.querySelectorAll("button").forEach((x) => {
      const on = x === b;
      x.classList.toggle("on", on);
      x.setAttribute("aria-pressed", String(on));
    });
    update();
  });

  root.querySelector("#ctrl-reset")?.addEventListener("click", () => {
    try { sessionStorage.removeItem(draftKey); } catch { /* ignore */ }
    currentParams = { ...initialParams };
    ctrlDist.value = String(initialParams.dist);
    ctrlV1.value = String(initialParams.v1);
    ctrlV2.value = String(initialParams.v2);
    ctrlAngle.value = String(initialParams.angleDeg);
    ctrlDecel.value = String(initialParams.decel);
    ctrlZone.checked = !!initialParams.inZone;
    densitySeg.querySelectorAll("button").forEach((x) => {
      const on = x.dataset.d === initialParams.density;
      x.classList.toggle("on", on);
      x.setAttribute("aria-pressed", String(on));
    });
    update();
  });

  update();
}
