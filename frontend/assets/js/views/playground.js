// Interactive Model Sandbox & Real-Time Surrogate Safety Playground
import { render, chartColors as C, chartFont } from "../charts.js";
import { pageHead, sectionHead, pill, esc } from "./ui.js";

const RULE_WEIGHTS = { ttc: 0.45, closing: 0.20, distance: 0.15, braking: 0.10, lateral: 0.10 };

function calculatePhysics(params) {
  const { dist, v1, v2, angleDeg, decel, inZone, density } = params;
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

  const dvx = vx2 - s1;
  const dvy = vy2;
  const closingSpeed = -(dx * dvx + dy * dvy) / Math.max(dist, 0.1);

  const radius = 2.07; // class-specific car/car radius matching pairs.py (4.5m x 1.8m)
  const a = dvx * dvx + dvy * dvy;
  const b = 2 * (dx * dvx + dy * dvy);
  const c = dx * dx + dy * dy - radius * radius;
  const disc = b * b - 4 * a * c;
  let ttc2d = Infinity;
  if (c <= 0) ttc2d = 0;
  else if (disc >= 0 && a > 1e-9) {
    const t = (-b - Math.sqrt(disc)) / (2 * a);
    if (t >= 0) ttc2d = t;
  }

  const tStar = a > 1e-9 ? Math.max(0, -(dx * dvx + dy * dvy) / a) : 0;
  const missDistance = Math.hypot(dx + dvx * tStar, dy + dvy * tStar);

  let ttc = ttc2d;
  if (!isFinite(ttc) && missDistance < radius * 1.25 && closingSpeed > 1.0) {
    ttc = Math.max(dist - radius, 0) / Math.max(closingSpeed, 0.1);
  }
  const ttcCapped = Math.min(Math.max(ttc, 0), 10.0);
  const drac = (isFinite(ttc2d) || missDistance < radius * 1.35) && closingSpeed > 0.2
    ? (Math.max(closingSpeed, 0) ** 2) / (2 * Math.max(dist - radius, 0.25))
    : 0.0;
  const lateralClosing = Math.max(0, -Math.sign(dy || 1) * dvy);

  // Oriented Bounding Box TTC (ego heading = 0)
  const len = 4.5, wid = 1.8;
  const h2 = (Math.abs(vx2) + Math.abs(vy2)) > 0.1 ? Math.atan2(vy2, vx2) : rad;
  const bLon = Math.abs(len * Math.cos(h2)) + Math.abs(wid * Math.sin(h2));
  const bLat = Math.abs(len * Math.sin(h2)) + Math.abs(wid * Math.cos(h2));
  const rx = Math.max(0.5 * (len + bLon), 0.5);
  const ry = Math.max(0.5 * (wid + bLat), 0.4);
  const nx = dx / rx, ny = dy / ry, nvx = dvx / rx, nvy = dvy / ry;
  const ao = nvx * nvx + nvy * nvy;
  const bo = 2 * (nx * nvx + ny * nvy);
  const co = nx * nx + ny * ny - 1.0;
  const disco = bo * bo - 4 * ao * co;
  let ttcObb = Infinity;
  if (co <= 0) ttcObb = 0;
  else if (disco >= 0 && ao > 1e-9) {
    const to = (-bo - Math.sqrt(disco)) / (2 * ao);
    if (to >= 0) ttcObb = to;
  }

  // Acceleration-aware MTTC
  const relAccel = -(dx * decel) / Math.max(dist, 0.1);
  const dEff = Math.max(dist - radius, 0.0);
  const onCorridor = isFinite(ttc2d) || (missDistance < radius * 1.25 && closingSpeed > 0.5);
  let mttc = Infinity;
  if (onCorridor) {
    if (dEff <= 0) {
      mttc = 0;
    } else if (Math.abs(relAccel) < 1e-3) {
      mttc = closingSpeed > 0.1 ? dEff / Math.max(closingSpeed, 0.1) : Infinity;
    } else {
      const mDisc = closingSpeed * closingSpeed + 2 * relAccel * dEff;
      if (mDisc >= 0) {
        const sq = Math.sqrt(mDisc);
        const t1 = (-closingSpeed + sq) / relAccel;
        const t2 = (-closingSpeed - sq) / relAccel;
        const cand = [t1, t2].filter((t) => t >= 0);
        mttc = cand.length ? Math.min(...cand) : Infinity;
      }
    }
  }

  // Proportion of Stopping Distance (PSD) at 3.4 m/s^2 emergency braking
  const stopDist = (Math.max(closingSpeed, 0) ** 2) / (2.0 * 3.4);
  const psd = closingSpeed > 0.5
    ? Math.min(99.0, Math.max(0.0, Math.max(dist - radius, 0.1) / Math.max(stopDist, 0.2)))
    : 99.0;

  // Hypothetical equal-mass Delta-V (km/h)
  const relV = Math.hypot(dvx, dvy);
  const deltaVKmh = +(relV * 0.5 * 3.6).toFixed(1);

  const compTtc = Math.max(0, Math.min(1, (5.0 - Math.min(ttcCapped, 5.0)) / 4.5));
  const compClosing = Math.max(0, Math.min(1, closingSpeed / 10.0));
  const compDist = Math.max(0, Math.min(1, (20.0 - Math.min(dist, 20.0)) / 20.0));
  const compBraking = Math.max(0, Math.min(1, decel / 6.0));
  const compLateral = Math.max(0, Math.min(1, lateralClosing / 2.0));

  const scalePass = !isFinite(ttc2d) && missDistance > 3.5 ? 0.2 : 1.0;
  const rawScore = 100 * (
    compTtc * RULE_WEIGHTS.ttc +
    compClosing * scalePass * RULE_WEIGHTS.closing +
    compDist * scalePass * RULE_WEIGHTS.distance +
    compBraking * RULE_WEIGHTS.braking +
    compLateral * RULE_WEIGHTS.lateral
  );

  let riskScore = rawScore;
  if (inZone && riskScore > 10) riskScore = Math.min(100, riskScore * 1.12 + 3);
  if (density === "high" && riskScore > 10) riskScore = Math.min(100, riskScore * 1.08 + 2);
  riskScore = Math.round(Math.max(0, Math.min(100, riskScore)));

  let level = "safe";
  if (riskScore >= 60) level = "high";
  else if (riskScore >= 30) level = "medium";
  else if (riskScore >= 10) level = "low";

  let conflictType = "Safe / Free flow";
  if (riskScore >= 10) {
    if (angleDeg >= 135) conflictType = "Head-on";
    else if (angleDeg < 45 && Math.abs(dy) > 1.2 && lateralClosing > 0.25) conflictType = "Unsafe lane merge";
    else if (angleDeg >= 45) conflictType = "Crossing / Intersection";
    else conflictType = "Rear-end";
  }

  const factors = {
    "Short Time-to-Collision (TTC)": +(compTtc * RULE_WEIGHTS.ttc * 100).toFixed(1),
    "High Closing Velocity": +(compClosing * scalePass * RULE_WEIGHTS.closing * 100).toFixed(1),
    "Insufficient Gap": +(compDist * scalePass * RULE_WEIGHTS.distance * 100).toFixed(1),
    "Hard Braking": +(compBraking * RULE_WEIGHTS.braking * 100).toFixed(1),
    "Lateral Cut-in Motion": +(compLateral * RULE_WEIGHTS.lateral * 100).toFixed(1),
  };

  return {
    dist, dx, dy, vx2, vy2, s1, s2, v1, v2,
    closingSpeed: +(closingSpeed * 3.6).toFixed(1),
    closingSpeedMs: +closingSpeed.toFixed(1),
    ttc: isFinite(ttc) ? +ttc.toFixed(2) : null,
    ttc2d: isFinite(ttc2d) ? +ttc2d.toFixed(2) : null,
    ttcObb: isFinite(ttcObb) ? +ttcObb.toFixed(2) : null,
    mttc: isFinite(mttc) && mttc < 10.0 ? +mttc.toFixed(2) : null,
    psd: psd < 90.0 ? +psd.toFixed(2) : null,
    deltaVKmh,
    missDistance: +missDistance.toFixed(2),
    drac: +drac.toFixed(2),
    riskScore,
    rawModelScore: riskScore,
    kinematicOverride: false,
    level,
    conflictType,
    factors,
    modelSource: "client_pending",
  };
}

export function renderPlayground(root) {
  const PRESETS = [
    { label: "Impending Rear-End", params: { dist: 7, v1: 75, v2: 25, angleDeg: 0, decel: 5.5, inZone: false, density: "med" } },
    { label: "Junction T-Bone", params: { dist: 12, v1: 50, v2: 45, angleDeg: 90, decel: 1.0, inZone: true, density: "med" } },
    { label: "Highway Cut-In Merge", params: { dist: 8, v1: 90, v2: 50, angleDeg: 25, decel: 2.5, inZone: false, density: "high" } },
    { label: "Safe 2-Second Buffer", params: { dist: 35, v1: 50, v2: 50, angleDeg: 0, decel: 0.0, inZone: false, density: "low" } },
  ];

  let currentParams = { ...PRESETS[0].params };

  root.innerHTML = `
    ${pageHead("Model Sandbox", "Interactive kinematic simulator wired live to the calibrated Gradient Boosting scorer & TreeSHAP engine.")}

    <div class="preset-strip" id="preset-row" role="group" aria-label="Scenario presets">
      ${PRESETS.map((p, idx) => `
        <button type="button" class="btn ${idx === 0 ? "btn-primary" : "btn-secondary"} btn-sm preset-btn" data-idx="${idx}">
          ${p.label}
        </button>
      `).join("")}
    </div>

    <div class="grid c2" style="align-items:start">
      <section class="panel pad-lg">
        ${sectionHead("Kinematic Controls", "Modify speeds, approach geometry, braking & roadway context")}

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
              <label for="ctrl-v1">Vehicle #1 Speed (Ego)</label>
              <span class="slider-val" id="val-v1">${currentParams.v1} km/h</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-v1" min="0" max="120" step="5" value="${currentParams.v1}">
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label for="ctrl-v2">Vehicle #2 Speed (Target)</label>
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
              <label for="ctrl-decel">Emergency Braking</label>
              <span class="slider-val" id="val-decel">${currentParams.decel} m/s²</span>
            </div>
            <input type="range" class="studio-range" id="ctrl-decel" min="0" max="8" step="0.5" value="${currentParams.decel}">
          </div>

          <div style="padding-top:12px;border-top:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
            <label style="display:inline-flex;align-items:center;gap:8px;font-size:13px;font-weight:500;cursor:pointer;color:var(--ink-2)">
              <input type="checkbox" id="ctrl-zone" ${currentParams.inZone ? "checked" : ""}>
              Inside Junction Zone
            </label>

            <div style="display:flex;align-items:center;gap:8px">
              <span style="font-size:12px;color:var(--muted)">Density:</span>
              <div class="seg" id="ctrl-density-seg">
                <button type="button" data-d="low" class="${currentParams.density === "low" ? "on" : ""}">Low</button>
                <button type="button" data-d="med" class="${currentParams.density === "med" ? "on" : ""}">Med</button>
                <button type="button" data-d="high" class="${currentParams.density === "high" ? "on" : ""}">High</button>
              </div>
            </div>
          </div>
        </div>
      </section>

      <div style="display:flex;flex-direction:column;gap:16px">
        <div id="verdict-card" class="panel pad-lg"></div>

        <div class="panel pad-lg">
          ${sectionHead("2D Kinematic Approach Vector", "Vehicle orientation footprints, velocity rays & collision halo")}
          <div style="background:#FAF6F1;border:1px solid var(--border);border-radius:14px;padding:10px;display:flex;justify-content:center">
            <canvas id="arena-canvas" width="460" height="210" style="width:100%;height:auto;display:block"></canvas>
          </div>
        </div>

        <div class="panel pad-lg">
          ${sectionHead("TreeSHAP Attribution", "Feature-by-feature push on predicted conflict probability")}
          <div id="factor-chart" class="chart" style="height:200px"></div>
        </div>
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
    // windshield highlight
    ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
    ctx.fillRect(3, -5, 6, 10);
    ctx.restore();

    ctx.fillStyle = "#1A1816";
    ctx.font = "600 11px 'Montserrat', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, cx, placeBelow ? cy + 24 : cy - 15);
    ctx.textAlign = "left";
  }

  function drawArena(res) {
    if (!arenaCanvas) return;
    const ctx = arenaCanvas.getContext("2d");
    const W = arenaCanvas.width, H = arenaCanvas.height;
    ctx.clearRect(0, 0, W, H);

    // Subtle telemetry grid
    ctx.strokeStyle = "rgba(124, 113, 103, 0.14)";
    ctx.lineWidth = 1;
    for (let x = 40; x < W; x += 40) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 35; y < H; y += 35) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    // Center road guideline
    ctx.strokeStyle = "rgba(124, 113, 103, 0.35)";
    ctx.setLineDash([6, 8]);
    ctx.beginPath(); ctx.moveTo(20, H / 2); ctx.lineTo(W - 20, H / 2); ctx.stroke();
    ctx.setLineDash([]);

    const centerX = W / 2, centerY = H / 2;
    const pxPerM = Math.min(5.6, 145.0 / Math.max(res.dist || 10, 6));
    const dx = res.dx ?? res.dist;
    const dy = res.dy ?? 0;

    const x1 = Math.max(48, Math.min(W - 48, centerX - 0.5 * dx * pxPerM));
    const y1 = Math.max(34, Math.min(H - 34, centerY + 0.5 * dy * pxPerM));
    const x2 = Math.max(48, Math.min(W - 48, centerX + 0.5 * dx * pxPerM));
    const y2 = Math.max(34, Math.min(H - 34, centerY - 0.5 * dy * pxPerM));

    const clampVec = (vx, vy) => {
      const m = Math.hypot(vx, vy);
      if (m < 0.1) return [0, 0];
      const L = Math.min(m * 1.9, 54);
      return [L * vx / m, L * vy / m];
    };

    // Connecting distance line
    ctx.strokeStyle = "rgba(124, 113, 103, 0.45)";
    ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.setLineDash([]);

    if (res.level === "high" || res.level === "medium") {
      ctx.strokeStyle = res.level === "high" ? "rgba(200, 40, 45, 0.65)" : "rgba(194, 107, 0, 0.55)";
      ctx.fillStyle = res.level === "high" ? "rgba(200, 40, 45, 0.10)" : "rgba(194, 107, 0, 0.10)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, 26, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Velocity rays (stagger #2 label below when close to #1 so labels never collide)
    const closePair = Math.hypot(x2 - x1, y2 - y1) < 95;
    const [ax1, ay1] = clampVec(res.s1, 0);
    ctx.strokeStyle = C.accent; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 + ax1, y1 - ay1); ctx.stroke();
    drawCarFootprint(ctx, x1, y1, 0, C.accent, "#1 Ego", false);

    const v2Color = res.level === "high" ? C.high : res.level === "medium" ? C.medium : C.good;
    const h2 = (Math.abs(res.vx2 ?? 0) + Math.abs(res.vy2 ?? 0)) > 0.1
      ? Math.atan2(res.vy2 ?? 0, res.vx2 ?? 1)
      : (currentParams.angleDeg * Math.PI) / 180.0;
    const [ax2, ay2] = clampVec(res.vx2 ?? 0, res.vy2 ?? 0);
    ctx.strokeStyle = v2Color; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 + ax2, y2 - ay2); ctx.stroke();
    drawCarFootprint(ctx, x2, y2, h2, v2Color, "#2 Target", closePair);

    // High-contrast HUD gap pill
    const hudTxt = `GAP ${res.dist} m | CLOSING ${res.closingSpeed} km/h`;
    ctx.font = "600 11px 'Montserrat', sans-serif";
    const hudW = ctx.measureText(hudTxt).width + 18;
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath(); ctx.roundRect(10, 8, hudW, 24, 12); ctx.fill();
    ctx.strokeStyle = "#D9CABC"; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = "#1A1816";
    ctx.fillText(hudTxt, 19, 24);
  }

  let reqSeq = 0;
  let debounceTimer = null;

  function renderTelemetry(res, baseGeom) {
    const g = baseGeom || res;
    const lvlStr = String(res.level || "safe").toLowerCase();
    const levelPill = pill(lvlStr, `${lvlStr.toUpperCase()} RISK`);
    const ttcDisplay = res.ttc != null ? `${res.ttc} s` : "None";
    const ttcObbVal = res.ttcObb ?? res.ttc_obb ?? g.ttcObb;
    const ttcObbDisplay = ttcObbVal != null ? `${ttcObbVal} s` : "None";
    const mttcVal = res.mttc ?? g.mttc;
    const mttcDisplay = mttcVal != null ? `${mttcVal} s` : "None";
    const psdVal = res.psd ?? g.psd;
    const psdDisplay = psdVal != null && Number(psdVal) < 90 ? `${psdVal}` : "Safe (>10)";
    const deltaVVal = res.deltaV ?? res.deltaVKmh ?? res.delta_v_kmh ?? g.deltaVKmh;
    const deltaVDisplay = deltaVVal != null ? `${deltaVVal} km/h` : "—";
    const dracVal = res.drac ?? g.drac ?? 0;

    const isMl = res.modelSource === "ml_gbm";
    const isOffline = res.modelSource === "offline_fallback";
    const isServerRule = res.modelSource === "rule_fallback";
    const sourceLabel = isMl
      ? "Live ML — GBM + TreeSHAP"
      : isServerRule
        ? "Server Kinematic Rule Scorer"
        : isOffline
          ? "Approximate Local Preview — Server Offline"
          : "Evaluating Live ML...";
    const sourceColor = isMl ? "var(--accent-text)" : isOffline ? "var(--medium-ink)" : "var(--muted)";
    const riskColor = lvlStr === "high" ? "var(--high)" : lvlStr === "medium" ? "var(--medium)" : "var(--good)";

    const overrideActive = Boolean(res.kinematicOverride ?? res.kinematic_override);
    const rawModelScore = res.rawModelScore ?? res.raw_model_score;
    const overrideBadge = overrideActive
      ? `<div style="margin-top:10px;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          ${pill("medium", "Physical Override Applied")}
          <span class="num" style="font-size:12px;color:var(--ink-2)">
            ${rawModelScore != null ? `Raw model ${esc(rawModelScore)}% -> Adjusted ${esc(res.riskScore)}%` : `Adjusted to ${esc(res.riskScore)}% by kinematic safety gate`}
          </span>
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
        ${levelPill}
      </div>
      ${overrideBadge}

      <div class="telemetry-grid">
        <div class="tcard">
          <div class="tcard-lbl">Risk Score</div>
          <div class="tcard-val" style="color:${riskColor}">${esc(res.riskScore)}%</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">TTC (2D)</div>
          <div class="tcard-val">${esc(ttcDisplay)}</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">TTC (OBB)</div>
          <div class="tcard-val">${esc(ttcObbDisplay)}</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">MTTC</div>
          <div class="tcard-val">${esc(mttcDisplay)}</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">Miss Dist</div>
          <div class="tcard-val">${esc(res.missDistance ?? g.missDistance)} m</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">DRAC</div>
          <div class="tcard-val" style="color:${Number(dracVal) >= 3.35 ? "var(--high)" : "var(--ink)"}">${esc(dracVal)} m/s²</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">PSD Ratio</div>
          <div class="tcard-val" style="color:${psdVal != null && Number(psdVal) < 1.0 ? "var(--high)" : "var(--ink)"}">${esc(psdDisplay)}</div>
        </div>
        <div class="tcard">
          <div class="tcard-lbl">Impact &Delta;V</div>
          <div class="tcard-val">${esc(deltaVDisplay)}</div>
        </div>
      </div>

      <div class="meter" style="height:8px">
        <span class="track" style="height:8px">
          <span class="fill ${lvlStr}" style="width:${Math.max(0, Math.min(100, Number(res.riskScore) || 0))}%"></span>
        </span>
      </div>
    `;

    drawArena({ ...g, level: lvlStr });

    const entries = Object.entries(res.factors || {}).sort((a, b) => Math.abs(a[1]) - Math.abs(b[1])).slice(-6);
    const factorKeys = entries.map((e) => e[0]);
    const factorVals = entries.map((e) => e[1]);
    const unitSuffix = isMl ? "" : "%";

    render(factorChartEl, {
      grid: { left: 16, right: 56, top: 6, bottom: 2, containLabel: true },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1,
        textStyle: { color: "#1A1816", fontSize: 12.5, fontFamily: chartFont },
      },
      xAxis: { type: "value", show: false },
      yAxis: {
        type: "category", data: factorKeys,
        axisLine: { show: false }, axisTick: { show: false },
        axisLabel: { color: C.ink2, fontSize: 12, fontFamily: chartFont, padding: [0, 4, 0, 6] },
      },
      series: [{
        type: "bar",
        data: factorVals.map((v) => ({
          value: v,
          itemStyle: { color: v >= 0 ? C.accent : C.good, borderRadius: v >= 0 ? [0, 5, 5, 0] : [5, 0, 0, 5] },
        })),
        barMaxWidth: 16,
        label: {
          show: true, position: "right", distance: 8, color: C.ink, fontSize: 11.5, fontWeight: 600, fontFamily: chartFont,
          formatter: (p) => `${p.value >= 0 ? "+" : ""}${p.value}${unitSuffix}`,
        },
      }],
    }, 200);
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

    valDist.textContent = `${currentParams.dist} m`;
    valV1.textContent = `${currentParams.v1} km/h`;
    valV2.textContent = `${currentParams.v2} km/h`;
    valAngle.textContent = `${currentParams.angleDeg}°`;
    valDecel.textContent = `${currentParams.decel} m/s²`;

    const fallbackRes = calculatePhysics(currentParams);
    renderTelemetry(fallbackRes, fallbackRes);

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
        if (seq === reqSeq && mlRes && mlRes.riskScore != null) {
          renderTelemetry(mlRes, fallbackRes);
        }
      } catch {
        if (seq === reqSeq) {
          renderTelemetry({ ...fallbackRes, modelSource: "offline_fallback" }, fallbackRes);
        }
      }
    }, 55);
  }

  [ctrlDist, ctrlV1, ctrlV2, ctrlAngle, ctrlDecel, ctrlZone].forEach((el) => el.addEventListener("input", update));
  densitySeg.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-d]");
    if (!b) return;
    currentParams.density = b.dataset.d;
    densitySeg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    update();
  });

  root.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll(".preset-btn").forEach((b) => {
        b.className = "btn btn-secondary btn-sm preset-btn";
      });
      btn.className = "btn btn-primary btn-sm preset-btn";
      const p = PRESETS[+btn.dataset.idx].params;
      ctrlDist.value = p.dist;
      ctrlV1.value = p.v1;
      ctrlV2.value = p.v2;
      ctrlAngle.value = p.angleDeg;
      ctrlDecel.value = p.decel;
      ctrlZone.checked = p.inZone;
      currentParams.density = p.density;
      densitySeg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.d === p.density));
      update();
    });
  });

  update();
}
