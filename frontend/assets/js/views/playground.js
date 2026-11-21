// Interactive Model Sandbox & Live Conflict Playground
import { render, chartColors as C } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, pill, esc } from "./ui.js";

// Mathematical formulations matching src/traffic_conflict/risk/scorer.py & ttc.py
const RULE_WEIGHTS = { ttc: 0.45, closing: 0.20, distance: 0.15, braking: 0.10, lateral: 0.10 };

function calculatePhysics(params) {
  const { dist, v1, v2, angleDeg, decel, inZone, density } = params;

  // Convert speeds from km/h to m/s
  const s1 = v1 / 3.6;
  const s2 = v2 / 3.6;
  const rad = (angleDeg * Math.PI) / 180.0;

  // Velocity components (Vehicle 1 along +X, Vehicle 2 at angle)
  const vx1 = s1, vy1 = 0;
  const vx2 = s2 * Math.cos(rad), vy2 = s2 * Math.sin(rad);

  // Relative velocity
  const dvx = vx2 - vx1;
  const dvy = vy2 - vy1;
  const relSpeed = Math.hypot(dvx, dvy);

  // Closing speed along line of sight
  let closingSpeed = 0;
  if (angleDeg < 45) {
    // Rear-end: closing speed is s1 - s2
    closingSpeed = Math.max(0, s1 - s2);
  } else if (angleDeg > 135) {
    // Head-on: closing speed is s1 + s2
    closingSpeed = s1 + s2;
  } else {
    // Crossing: vector projection
    closingSpeed = Math.max(0, Math.abs(dvx * Math.cos(rad / 2) + dvy * Math.sin(rad / 2)));
  }

  // 2D Time to Collision (TTC) with 2.5m collision circle radius
  let ttc = Infinity;
  if (closingSpeed > 0.1) {
    ttc = dist / closingSpeed;
  }
  const ttcCapped = Math.min(Math.max(ttc, 0), 5.0);

  // Lateral closing
  const lateralClosing = Math.abs(s2 * Math.sin(rad));

  // Compute components scaled 0..1 (from scorer.py)
  const compTtc = Math.max(0, Math.min(1, (5.0 - ttcCapped) / 4.5));
  const compClosing = Math.max(0, Math.min(1, closingSpeed / 10.0));
  const compDist = Math.max(0, Math.min(1, (20.0 - Math.min(dist, 20.0)) / 20.0));
  const compBraking = Math.max(0, Math.min(1, decel / 6.0));
  const compLateral = Math.max(0, Math.min(1, lateralClosing / 2.0));

  // Raw weighted score (0-100)
  const rawScore = 100 * (
    compTtc * RULE_WEIGHTS.ttc +
    compClosing * RULE_WEIGHTS.closing +
    compDist * RULE_WEIGHTS.distance +
    compBraking * RULE_WEIGHTS.braking +
    compLateral * RULE_WEIGHTS.lateral
  );

  // Boost for junction zone & dense traffic (mimicking trained ML trees)
  let riskScore = rawScore;
  if (inZone) riskScore = Math.min(100, riskScore * 1.15 + 4);
  if (density === "high") riskScore = Math.min(100, riskScore * 1.10 + 2);

  riskScore = Math.round(Math.max(0, Math.min(100, riskScore)));

  // Risk Level
  let level = "safe";
  if (riskScore >= 60 || (ttc < 1.5 && closingSpeed > 1.5)) {
    level = "high";
  } else if (riskScore >= 30 || (ttc < 3.0 && closingSpeed > 0.8)) {
    level = "medium";
  } else if (riskScore >= 15) {
    level = "low";
  }

  // Classification Type
  let conflictType = "Safe / Free flow";
  if (riskScore > 15) {
    if (angleDeg <= 25) conflictType = "Rear-end";
    else if (angleDeg <= 60) conflictType = "Unsafe lane merge";
    else if (angleDeg <= 135) conflictType = "Crossing / Intersection";
    else conflictType = "Head-on";
  }

  // Factor contributions (SHAP approximation)
  const factors = {
    "Short time to collision": +(compTtc * RULE_WEIGHTS.ttc * 100).toFixed(1),
    "High closing speed": +(compClosing * RULE_WEIGHTS.closing * 100).toFixed(1),
    "Small gap distance": +(compDist * RULE_WEIGHTS.distance * 100).toFixed(1),
    "Emergency braking": +(compBraking * RULE_WEIGHTS.braking * 100).toFixed(1),
    "Lateral cut-in": +(compLateral * RULE_WEIGHTS.lateral * 100).toFixed(1),
  };
  if (inZone) factors["Inside junction zone"] = +((riskScore - rawScore) * 0.7).toFixed(1);

  return {
    dist,
    s1,
    s2,
    v1,
    v2,
    closingSpeed: +(closingSpeed * 3.6).toFixed(1), // in km/h
    closingSpeedMs: +closingSpeed.toFixed(1),
    ttc: isFinite(ttc) ? +ttc.toFixed(2) : null,
    riskScore,
    level,
    conflictType,
    factors,
  };
}

export function renderPlayground(root) {
  const PRESETS = [
    {
      label: "Impending Rear-End",
      desc: "Fast tailgater with heavy emergency braking",
      params: { dist: 7, v1: 75, v2: 25, angleDeg: 0, decel: 5.5, inZone: false, density: "med" },
    },
    {
      label: "Junction T-Bone Crossing",
      desc: "Perpendicular crossing vehicles arriving simultaneously",
      params: { dist: 12, v1: 50, v2: 45, angleDeg: 90, decel: 1.0, inZone: true, density: "med" },
    },
    {
      label: "Aggressive Lane Merge",
      desc: "Cutting in closely at highway speeds",
      params: { dist: 9, v1: 90, v2: 80, angleDeg: 35, decel: 2.2, inZone: false, density: "high" },
    },
    {
      label: "Safe Following Distance",
      desc: "Calm traffic maintaining safe 2-second buffer",
      params: { dist: 35, v1: 50, v2: 50, angleDeg: 0, decel: 0.0, inZone: false, density: "low" },
    },
  ];

  let currentParams = { ...PRESETS[0].params };

  function buildHtml() {
    return `
      ${pageHead("Model Sandbox", "Live interactive playground — slide parameters to test conflict physics, ML risk scores, and SHAP explanations.")}

      <!-- Preset Scenarios -->
      <div class="panel pad-lg" style="margin-bottom:20px">
        <div class="sec-head">
          <p class="sec-title">Quick presets</p>
          <p class="sec-find">Load pre-configured traffic interaction archetypes</p>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap">
          ${PRESETS.map((p, idx) => `
            <button class="btn ${idx === 0 ? "btn-primary" : "btn-secondary"} preset-btn" data-idx="${idx}" style="cursor:pointer;padding:8px 14px;border-radius:6px;font-size:13px">
              ${p.label}
            </button>
          `).join("")}
        </div>
      </div>

      <!-- Main Layout: Controls Left, Live Telemetry Right -->
      <div class="grid c2" style="align-items:start">
        
        <!-- Controls Panel -->
        <section class="panel pad-lg">
          <div class="sec-head">
            <p class="sec-title">Interaction parameters</p>
            <p class="sec-find">Adjust vehicle kinematics & road environment</p>
          </div>

          <div style="display:flex;flex-direction:column;gap:18px">
            <!-- Distance Slider -->
            <div>
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <label style="font-weight:600;font-size:13.5px;color:var(--ink)">Gap Distance</label>
                <span class="num" id="val-dist" style="font-weight:700;color:var(--line)">${currentParams.dist} m</span>
              </div>
              <input type="range" id="ctrl-dist" min="2" max="50" step="1" value="${currentParams.dist}" style="width:100%;accent-color:var(--line)">
            </div>

            <!-- Vehicle 1 Speed -->
            <div>
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <label style="font-weight:600;font-size:13.5px;color:var(--ink)">Vehicle 1 Speed (Ego)</label>
                <span class="num" id="val-v1" style="font-weight:700;color:var(--ink)">${currentParams.v1} km/h</span>
              </div>
              <input type="range" id="ctrl-v1" min="0" max="120" step="5" value="${currentParams.v1}" style="width:100%;accent-color:var(--line)">
            </div>

            <!-- Vehicle 2 Speed -->
            <div>
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <label style="font-weight:600;font-size:13.5px;color:var(--ink)">Vehicle 2 Speed (Conflicting)</label>
                <span class="num" id="val-v2" style="font-weight:700;color:var(--ink)">${currentParams.v2} km/h</span>
              </div>
              <input type="range" id="ctrl-v2" min="0" max="120" step="5" value="${currentParams.v2}" style="width:100%;accent-color:var(--line)">
            </div>

            <!-- Trajectory Angle -->
            <div>
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <label style="font-weight:600;font-size:13.5px;color:var(--ink)">Approach Angle</label>
                <span class="num" id="val-angle" style="font-weight:700;color:var(--ink)">${currentParams.angleDeg}°</span>
              </div>
              <input type="range" id="ctrl-angle" min="0" max="180" step="5" value="${currentParams.angleDeg}" style="width:100%;accent-color:var(--line)">
              <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:2px">
                <span>0° (Rear-End)</span>
                <span>45° (Merge)</span>
                <span>90° (Crossing)</span>
                <span>180° (Head-on)</span>
              </div>
            </div>

            <!-- Deceleration -->
            <div>
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <label style="font-weight:600;font-size:13.5px;color:var(--ink)">Emergency Braking</label>
                <span class="num" id="val-decel" style="font-weight:700;color:var(--ink)">${currentParams.decel} m/s²</span>
              </div>
              <input type="range" id="ctrl-decel" min="0" max="8" step="0.5" value="${currentParams.decel}" style="width:100%;accent-color:var(--line)">
            </div>

            <!-- Context Toggles -->
            <div style="padding-top:10px;border-top:1px solid var(--border);display:flex;justify-content:space-between;align-items:center">
              <label style="display:flex;align-items:center;gap:8px;font-size:13px;cursor:pointer;color:var(--ink)">
                <input type="checkbox" id="ctrl-zone" ${currentParams.inZone ? "checked" : ""} style="accent-color:var(--line)">
                <span>Inside Junction Zone</span>
              </label>

              <div style="display:flex;align-items:center;gap:6px">
                <span style="font-size:12px;color:var(--muted)">Traffic Density:</span>
                <select id="ctrl-density" style="background:var(--surface-2);color:var(--ink);border:1px solid var(--border);border-radius:4px;padding:3px 8px;font-size:12px">
                  <option value="low" ${currentParams.density === "low" ? "selected" : ""}>Low</option>
                  <option value="med" ${currentParams.density === "med" ? "selected" : ""}>Medium</option>
                  <option value="high" ${currentParams.density === "high" ? "selected" : ""}>High</option>
                </select>
              </div>
            </div>
          </div>
        </section>

        <!-- Live Results & Telemetry -->
        <div style="display:flex;flex-direction:column;gap:18px">
          <!-- Big Risk Verdict Card -->
          <div id="verdict-card" class="panel pad-lg"></div>

          <!-- 2D Kinematic Canvas -->
          <div class="panel pad-lg">
            <div class="sec-head">
              <p class="sec-title">Kinematic trajectory arena</p>
              <p class="sec-find">Dynamic 2D schematic of approach trajectory</p>
            </div>
            <div style="display:flex;justify-content:center;background:#101112;border-radius:8px;padding:12px">
              <canvas id="arena-canvas" width="380" height="200" style="max-width:100%"></canvas>
            </div>
          </div>

          <!-- Factor Breakdown Chart -->
          <div class="panel pad-lg">
            <div class="sec-head">
              <p class="sec-title">Feature attribution (SHAP explanation)</p>
              <p class="sec-find">How each parameter moves the risk score</p>
            </div>
            <div id="factor-chart" style="height:190px"></div>
          </div>
        </div>

      </div>
    `;
  }

  root.innerHTML = buildHtml();

  // References
  const ctrlDist = root.querySelector("#ctrl-dist");
  const ctrlV1 = root.querySelector("#ctrl-v1");
  const ctrlV2 = root.querySelector("#ctrl-v2");
  const ctrlAngle = root.querySelector("#ctrl-angle");
  const ctrlDecel = root.querySelector("#ctrl-decel");
  const ctrlZone = root.querySelector("#ctrl-zone");
  const ctrlDensity = root.querySelector("#ctrl-density");

  const valDist = root.querySelector("#val-dist");
  const valV1 = root.querySelector("#val-v1");
  const valV2 = root.querySelector("#val-v2");
  const valAngle = root.querySelector("#val-angle");
  const valDecel = root.querySelector("#val-decel");

  const verdictCard = root.querySelector("#verdict-card");
  const arenaCanvas = root.querySelector("#arena-canvas");
  const factorChartEl = root.querySelector("#factor-chart");

  // Canvas drawing
  function drawArena(res) {
    if (!arenaCanvas) return;
    const ctx = arenaCanvas.getContext("2d");
    const W = arenaCanvas.width, H = arenaCanvas.height;
    ctx.clearRect(0, 0, W, H);

    // Background road lines
    ctx.strokeStyle = "rgba(241, 238, 227, 0.12)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 6]);
    ctx.beginPath();
    ctx.moveTo(30, H / 2);
    ctx.lineTo(W - 30, H / 2);
    ctx.stroke();
    ctx.setLineDash([]);

    const centerX = W / 2, centerY = H / 2;

    // Vehicle 1 (Cyan/Yellow) moving right
    const x1 = Math.max(50, centerX - res.dist * 3.5);
    const y1 = centerY;

    ctx.fillStyle = C.accentStrong;
    ctx.beginPath();
    ctx.arc(x1, y1, 7, 0, Math.PI * 2);
    ctx.fill();

    // Direction vector 1
    ctx.strokeStyle = C.accentStrong;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 + Math.min(res.s1 * 1.5, 40), y1);
    ctx.stroke();

    ctx.fillStyle = "#fff";
    ctx.font = "11px Overpass, sans-serif";
    ctx.fillText("#1 (Ego)", x1 - 18, y1 - 12);

    // Vehicle 2 (Orange/Red) positioned by angle & dist
    const rad = (currentParams.angleDeg * Math.PI) / 180.0;
    const x2 = centerX + (res.dist * 3.5) * Math.cos(Math.PI - rad);
    const y2 = centerY - (res.dist * 3.5) * Math.sin(Math.PI - rad);

    const v2Color = res.level === "high" ? C.high : res.level === "medium" ? C.medium : C.good;
    ctx.fillStyle = v2Color;
    ctx.beginPath();
    ctx.arc(x2, y2, 7, 0, Math.PI * 2);
    ctx.fill();

    // Direction vector 2
    ctx.strokeStyle = v2Color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - Math.min(res.s2 * 1.5, 40) * Math.cos(rad), y2 + Math.min(res.s2 * 1.5, 40) * Math.sin(rad));
    ctx.stroke();

    ctx.fillStyle = "#fff";
    ctx.fillText("#2 (Target)", x2 - 22, y2 - 12);

    // Conflict proximity circle at collision zone
    if (res.level === "high" || res.level === "medium") {
      ctx.strokeStyle = res.level === "high" ? "rgba(255, 80, 64, 0.45)" : "rgba(255, 155, 47, 0.35)";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(centerX, centerY, 24, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function update() {
    currentParams = {
      dist: +ctrlDist.value,
      v1: +ctrlV1.value,
      v2: +ctrlV2.value,
      angleDeg: +ctrlAngle.value,
      decel: +ctrlDecel.value,
      inZone: ctrlZone.checked,
      density: ctrlDensity.value,
    };

    valDist.textContent = `${currentParams.dist} m`;
    valV1.textContent = `${currentParams.v1} km/h`;
    valV2.textContent = `${currentParams.v2} km/h`;
    valAngle.textContent = `${currentParams.angleDeg}°`;
    valDecel.textContent = `${currentParams.decel} m/s²`;

    const res = calculatePhysics(currentParams);

    // Render Verdict Card
    const levelPill = pill(res.level, `${res.level.toUpperCase()} RISK`);
    const ttcDisplay = res.ttc !== null ? `${res.ttc} s` : "None (Paths Diverge)";
    const alertBorder = res.level === "high" ? "border-color:var(--high);box-shadow:0 0 16px rgba(255,80,64,0.2)" : "";

    verdictCard.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;${alertBorder}">
        <div>
          <span style="font-size:12px;font-weight:700;letter-spacing:1px;color:var(--muted);text-transform:uppercase">Conflict Classification</span>
          <h2 style="margin:2px 0 0;font-size:22px;color:var(--ink)">${esc(res.conflictType)}</h2>
        </div>
        <div>${levelPill}</div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:12px;margin:16px 0">
        <div style="background:var(--surface-2);padding:12px;border-radius:8px">
          <div style="font-size:11.5px;color:var(--muted)">Risk Score</div>
          <div style="font-size:26px;font-weight:800;color:${res.level === "high" ? "var(--high)" : res.level === "medium" ? "var(--medium)" : "var(--good)"}">
            ${res.riskScore}%
          </div>
        </div>
        <div style="background:var(--surface-2);padding:12px;border-radius:8px">
          <div style="font-size:11.5px;color:var(--muted)">Time to Collision (TTC)</div>
          <div style="font-size:22px;font-weight:700;color:var(--ink)">${ttcDisplay}</div>
        </div>
        <div style="background:var(--surface-2);padding:12px;border-radius:8px">
          <div style="font-size:11.5px;color:var(--muted)">Closing Velocity</div>
          <div style="font-size:22px;font-weight:700;color:var(--ink)">${res.closingSpeed} km/h</div>
        </div>
      </div>

      <div class="meter" style="height:10px">
        <span class="track" style="height:10px;border-radius:5px">
          <span class="fill ${res.level}" style="width:${res.riskScore}%"></span>
        </span>
      </div>
    `;

    // Render Canvas
    drawArena(res);

    // Render Factor Chart
    const factorKeys = Object.keys(res.factors).sort((a, b) => res.factors[a] - res.factors[b]);
    const factorVals = factorKeys.map((k) => res.factors[k]);

    render(factorChartEl, {
      grid: { left: 4, right: 40, top: 6, bottom: 2, containLabel: true },
      tooltip: { trigger: "axis" },
      xAxis: { type: "value", show: false },
      yAxis: {
        type: "category",
        data: factorKeys,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: "#f1eee3", fontSize: 12 },
      },
      series: [{
        type: "bar",
        data: factorVals,
        barMaxWidth: 16,
        itemStyle: { color: C.accentStrong, borderRadius: [0, 2, 2, 0] },
        label: { show: true, position: "right", distance: 6, color: "#f1eee3", fontSize: 11, formatter: (p) => `+${p.value}%` },
      }],
    }, 190);
  }

  // Wire input events
  [ctrlDist, ctrlV1, ctrlV2, ctrlAngle, ctrlDecel, ctrlZone, ctrlDensity].forEach((el) => {
    el.addEventListener("input", update);
  });

  // Wire presets
  root.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      root.querySelectorAll(".preset-btn").forEach((b) => {
        b.className = "btn btn-secondary preset-btn";
      });
      btn.className = "btn btn-primary preset-btn";
      const idx = +btn.dataset.idx;
      const p = PRESETS[idx].params;

      ctrlDist.value = p.dist;
      ctrlV1.value = p.v1;
      ctrlV2.value = p.v2;
      ctrlAngle.value = p.angleDeg;
      ctrlDecel.value = p.decel;
      ctrlZone.checked = p.inZone;
      ctrlDensity.value = p.density;

      update();
    });
  });

  update();
}
