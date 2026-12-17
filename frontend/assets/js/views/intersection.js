// Intersection & Signalized Diagnostics Studio — Geometry Editor, Movement Matrix, Queues & Recommendations
import { render, barList, chartColors as C, chartFont } from "../charts.js";
import { dataSource, isRealVideoMode, signalWindows } from "../data.js";
import { pageHead, sectionHead, kpis, callout, pill, esc, cleanDisplayName, upgradeAllControls, apiRequest, setButtonBusy, showToast, askInlineConfirm, keyboardPointer, disclosurePanel } from "./ui.js";

const GEOM_TOOLS = [
  { id: "approach", label: "Approach Poly", kind: "poly", color: "#C26B00" },
  { id: "crosswalk", label: "Crosswalk Poly", kind: "poly", color: "#2563EB" },
  { id: "queue_zone", label: "Queue Zone", kind: "poly", color: "#0D9488" },
  { id: "stop_line", label: "Stop Line (2 pts)", kind: "line", color: "#DC2626" },
];

const MAX_PHASE_S = 3600;

export function renderIntersection(root) {
  let intersections = [];
  let jobs = [];
  let activeTool = "approach";
  let draftPts = [];
  let currentCfg = {
    id: "int_main_corridor",
    name: "Primary Analyzed Corridor / Junction",
    location_desc: "",
    approaches: [],
    crosswalks: [],
    queue_zones: [],
    stop_lines: [],
    conflict_zones: [],
    signal_groups: [],
  };
  let signalTimeline = [];
  let signalRois = [];

  root.innerHTML = `
    ${pageHead(
      "Intersection & Signal Intelligence",
      "Configure intersection geometry visually, classify turning & VRU movements, inspect queues/blockages, and screen signal phase safety."
    )}

    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        "Site Selection & Audit Binding",
        "Bind an analyzed video or saved intersection configuration to run movement conflict matrix, queue, and signal diagnostics."
      )}
      <div class="live-controls">
        <div class="live-field">
          <label for="int-site-select">Saved Intersection</label>
          <div class="select-wrap">
            <select id="int-site-select" aria-label="Saved intersection"></select>
          </div>
        </div>
        <div class="live-field">
          <label for="int-name-input">Site Name</label>
          <input id="int-name-input" class="live-input" type="text" value="${esc(currentCfg.name)}" />
        </div>
        <div class="live-field">
          <label for="int-job-select">Analyzed Footage Job</label>
          <div class="select-wrap">
            <select id="int-job-select" aria-label="Analyzed footage job"></select>
          </div>
        </div>
        <div class="live-field" style="min-width:110px">
          <label for="int-speed-limit">Speed Limit (km/h)</label>
          <input id="int-speed-limit" class="live-input num" type="number" min="15" max="130" value="50" />
        </div>
        <div class="live-actions">
          <span id="int-dirty-badge" class="unsaved-badge" style="display:none">Unsaved Changes</span>
          <button type="button" class="btn btn-ghost btn-sm" id="int-new-btn">+ New Site</button>
          <button type="button" class="btn btn-secondary" id="int-save-btn">Save Site</button>
          <button type="button" class="btn btn-primary" id="int-run-btn">Run Diagnostics</button>
        </div>
      </div>
      <div id="int-status-note" class="live-note" style="display:none" role="status"></div>
    </section>

    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        "Visual World Geometry Editor",
        "Click on the metric world plane (metres around junction center) to draw approach polygons, crosswalks, queue zones, or 2-point stop lines without editing JSON."
      )}
      <div class="preset-strip" id="int-tool-strip" role="group" aria-label="Intersection geometry drawing tools">
        ${GEOM_TOOLS.map((t, i) => `
          <button type="button" class="btn ${i === 0 ? "btn-primary" : "btn-secondary"} btn-sm int-tool-btn" data-tool="${t.id}" aria-pressed="${i === 0 ? "true" : "false"}">
            ${esc(t.label)}
          </button>
        `).join("")}
        <button type="button" class="btn btn-secondary btn-sm" id="int-finish-shape">Close Shape</button>
        <button type="button" class="btn btn-ghost btn-sm" id="int-undo-pt">Undo Point</button>
        <button type="button" class="btn btn-ghost btn-sm" id="int-clear-shapes">Clear Geometry</button>
      </div>
      <div style="background:#FAF6F1;border:1px solid var(--border);border-radius:14px;padding:10px">
        <canvas id="int-geom-canvas" width="520" height="320" role="img" aria-label="Interactive metric world intersection geometry editor canvas (±55 m)" style="width:100%;height:auto;display:block;cursor:crosshair"></canvas>
      </div>
      <div id="int-geom-summary" class="caption" style="margin-top:8px"></div>
    </section>

    ${disclosurePanel({
      id: "int-signal-disclosure",
      title: "Signal Phase & ROI Configuration (Optional)",
      subtitle: "Supply known controller timings or optional signal-head ROI boxes for stop-line screening and intervention checks.",
      badge: "0 windows · 0 ROIs",
      open: false,
      bodyHtml: `
        <div class="live-controls" style="gap:10px;margin-bottom:10px">
          <div class="live-field" style="min-width:110px">
            <label for="sig-group">Signal Group</label>
            <input id="sig-group" class="live-input" type="text" value="SG1" />
          </div>
          <div class="live-field" style="min-width:100px">
            <label for="sig-state">Phase State</label>
            <div class="select-wrap">
              <select id="sig-state">
                <option value="red">Red</option>
                <option value="yellow">Yellow</option>
                <option value="green">Green</option>
              </select>
            </div>
          </div>
          <div class="live-field" style="min-width:90px">
            <label for="sig-t0">Start (s)</label>
            <input id="sig-t0" class="live-input num" type="number" min="0" step="0.5" value="0" />
          </div>
          <div class="live-field" style="min-width:90px">
            <label for="sig-t1">End (s)</label>
            <input id="sig-t1" class="live-input num" type="number" min="0" step="0.5" value="15" />
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="sig-add-btn">Add Phase Window</button>
        </div>
        <div id="sig-timeline-list" class="viol-list" style="max-height:200px;margin-bottom:12px">
          <p class="caption" style="margin:0">No manual signal phase windows configured yet. Run Intersection Diagnostics alone or add phase intervals above.</p>
        </div>
        <hr style="border:0;border-top:1px solid var(--border);margin:12px 0" />
        <div class="live-controls" style="gap:10px;margin-bottom:10px">
          <div class="live-field" style="min-width:95px">
            <label for="sig-roi-group">ROI Group</label>
            <input id="sig-roi-group" class="live-input" type="text" value="SG1" />
          </div>
          <div class="live-field" style="min-width:105px">
            <label for="sig-roi-orient">Orientation</label>
            <div class="select-wrap">
              <select id="sig-roi-orient">
                <option value="vertical">Vertical</option>
                <option value="horizontal">Horizontal</option>
              </select>
            </div>
          </div>
          <div class="live-field" style="min-width:70px">
            <label for="sig-roi-x1">x1 (px)</label>
            <input id="sig-roi-x1" class="live-input num" type="number" min="0" value="40" />
          </div>
          <div class="live-field" style="min-width:70px">
            <label for="sig-roi-y1">y1 (px)</label>
            <input id="sig-roi-y1" class="live-input num" type="number" min="0" value="20" />
          </div>
          <div class="live-field" style="min-width:70px">
            <label for="sig-roi-x2">x2 (px)</label>
            <input id="sig-roi-x2" class="live-input num" type="number" min="1" value="80" />
          </div>
          <div class="live-field" style="min-width:70px">
            <label for="sig-roi-y2">y2 (px)</label>
            <input id="sig-roi-y2" class="live-input num" type="number" min="1" value="120" />
          </div>
          <div class="live-field" style="min-width:95px">
            <label for="sig-delay-input">LPI / All-Red (s)</label>
            <input id="sig-delay-input" class="live-input num" type="number" min="0.5" max="15" step="0.5" value="2.5" />
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="sig-roi-add-btn">Add Signal ROI</button>
          <button type="button" class="btn btn-primary btn-sm" id="sig-roi-analyze-btn">Analyze ROI &amp; Intervention</button>
        </div>
        <div id="sig-roi-list" class="viol-list" style="max-height:160px;margin-bottom:8px">
          <p class="caption" style="margin:0">No signal-head ROIs added. Add pixel coordinates [x1, y1, x2, y2] to extract a visual ROI timeline.</p>
        </div>
        <div id="sig-roi-result"></div>`,
    })}

    <div id="int-results-root">
      <div class="empty">
        <p style="font-weight:600;color:var(--ink)">Select an analyzed footage job above and click <b>Run Diagnostics</b>.</p>
        <p>Evaluates movement classification, conflict matrices, queue/congestion proxies, crosswalk blockage, and evidence-backed recommendations.</p>
      </div>
    </div>
  `;

  const siteSel = root.querySelector("#int-site-select");
  const nameInput = root.querySelector("#int-name-input");
  const jobSel = root.querySelector("#int-job-select");
  const speedInput = root.querySelector("#int-speed-limit");
  const noteEl = root.querySelector("#int-status-note");
  const canvas = root.querySelector("#int-geom-canvas");
  keyboardPointer(canvas);
  const geomSummary = root.querySelector("#int-geom-summary");
  const sigListEl = root.querySelector("#sig-timeline-list");
  const sigRoiListEl = root.querySelector("#sig-roi-list");
  const sigRoiResultEl = root.querySelector("#sig-roi-result");
  const resultsEl = root.querySelector("#int-results-root");

  function showNote(msg, isWarn = false) {
    if (!noteEl) return;
    noteEl.style.display = "block";
    noteEl.textContent = msg;
    noteEl.style.background = isWarn ? "var(--high-soft)" : "var(--medium-soft)";
  }

  function worldToCanvas(wx, wy) {
    const W = canvas.width, H = canvas.height;
    const px = W * 0.5 + (wx / 55.0) * (W * 0.45);
    const py = H * 0.5 - (wy / 45.0) * (H * 0.45);
    return [px, py];
  }

  function canvasToWorld(px, py) {
    const W = canvas.width, H = canvas.height;
    const wx = ((px - W * 0.5) / (W * 0.45)) * 55.0;
    const wy = -((py - H * 0.5) / (H * 0.45)) * 45.0;
    return [Math.round(wx * 10) / 10, Math.round(wy * 10) / 10];
  }

  function drawGeometryCanvas() {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Metric grid (10m spacing)
    ctx.strokeStyle = "rgba(124,113,103,0.16)";
    ctx.lineWidth = 1;
    for (let x = -50; x <= 50; x += 10) {
      const [px] = worldToCanvas(x, 0);
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
    }
    for (let y = -40; y <= 40; y += 10) {
      const [, py] = worldToCanvas(0, y);
      ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(W, py); ctx.stroke();
    }
    ctx.fillStyle = "rgba(124,113,103,0.75)";
    ctx.font = "600 10px 'Montserrat', sans-serif";
    ctx.fillText("World Plane (+X East, +Y North, ±55m)", 10, 16);

    const drawPolyList = (list, color, prefix) => {
      (list || []).forEach((item, idx) => {
        const poly = item.polygon || item;
        if (!Array.isArray(poly) || poly.length < 3) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color + "24";
        ctx.lineWidth = 2;
        ctx.beginPath();
        poly.forEach((pt, k) => {
          const [px, py] = worldToCanvas(pt[0], pt[1]);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        const [lx, ly] = worldToCanvas(poly[0][0], poly[0][1]);
        ctx.fillStyle = color;
        ctx.fillText(item.name || `${prefix} ${idx + 1}`, lx + 4, ly - 4);
        ctx.restore();
      });
    };

    drawPolyList(currentCfg.approaches, "#C26B00", "Approach");
    drawPolyList(currentCfg.crosswalks, "#2563EB", "Crosswalk");
    drawPolyList(currentCfg.queue_zones, "#0D9488", "Queue");

    (currentCfg.stop_lines || []).forEach((sl, idx) => {
      const [x1, y1] = worldToCanvas(sl.p1[0], sl.p1[1]);
      const [x2, y2] = worldToCanvas(sl.p2[0], sl.p2[1]);
      ctx.strokeStyle = "#DC2626";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.fillStyle = "#DC2626";
      ctx.fillText(sl.name || `Stop ${idx + 1}`, x1 + 4, y1 - 4);
    });

    if (draftPts.length) {
      ctx.strokeStyle = "#1A1816";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      draftPts.forEach((pt, k) => {
        const [px, py] = worldToCanvas(pt[0], pt[1]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        ctx.fillStyle = "#1A1816";
        ctx.fillRect(px - 3, py - 3, 6, 6);
      });
      if (hoverWorldPt) {
        const [hx, hy] = worldToCanvas(hoverWorldPt[0], hoverWorldPt[1]);
        ctx.lineTo(hx, hy);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (hoverWorldPt) {
      const [hx, hy] = worldToCanvas(hoverWorldPt[0], hoverWorldPt[1]);
      ctx.save();
      ctx.strokeStyle = "rgba(184, 82, 10, 0.72)";
      ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.arc(hx, hy, 5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#1A1816";
      ctx.font = "600 10px 'Montserrat', sans-serif";
      ctx.fillText(`(${hoverWorldPt[0]}m, ${hoverWorldPt[1]}m)`, Math.min(W - 96, hx + 8), Math.max(16, hy - 8));
      ctx.restore();
    }

    if (geomSummary) {
      geomSummary.textContent = `Configured: ${currentCfg.approaches.length} approaches | ${currentCfg.crosswalks.length} crosswalks | ${currentCfg.queue_zones.length} queue zones | ${currentCfg.stop_lines.length} stop lines`;
    }
  }

  let hoverWorldPt = null;
  if (canvas && !canvas.dataset.hoverBound) {
    canvas.dataset.hoverBound = "1";
    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const py = ((e.clientY - rect.top) / rect.height) * canvas.height;
      hoverWorldPt = canvasToWorld(px, py);
      drawGeometryCanvas();
    });
    canvas.addEventListener("mouseleave", () => {
      hoverWorldPt = null;
      drawGeometryCanvas();
    });
  }

  function _signalSourceLabel(sig) {
    if (!sig) return "Not configured";
    if (sig.measured_from_roi || sig.source_mode === "visual_roi_heuristic") {
      return "Measured from Supplied ROI (Visual Heuristic)";
    }
    if (sig.source_mode === "visual_roi_detector") {
      return "Measured from Visual ROI";
    }
    return String(sig.source_mode || "Manual Phase Config");
  }

  function renderSignalSummaryCard(sig, interv) {
    if (!sig && !interv) return "";
    const srcLabel = _signalSourceLabel(sig || { source_mode: interv?.signal_source });
    const grpRows = Object.entries(sig?.signal_groups || {}).map(([sg, info]) => {
      const dur = info.durations_s || {};
      return `<tr>
        <td class="strong">${esc(sg)}</td>
        <td class="num">${esc(info.observations ?? 0)}</td>
        <td class="num">${esc(dur.red ?? 0)}s / ${esc(dur.yellow ?? 0)}s / ${esc(dur.green ?? 0)}s</td>
        <td class="num">${info.estimated_cycle_s != null ? `${esc(info.estimated_cycle_s)}s` : "—"}</td>
      </tr>`;
    }).join("");
    const intervHtml = interv ? `
      <div class="viol-row" style="margin-top:10px;cursor:default">
        <div class="viol-row-top">
          <span class="strong">Signal Intervention (${esc(interv.intervention || "all_red_or_lpi_delay")})</span>
          ${pill("info", `Source: ${esc(interv.signal_source || "manual_phase_config")}`)}
        </div>
        <div class="viol-row-detail">
          Events tested: <b>${esc(interv.events_tested ?? 0)}</b> · Mean risk cut: <b>${esc(interv.mean_risk_reduction_pts ?? 0)} pts</b>
          · Fidelity: ${esc(interv.simulation_fidelity || "signal_phase_offset_proxy")}<br>
          <span style="color:var(--muted)">${esc(interv.assumptions || "")}</span>
        </div>
      </div>` : "";
    return `
      <div style="margin-top:8px">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
          ${pill(sig?.measured_from_roi || sig?.source_mode === "visual_roi_heuristic" ? "info" : "good", srcLabel)}
          <span class="caption" style="margin:0">${esc(sig?.provenance_note || "")}</span>
        </div>
        ${grpRows ? `<div class="table-wrap"><table class="data" aria-label="Measured signal group summary">
          <thead><tr><th>Group</th><th class="num">Samples</th><th class="num">R / Y / G</th><th class="num">Est. Cycle</th></tr></thead>
          <tbody>${grpRows}</tbody>
        </table></div>` : ""}
        ${intervHtml}
      </div>`;
  }

  function renderSignalList() {
    if (!sigListEl) return;
    const badgeEl = root.querySelector("#int-signal-disclosure .disclosure-badge");
    const windows = signalTimeline.length ? signalWindows(signalTimeline) : [];
    if (badgeEl) {
      badgeEl.textContent = `${windows.length} window${windows.length === 1 ? "" : "s"} · ${signalRois.length} ROI${signalRois.length === 1 ? "" : "s"}`;
    }
    if (!signalTimeline.length) {
      sigListEl.innerHTML = `<p class="caption" style="margin:0">No manual signal phase windows configured yet.</p>`;
    } else {
      sigListEl.innerHTML = windows.map((g, n) => `
        <div class="viol-row" style="cursor:default">
          <div class="viol-row-top">
            <span class="strong">${esc(g.sg)} — ${esc(g.state.toUpperCase())}</span>
            <div style="display:inline-flex;align-items:center;gap:6px">
              ${pill(g.state === "red" ? "high" : g.state === "yellow" ? "medium" : "good", `${g.t0}s – ${g.t1}s`)}
              <button type="button" class="btn btn-ghost btn-sm sig-del-btn" data-window="${n}" aria-label="Remove phase ${esc(g.sg)} ${esc(g.state)}">Remove</button>
            </div>
          </div>
        </div>
      `).join("");
      sigListEl.querySelectorAll(".sig-del-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const gone = new Set(windows[Number(btn.dataset.window)].items);
          signalTimeline = signalTimeline.filter((o) => !gone.has(o));
          renderSignalList();
          showToast("Removed signal phase window.", "info");
        });
      });
    }
    if (sigRoiListEl) {
      if (!signalRois.length) {
        sigRoiListEl.innerHTML = `<p class="caption" style="margin:0">No signal-head ROIs added. Add pixel coordinates [x1, y1, x2, y2] to extract a visual ROI timeline.</p>`;
      } else {
        sigRoiListEl.innerHTML = signalRois.map((roi, idx) => `
          <div class="viol-row" style="cursor:default">
            <div class="viol-row-top">
              <span class="strong">${esc(roi.signal_group)} (${esc(roi.orientation)})</span>
              <div style="display:inline-flex;align-items:center;gap:6px">
                ${pill("info", `[${roi.bbox.map((v) => esc(v)).join(", ")}]`)}
                <button type="button" class="btn btn-ghost btn-sm sig-roi-del-btn" data-roi="${idx}">Remove</button>
              </div>
            </div>
          </div>
        `).join("");
        sigRoiListEl.querySelectorAll(".sig-roi-del-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            signalRois.splice(Number(btn.dataset.roi), 1);
            renderSignalList();
          });
        });
      }
    }
  }

  function renderDiagnostics(diag) {
    if (!diag) return;
    const ind = diag.indicators || {};
    const saf = ind.safety_health_index || {};
    const opsI = ind.operations_flow_index || {};
    const vol = diag.volume_and_mix || {};
    const q = diag.queues_and_congestion || {};
    const exp = diag.exposure_rates || {};
    const matrix = diag.conflict_matrix || {};

    const unassessed = (diag.volume_and_mix?.total_road_users ?? diag.volume_and_mix?.total_users) === 0;
    const kpiData = [
      { label: "Safety Index (Non-Official)", value: `${unassessed ? "—" : saf.score ?? "—"}`, note: unassessed ? "not evaluated: no road users detected" : `${exp.high_risk_conflicts ?? 0} high-risk / ${exp.total_conflicts ?? 0} total conflicts` },
      { label: "Operations Flow Index", value: `${unassessed ? "—" : opsI.score ?? "—"}`, note: `Congestion ${(q.congestion_index ?? 0).toFixed(2)} | Max queue ${q.max_queue_vehicles ?? 0}` },
      { label: "Observed Road Users", value: `${vol.total_road_users ?? vol.total_users ?? 0}`, note: `VRUs: ${vol.vru_count ?? 0} | Duration ${diag.duration_s ?? 0}s` },
      { label: "Conflict Exposure Rate", value: `${unassessed ? "—" : exp.conflicts_per_1k_vehicles ?? 0}`, note: "per 1,000 road users" },
    ];

    const mvRows = (diag.movements || []).map((m) => `
      <tr>
        <td class="strong">${esc(m.origin)} &rarr; ${esc(m.destination)}</td>
        <td>${esc(m.movement)}</td>
        <td class="num">${m.count}</td>
        <td class="num">${m.mean_speed_kmh} km/h</td>
        <td>${pill(m.provenance === "geometry_matched" ? "good" : "info", m.provenance === "geometry_matched" ? "Geometry" : "Auto-Inferred")}</td>
      </tr>
    `).join("");

    const matRows = (matrix.pairs || []).map((p) => `
      <tr>
        <td>${esc(p.movement_a)}</td>
        <td>${esc(p.movement_b)}</td>
        <td class="num">${p.conflicts}</td>
        <td class="num">${p.vru_conflicts}</td>
        <td class="num">${p.min_ttc_s != null ? `${p.min_ttc_s} s` : "—"}</td>
        <td>${pill(p.peak_risk >= 60 ? "high" : "medium", `${p.peak_risk}%`)}</td>
      </tr>
    `).join("");

    const issueHtml = (diag.issues || []).length
      ? diag.issues.map((is) => `
          <div class="viol-row">
            <div class="viol-row-top">
              <span class="strong">${esc(is.title)}</span>
              <span>${pill(is.severity === "high" ? "high" : "medium", is.severity.toUpperCase())} ${pill("info", is.evidence_tier)}</span>
            </div>
            <div class="viol-row-detail">${esc(is.detail)}</div>
          </div>
        `).join("")
      : `<p class="caption">No elevated intersection issues detected for this threshold and observation sample.</p>`;

    const recHtml = (diag.recommendations || []).length
      ? diag.recommendations.map((r) => `
          <div class="viol-row">
            <div class="viol-row-top">
              <span class="strong">${esc(r.target)}</span>
              ${pill("info", "Engineering Review Suggestion")}
            </div>
            <div class="viol-row-detail">${esc(r.recommendation)}<br><span style="color:var(--muted)">Basis: ${esc(r.basis)}</span></div>
          </div>
        `).join("")
      : `<p class="caption">No specific infrastructure or timing review triggered by this footage.</p>`;

    const sig = diag.signal_analysis;
    const sigInterv = diag.signal_intervention;
    const sigHtml = (sig || sigInterv) ? disclosurePanel({
      id: "int-signal-summary-disclosure",
      title: "Signal Intelligence & Intervention Summary",
      subtitle: sig?.provenance_note || "Signal evaluation",
      badge: esc(_signalSourceLabel(sig || { source_mode: sigInterv?.signal_source })),
      open: false,
      bodyHtml: `
        <div class="ssm-grid ssm-grid-3" style="margin-bottom:8px">
          <div class="ssm-card"><div class="ssm-lbl">Potential Red Crossings</div><div class="ssm-val">${esc(sig?.potential_red_light_entries ?? "not judged")}</div><div class="ssm-sub">Verify manually — non-enforcement</div></div>
          <div class="ssm-card"><div class="ssm-lbl">Yellow Phase Entries</div><div class="ssm-val">${esc(sig?.yellow_phase_entries ?? "not judged")}</div><div class="ssm-sub">Dilemma-zone indicator</div></div>
          <div class="ssm-card"><div class="ssm-lbl">Anomalies</div><div class="ssm-val">${esc((sig?.anomalies || []).length)}</div><div class="ssm-sub">Sequence transitions</div></div>
        </div>
        ${renderSignalSummaryCard(sig, sigInterv)}`,
    }) : "";

    const secondaryDiagDisclosure = disclosurePanel({
      id: "int-secondary-diag-disclosure",
      title: "Movement Volumes, Conflict Matrix & Queue Proxies",
      subtitle: "Turning movement classification, cross-movement hazard density & analytical queue/blockage estimates.",
      badge: `${(diag.movements || []).length} movements · Max queue ${q.max_queue_vehicles ?? 0}`,
      open: false,
      bodyHtml: `
        <div class="grid c2" style="margin-bottom:20px">
          <section class="panel pad-lg">
            ${sectionHead("Movement Classification & Volumes", "Separated turning/VRU movements with geometric vs auto-inferred provenance")}
            <div class="table-wrap"><table class="data" aria-label="Movement classification and traffic volumes">
              <thead><tr><th>Corridor</th><th>Movement</th><th class="num">Count</th><th class="num">Speed</th><th>Source</th></tr></thead>
              <tbody>${mvRows || `<tr><td colspan="5">No multi-frame moving tracks classified.</td></tr>`}</tbody>
            </table></div>
          </section>

          <section class="panel pad-lg">
            ${sectionHead("Movement Conflict Matrix", "Cross-movement hazard density & VRU involvement (Peak Surrogate Conflict Score)")}
            <div class="table-wrap"><table class="data" aria-label="Cross-movement conflict matrix">
              <thead><tr><th>Movement A</th><th>Movement B</th><th class="num">Conflicts</th><th class="num">VRU</th><th class="num">Min TTC</th><th title="Surrogate conflict score; not a crash probability">Peak Conflict Risk</th></tr></thead>
              <tbody>${matRows || `<tr><td colspan="6">Zero cross-movement conflicts recorded.</td></tr>`}</tbody>
            </table></div>
          </section>
        </div>

        <section class="panel pad-lg" style="margin-bottom:0">
          ${sectionHead("Queues, Delay Proxies & Blockage", q.measurement_note || "Analytical queue estimates")}
          <div class="ssm-grid" style="margin-bottom:0">
            <div class="ssm-card"><div class="ssm-lbl">Max Queue</div><div class="ssm-val">${q.max_queue_vehicles ?? 0} veh</div><div class="ssm-sub">Span ${q.max_queue_length_m ?? 0} m</div></div>
            <div class="ssm-card"><div class="ssm-lbl">Mean Queue</div><div class="ssm-val">${q.mean_queue_vehicles ?? 0} veh</div><div class="ssm-sub">Stop/Go ${(q.stop_and_go_share ?? 0).toFixed(2)}</div></div>
            <div class="ssm-card"><div class="ssm-lbl">Delay Proxy</div><div class="ssm-val">${q.mean_delay_proxy_s ?? 0} s</div><div class="ssm-sub">Queued dwell avg</div></div>
            <div class="ssm-card"><div class="ssm-lbl">Congestion Idx</div><div class="ssm-val">${(q.congestion_index ?? 0).toFixed(2)}</div><div class="ssm-sub">0.00 free – 1.00 jammed</div></div>
            <div class="ssm-card"><div class="ssm-lbl">Crosswalk Block</div><div class="ssm-val">${q.crosswalk_blockage_events ?? "not set up"}</div><div class="ssm-sub">Dwell >= 1.5s</div></div>
            <div class="ssm-card"><div class="ssm-lbl">Spillback Events</div><div class="ssm-val">${q.queue_spillback_events ?? "not set up"}</div><div class="ssm-sub">Inside conflict box</div></div>
          </div>
        </section>`,
    });

    resultsEl.innerHTML = `
      ${diag.exposure_caution ? callout(`<b>Sample & Exposure Caution:</b> ${esc(diag.exposure_caution)}`) : ""}
      ${kpis(kpiData, 0)}

      <div class="grid c2" style="margin-top:16px">
        <section class="panel pad-lg">
          ${sectionHead("Identified Site Issues", "Distinguishes observed metrics from heuristic inferences")}
          <div class="viol-list">${issueHtml}</div>
        </section>
        <section class="panel pad-lg">
          ${sectionHead("Engineering Review Suggestions", "Framed for traffic engineering verification — not automatic prescriptions")}
          <div class="viol-list">${recHtml}</div>
        </section>
      </div>

      ${secondaryDiagDisclosure}
      ${sigHtml}
    `;
  }

  const dirtyBadge = root.querySelector("#int-dirty-badge");
  const setDirty = (dirty) => {
    if (dirtyBadge) dirtyBadge.style.display = dirty ? "inline-flex" : "none";
  };

  nameInput?.addEventListener("input", () => setDirty(true));

  canvas?.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const pt = canvasToWorld(px, py);
    draftPts.push(pt);
    setDirty(true);
    if (activeTool === "stop_line" && draftPts.length === 2) {
      currentCfg.stop_lines.push({ name: `Stop ${currentCfg.stop_lines.length + 1}`, signal_group: "SG1", p1: draftPts[0], p2: draftPts[1] });
      draftPts = [];
    }
    drawGeometryCanvas();
  });

  root.querySelectorAll(".int-tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTool = btn.dataset.tool;
      draftPts = [];
      root.querySelectorAll(".int-tool-btn").forEach((b) => {
        const on = b === btn;
        b.className = on ? "btn btn-primary btn-sm int-tool-btn" : "btn btn-secondary btn-sm int-tool-btn";
        b.setAttribute("aria-pressed", String(on));
      });
      drawGeometryCanvas();
    });
  });

  root.querySelector("#int-finish-shape")?.addEventListener("click", () => {
    if (draftPts.length < 3) {
      showNote("Click at least 3 vertices on the grid before closing a polygon.", true);
      return;
    }
    if (activeTool === "approach") {
      currentCfg.approaches.push({ name: `Approach ${currentCfg.approaches.length + 1}`, polygon: draftPts });
    } else if (activeTool === "crosswalk") {
      currentCfg.crosswalks.push({ name: `Crosswalk ${currentCfg.crosswalks.length + 1}`, polygon: draftPts });
    } else if (activeTool === "queue_zone") {
      currentCfg.queue_zones.push({ name: `Queue ${currentCfg.queue_zones.length + 1}`, polygon: draftPts });
    }
    draftPts = [];
    setDirty(true);
    drawGeometryCanvas();
  });

  root.querySelector("#int-undo-pt")?.addEventListener("click", () => {
    if (draftPts.length) {
      draftPts.pop();
      drawGeometryCanvas();
    } else {
      showToast("No in-progress draft vertex to undo.", "info");
    }
  });

  root.querySelector("#int-new-btn")?.addEventListener("click", () => {
    const suffix = Date.now().toString(36);
    currentCfg = {
      id: `int_${suffix}`,
      name: `New Intersection (${suffix})`,
      location_desc: "",
      approaches: [],
      crosswalks: [],
      queue_zones: [],
      stop_lines: [],
      conflict_zones: [],
      signal_groups: [],
    };
    draftPts = [];
    if (nameInput) nameInput.value = currentCfg.name;
    setDirty(true);
    drawGeometryCanvas();
    nameInput?.focus();
    nameInput?.select();
    showToast("Started a new unsaved site draft.", "info");
  });

  const clearShapesBtn = root.querySelector("#int-clear-shapes");
  clearShapesBtn?.addEventListener("click", () => {
    askInlineConfirm(clearShapesBtn, {
      confirmLabel: "Confirm Clear",
      onConfirm: () => {
        draftPts = [];
        currentCfg.approaches = [];
        currentCfg.crosswalks = [];
        currentCfg.queue_zones = [];
        currentCfg.stop_lines = [];
        setDirty(true);
        drawGeometryCanvas();
        showToast("Cleared intersection geometry polygons.", "info");
      },
    });
  });

  root.querySelector("#sig-add-btn")?.addEventListener("click", () => {
    const sg = root.querySelector("#sig-group")?.value.trim() || "SG1";
    const st = root.querySelector("#sig-state")?.value || "red";
    const t0 = Number(root.querySelector("#sig-t0")?.value || 0);
    const t1 = Number(root.querySelector("#sig-t1")?.value || 10);
    if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 <= t0) {
      showNote("Signal window End (s) must be greater than Start (s).", true);
      showToast("Signal End (s) must be greater than Start (s).", "warn");
      return;
    }
    if (t1 - t0 > MAX_PHASE_S) {
      showNote(`A signal window can be at most ${MAX_PHASE_S} s long.`, true);
      return;
    }
    const times = [];
    for (let t = t0; t < t1; t += 1.0) times.push(t);
    times.push(t1);                       // keeps a fractional end
    for (const t of times) {
      signalTimeline.push({ signal_group: sg, state: st, timestamp_s: t, confidence: 1.0, source_mode: "manual_phase_config" });
    }
    setDirty(true);
    renderSignalList();
  });

  root.querySelector("#sig-roi-add-btn")?.addEventListener("click", () => {
    const sg = root.querySelector("#sig-roi-group")?.value.trim() || "SG1";
    const orientation = root.querySelector("#sig-roi-orient")?.value || "vertical";
    const x1 = Number(root.querySelector("#sig-roi-x1")?.value ?? 0);
    const y1 = Number(root.querySelector("#sig-roi-y1")?.value ?? 0);
    const x2 = Number(root.querySelector("#sig-roi-x2")?.value ?? 0);
    const y2 = Number(root.querySelector("#sig-roi-y2")?.value ?? 0);
    if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 + 8 || y2 <= y1 + 8) {
      showNote("Signal ROI requires valid pixel bounds with x2 > x1 + 8 and y2 > y1 + 8.", true);
      return;
    }
    signalRois.push({ signal_group: sg, orientation, bbox: [x1, y1, x2, y2] });
    setDirty(true);
    renderSignalList();
  });

  root.querySelector("#sig-roi-analyze-btn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const jid = jobSel?.value;
    if (!jid) {
      showNote("Select a completed video job first.", true);
      return;
    }
    if (!signalRois.length && !signalTimeline.length) {
      showNote("Add at least one signal-head ROI or manual phase window first.", true);
      return;
    }
    const delayS = Number(root.querySelector("#sig-delay-input")?.value || 2.5);
    setButtonBusy(btn, true, "Analyzing Signals…");
    try {
      const resp = await apiRequest("/api/v1/signals/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jid,
          intersection_id: currentCfg.id,
          stop_lines: currentCfg.stop_lines || [],
          signal_timeline: signalTimeline.length ? signalTimeline : undefined,
          signal_rois: signalRois.length ? signalRois : undefined,
          delay_s: Number.isFinite(delayS) && delayS > 0 ? delayS : 2.5,
          evaluate_intervention: true,
        }),
      });
      if (Array.isArray(resp.signal_timeline) && resp.signal_timeline.length && !signalTimeline.length) {
        signalTimeline = resp.signal_timeline;
        renderSignalList();
      }
      if (sigRoiResultEl) {
        sigRoiResultEl.innerHTML = renderSignalSummaryCard(resp.signal_analysis, resp.signal_intervention);
      }
      showToast("Signal ROI & intervention analysis completed.", "good");
    } catch (err) {
      showNote(`Signal ROI analysis failed: ${err.message}`, true);
      showToast(err.message, "error");
    } finally {
      setButtonBusy(btn, false);
    }
  });

  root.querySelector("#int-save-btn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    currentCfg.name = nameInput?.value.trim() || currentCfg.id;
    setButtonBusy(btn, true, "Saving…");
    try {
      const r = await apiRequest("/api/v1/intersections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentCfg),
      });
      if (r.intersection) {
        currentCfg = r.intersection;
        setDirty(false);
        showNote(`Saved intersection "${currentCfg.name}" to SQLite persistence.`);
        showToast(`Saved intersection "${currentCfg.name}".`, "good");
        await loadLists();
      }
    } catch (err) {
      showNote(`Could not save intersection: ${err.message}`, true);
      showToast(err.message, "error");
    } finally {
      setButtonBusy(btn, false);
    }
  });

  root.querySelector("#int-run-btn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const jid = jobSel?.value;
    if (!jid) {
      showNote("Analyze or select a completed video job first.", true);
      showToast("Select a completed video job first.", "warn");
      return;
    }
    currentCfg.name = nameInput?.value.trim() || currentCfg.id;
    setButtonBusy(btn, true, "Analyzing…");
    try {
      await apiRequest("/api/v1/intersections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentCfg),
      });
      setDirty(false);
      const resp = await apiRequest(`/api/v1/intersections/${encodeURIComponent(currentCfg.id)}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jid,
          speed_limit_kmh: Number(speedInput?.value || 50),
          signal_timeline: signalTimeline.length ? signalTimeline : null,
          signal_rois: signalRois.length ? signalRois : null,
          signal_delay_s: Number(root.querySelector("#sig-delay-input")?.value || 2.5),
          evaluate_signal_intervention: Boolean(signalTimeline.length || signalRois.length),
          signal_source_mode: signalRois.length && !signalTimeline.length ? "visual_roi_heuristic" : "manual_phase_config",
        }),
      });
      renderDiagnostics(resp.diagnostics);
      showNote(`Completed diagnostics for ${cleanDisplayName(jid)}.`);
      showToast("Completed intersection & signal diagnostics.", "good");
      await loadLists();
    } catch (err) {
      showNote(`Diagnostics failed: ${err.message}`, true);
      showToast(err.message, "error");
    } finally {
      setButtonBusy(btn, false);
    }
  });

  siteSel?.addEventListener("change", () => {
    const found = intersections.find((x) => x.id === siteSel.value);
    if (found) {
      currentCfg = found;
      if (nameInput) nameInput.value = found.name || found.id;
      setDirty(false);
      drawGeometryCanvas();
    }
  });

  async function loadLists() {
    try {
      const [intR, jobR] = await Promise.all([
        apiRequest("/api/v1/intersections"),
        apiRequest("/api/videos"),
      ]);
      intersections = intR.intersections || [];
      jobs = jobR.videos || jobR.jobs || [];

      if (siteSel) {
        siteSel.innerHTML = [
          `<option value="${esc(currentCfg.id)}">${esc(currentCfg.name)} (Active Draft)</option>`,
          ...intersections.filter((x) => x.id !== currentCfg.id).map((x) => `<option value="${esc(x.id)}">${esc(x.name)}</option>`),
        ].join("");
        upgradeAllControls(siteSel.parentElement || siteSel);
      }
      if (jobSel) {
        const activeJid = isRealVideoMode() ? dataSource().job_id : "";
        jobSel.innerHTML = jobs.length
          ? jobs.map((j) => `<option value="${esc(j.job_id)}" ${j.job_id === activeJid ? "selected" : ""}>${esc(cleanDisplayName(j.video_filename || j.job_id))}</option>`).join("")
          : `<option value="">No completed video jobs yet</option>`;
        upgradeAllControls(jobSel.parentElement || jobSel);
      }
    } catch {
      if (jobSel) jobSel.innerHTML = `<option value="">Could not load analysed videos</option>`;
    }
  }

  drawGeometryCanvas();
  loadLists();
}
