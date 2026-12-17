// Event explorer view — trajectory paths, velocity braking traces, TreeSHAP factor breakdown,
// and explicit distinction between Event Window Min TTC vs Instantaneous Frame TTC + Measurement Confidence / Uncertainty (±m).
import { scene, config, fmtTtc, capitalize, eventsOf, isRealVideoMode, calibrationDiagnostics, notEvaluatedReason } from "../data.js";
import { render, chartColors as C, chartFont } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, pill, esc, upgradeAllControls, disclosurePanel, bindDisclosureCharts } from "./ui.js";

const FACTOR_NAMES = {
  ttc_capped: "Short time to collision",
  closing_speed: "High closing speed",
  distance: "Small gap",
  max_decel: "Hard braking",
  lateral_closing: "Sideways cut-in",
  rel_speed: "Large speed difference",
  heading_diff: "Conflicting directions",
  speed_max: "High speed",
  abs_lat: "Lateral offset",
  density: "Dense traffic",
  in_zone: "Inside the junction",
  ttc_obb_capped: "Oriented bounding-box TTC",
  drac: "Required deceleration (DRAC)",
  psd: "Stopping distance margin (PSD)",
  vru_involved: "VRU involvement",
  dttc_dt: "TTC closure rate",
  accel_min: "Peak braking",
  closing_trend: "Closure acceleration",
  kinematic_override: "Kinematic safety override",
};

function fmtTime(s) {
  if (s == null || !isFinite(s)) return "—";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

export function renderEvents(root) {
  const sc = scene();
  const cfg = config();
  const danger = cfg.ttc_danger ?? 1.5;
  const label = sc ? sc.label : "";
  const evData = eventsOf();
  const events = evData?.events || [];
  const traj = evData?.traj || [];
  const realVideo = isRealVideoMode();
  const diag = calibrationDiagnostics();

  if (!sc) {
    root.innerHTML =
      pageHead("Event Explorer", "Inspect conflict trajectories, velocity traces, TTC metrics, uncertainty & TreeSHAP causes.") +
      `<div class="empty" style="padding:36px 24px">
        <p style="font-weight:700;color:var(--ink);margin:0 0 8px">No analyzed real video loaded yet</p>
        <p style="margin:0 0 18px;color:var(--muted)">Upload or select an analyzed clip first to inspect individual near-miss events.</p>
        <a class="btn btn-primary btn-sm" href="#/upload">Analyze a Real Video</a>
      </div>`;
    return;
  }

  if (!events.length) {
      root.innerHTML =
      pageHead("Event Explorer", `${esc(label)}`) +
      `<div class="empty" role="status"><p style="font-weight:600;color:var(--ink)">${notEvaluatedReason() ? "This clip was not evaluated." : "No conflict events were flagged by this analysis."}</p>
       <p style="margin:6px 0 14px;color:var(--muted)">${esc(notEvaluatedReason() || "This means no event met the configured alert criteria; it does not establish that the footage is conflict-free.")}</p>
       <a class="btn btn-secondary btn-sm" href="#/overview">Return to Overview</a></div>`;
    return;
  }

  const sorted = [...events].sort((a, b) => (b.risk_peak ?? b.peak_risk ?? 0) - (a.risk_peak ?? a.peak_risk ?? 0));

  const hashQuery = location.hash.split("?")[1] || "";
  const urlRank = parseInt(new URLSearchParams(hashQuery).get("rank") || "0", 10);
  const initialIdx = Number.isFinite(urlRank) && urlRank >= 0 && urlRank < sorted.length ? urlRank : 0;

  let activeFilter = "all";

  const filterHtml = `
    <div class="filter-pills" id="ev-sev-pills" role="group" aria-label="Filter conflicts by severity">
      <button type="button" class="fpill on" data-lvl="all" aria-pressed="true">All (${sorted.length})</button>
      <button type="button" class="fpill" data-lvl="high" aria-pressed="false">High (${sorted.filter((x) => x.risk_level === "high").length})</button>
      <button type="button" class="fpill" data-lvl="medium" aria-pressed="false">Medium (${sorted.filter((x) => x.risk_level === "medium").length})</button>
    </div>`;

  const selectorHtml = `
    <div class="panel pad-lg" style="margin-bottom:18px">
      ${sectionHead("Select Conflict Event", "Ranked highest peak risk first — filter by severity or step through events.", filterHtml)}
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <div class="select-wrap" style="flex:1 1 240px;min-width:0;max-width:100%">
          <select id="event-pick" aria-label="Conflict event selector"></select>
        </div>
        <div style="display:inline-flex;align-items:center;gap:6px">
          <button type="button" class="btn btn-secondary btn-sm" id="ev-prev" aria-label="Previous conflict event">Prev</button>
          <span id="ev-pos" class="num" style="font-size:12px;color:var(--muted);min-width:56px;text-align:center" aria-live="polite"></span>
          <button type="button" class="btn btn-secondary btn-sm" id="ev-next" aria-label="Next conflict event">Next</button>
        </div>
      </div>
    </div>`;

  root.innerHTML =
    pageHead("Event Explorer", `${esc(label)} — inspect vehicle paths, braking traces, TTC metrics, uncertainty & TreeSHAP causes`) +
    selectorHtml +
    `<div id="event-detail"></div>`;

  const select = root.querySelector("#event-pick");
  const detail = root.querySelector("#event-detail");

  function populateOptions(targetIdx = null) {
    const filtered = sorted
      .map((e, i) => ({ e, i }))
      .filter(({ e }) => activeFilter === "all" || e.risk_level === activeFilter);
    select.innerHTML = filtered.length
      ? filtered.map(({ e, i }) => {
          const aLbl = e.track_a_label || `#${e.track_id_a ?? e.track_a}`;
          const bLbl = e.track_b_label || `#${e.track_id_b ?? e.track_b}`;
          const rVal = Math.round(e.risk_peak ?? e.peak_risk ?? 0);
          return `<option value="${i}">#${i + 1} | ${esc(e.type_name || e.conflict_type)} (${esc(aLbl)} vs ${esc(bLbl)}) at ${fmtTime(e.t_peak ?? e.peak_time)} — Peak Risk ${rVal}%</option>`;
        }).join("")
      : `<option value="">No events match filter</option>`;
    upgradeAllControls(select.parentElement || select);
    if (filtered.length) {
      const pick = targetIdx != null && filtered.some((x) => x.i === targetIdx) ? targetIdx : filtered[0].i;
      select.value = String(pick);
      showEvent(pick);
    } else {
      detail.innerHTML = `<div class="empty">No events in this severity tier.</div>`;
    }
  }

  function showEvent(idx) {
    const e = sorted[idx];
    if (!e) return;
    const a = e.track_id_a ?? e.track_a;
    const b = e.track_id_b ?? e.track_b;
    const aLbl = e.track_a_label || (a === 0 ? "Host Vehicle" : `Vehicle #${a}`);
    const bLbl = e.track_b_label || (b === 0 ? "Host Vehicle" : `Vehicle #${b}`);
    const peakRisk = Math.round(e.risk_peak ?? e.peak_risk ?? 0);
    const minTtcVal = e.min_ttc;
    const instTtcVal = e.instantaneous_ttc ?? e.ttc_obb ?? e.min_ttc;
    const distVal = e.distance ?? e.min_distance;
    const closeMs = e.closing_speed;
    const closeKmh = e.closing_speed_kmh != null ? e.closing_speed_kmh : (closeMs != null ? Math.abs(closeMs) * 3.6 : null);

    const confPct = e.confidence != null
      ? `${Math.round(Number(e.confidence) * 100)}%`
      : (realVideo ? "Not reported" : "Ground truth (simulation)");
    const uncStr = e.uncertainty_m != null
      ? `±${Number(e.uncertainty_m).toFixed(2)} m`
      : (realVideo ? "Not measured" : "Simulation coordinates");
    const validityLbl = e.validity || (realVideo ? (diag?.calibration_status || "Not reported") : "Simulation ground truth");

    const kpiItems = [
      { label: "Peak Risk Score", value: `<span class="num">${peakRisk}%</span>`, note: `${e.risk_level} risk tier`, tone: e.risk_level === "high" ? "danger" : "" },
      { label: "Event Window Min TTC", value: `<span class="num">${fmtTtc(minTtcVal)}</span>`, note: `danger below ${danger} s`, tone: minTtcVal != null && minTtcVal < danger ? "danger" : "" },
      { label: "Instantaneous Frame TTC", value: `<span class="num">${fmtTtc(instTtcVal)}</span>`, note: e.ttc_obb != null ? `OBB TTC: ${Number(e.ttc_obb).toFixed(2)} s` : "at peak risk frame", tone: instTtcVal != null && instTtcVal < danger ? "danger" : "" },
      { label: "Gap & Closing Speed", value: `<span class="num">${distVal != null ? Number(distVal).toFixed(1) + " m" : "—"}</span>`, note: closeKmh != null ? `Closing ${Number(closeKmh).toFixed(1)} km/h` : "center separation" },
      { label: "Confidence / Uncertainty", value: `<span class="num">${confPct} (${uncStr})</span>`, note: validityLbl },
    ];

    const ssmBadges = [];
    if (e.kinematic_override) {
      const rawPeak = e.risk_model_peak ?? e.raw_model_score ?? null;
      ssmBadges.push(pill("medium", rawPeak != null ? `Override (Raw ML ${Math.round(Number(rawPeak))}% → ${peakRisk}%)` : "Kinematic Override"));
    }
    if (e.mttc != null) ssmBadges.push(pill("info", `MTTC: ${Number(e.mttc).toFixed(2)} s`));
    if (e.drac != null) ssmBadges.push(pill(Number(e.drac) >= 3.35 ? "high" : "info", `DRAC: ${Number(e.drac).toFixed(2)} m/s²`));
    if (e.psd != null) ssmBadges.push(pill(Number(e.psd) < 1.0 ? "high" : "info", `PSD: ${Number(e.psd).toFixed(2)}`));
    if (e.delta_v_kmh != null) ssmBadges.push(pill("info", `ΔV: ${Number(e.delta_v_kmh).toFixed(1)} km/h`));

    const info = `<div class="evt-note" style="margin:0 0 18px;justify-content:space-between;gap:12px">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        ${pill(e.risk_level, capitalize(e.risk_level) + " risk")}
        <span>${esc(e.reason)}</span>
      </div>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">${ssmBadges.slice(0, 2).join("")}</div>
    </div>`;

    const factors = e.factors || {};
    const factorKeys = Object.keys(factors).sort((x, y) => factors[y] - factors[x]);
    const factorPanel = factorKeys.length
      ? chartPanel({
          title: "TreeSHAP Risk Attribution",
          find: `${FACTOR_NAMES[e.primary_factor || factorKeys[0]] || e.primary_factor || factorKeys[0]} contributed most strongly.`,
          height: Math.max(190, factorKeys.length * 28 + 60),
          option: {
            grid: { left: 4, right: 56, top: 6, bottom: 2, containLabel: true },
            tooltip: { trigger: "axis", backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1, textStyle: { color: "#1A1816", fontFamily: chartFont } },
            xAxis: { type: "value", show: false },
            yAxis: {
              type: "category",
              data: [...factorKeys].reverse().map((k) => FACTOR_NAMES[k] || k),
              axisLine: { show: false }, axisTick: { show: false },
              axisLabel: { color: C.ink2, fontSize: 12.5, fontFamily: chartFont },
            },
            series: [{
              type: "bar", data: [...factorKeys].reverse().map((k) => factors[k]),
              barMaxWidth: 18,
              itemStyle: { color: C.accent, borderRadius: [0, 6, 6, 0] },
              label: { show: true, position: "right", distance: 8, color: C.ink, fontSize: 12, fontWeight: 600, fontFamily: chartFont, formatter: (p) => `+${(+p.value).toFixed(2)}` },
            }],
          },
          caption: "Contribution to the model's raw log-odds. The score shown is calibrated and can be raised or capped by kinematic rules.",
        })
      : null;

    const tStart = e.t_start ?? Math.max(0, (e.t_peak ?? 0) - 0.5);
    const tEnd = e.t_end ?? ((e.t_peak ?? 0) + 0.5);
    const baseTraj = Array.isArray(e.trajectory_window) && e.trajectory_window.length ? e.trajectory_window : traj;
    const windowTraj = baseTraj.filter((p) => p.t != null && p.t >= tStart - 3.5 && p.t <= tEnd + 3.5);
    const pairTraj = windowTraj.filter((p) => p.track_id == a || p.track_id == b);
    const otherTraj = traj.filter((p) => p.t != null && p.t >= tStart - 3.5 && p.t <= tEnd + 3.5 && p.track_id != a && p.track_id != b);
    const trajA = pairTraj.filter((p) => p.track_id == a).sort((x, y) => x.t - y.t);
    const trajB = pairTraj.filter((p) => p.track_id == b).sort((x, y) => x.t - y.t);

    let pathPanel = null;
    if (pairTraj.length > 0 || (e.x_a != null && e.y_a != null)) {
      const allX = pairTraj.map((p) => p.x).concat([e.x_a, e.x_b].filter((v) => v != null));
      const allY = pairTraj.map((p) => p.y).concat([e.y_a, e.y_b].filter((v) => v != null));
      const pad = 12;
      const xMin = Math.floor(Math.min(...allX) - pad);
      const xMax = Math.ceil(Math.max(...allX) + pad);
      const yMin = Math.floor(Math.min(...allY) - pad);
      const yMax = Math.ceil(Math.max(...allY) + pad);

      pathPanel = chartPanel({
        title: "Vehicle Approach Trajectories",
        find: `Diamonds pinpoint vehicle positions at peak risk (${uncStr} spatial uncertainty); grey points show surrounding traffic.`,
        height: 360,
        option: {
          grid: { left: 8, right: 12, top: 28, bottom: 30, containLabel: true },
          tooltip: { trigger: "item", backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1, textStyle: { color: "#1A1816", fontFamily: chartFont } },
          legend: { show: true, top: 0, right: 0, textStyle: { color: C.ink2, fontSize: 12, fontFamily: chartFont } },
          xAxis: { type: "value", name: "x (m)", min: xMin, max: xMax, nameLocation: "middle", nameGap: 24, nameTextStyle: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11.5, fontFamily: chartFont, formatter: (v) => `${Math.round(v)}` }, splitLine: { show: false } },
          yAxis: { type: "value", name: "y (m)", min: yMin, max: yMax, nameTextStyle: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11.5, fontFamily: chartFont, formatter: (v) => `${Math.round(v)}` }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } } },
          series: [
            { name: "Traffic", type: "scatter", data: otherTraj.map((p) => [p.x, p.y]), symbolSize: 3, itemStyle: { color: "rgba(124, 113, 103, 0.35)" }, silent: true, z: 1 },
            { name: aLbl, type: "line", data: trajA.map((p) => [p.x, p.y]), showSymbol: false, lineStyle: { color: C.accent, width: 2.5 }, itemStyle: { color: C.accent }, z: 2 },
            { name: bLbl, type: "line", data: trajB.map((p) => [p.x, p.y]), showSymbol: false, lineStyle: { color: C.high, width: 2.5 }, itemStyle: { color: C.high }, z: 2 },
            ...(e.x_a != null ? [{ type: "scatter", data: [[e.x_a, e.y_a]], symbol: "diamond", symbolSize: 13, itemStyle: { color: C.accent, borderColor: "#FFFFFF", borderWidth: 1.5 }, z: 3, silent: true }] : []),
            ...(e.x_b != null ? [{ type: "scatter", data: [[e.x_b, e.y_b]], symbol: "diamond", symbolSize: 13, itemStyle: { color: C.high, borderColor: "#FFFFFF", borderWidth: 1.5 }, z: 3, silent: true }] : []),
          ],
        },
      });
    }

    let speedPanel = null;
    if (pairTraj.length > 0) {
      speedPanel = chartPanel({
        title: "Speed Profile & Braking Window",
        find: "Crimson shaded region highlights the active conflict interval.",
        height: 240,
        option: {
          grid: { left: 8, right: 14, top: 30, bottom: 30, containLabel: true },
          legend: { show: true, top: 0, right: 0, textStyle: { color: C.ink2, fontSize: 12, fontFamily: chartFont } },
          tooltip: { trigger: "axis", backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1, textStyle: { color: "#1A1816", fontFamily: chartFont } },
          xAxis: { type: "value", name: "time (s)", nameLocation: "middle", nameGap: 24, nameTextStyle: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, splitLine: { show: false } },
          yAxis: { type: "value", name: "km/h", nameTextStyle: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, min: 0, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11.5, fontFamily: chartFont }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } } },
          series: [
            {
              name: aLbl, type: "line", data: trajA.filter((p) => p.speed != null).map((p) => [p.t, +(p.speed * 3.6).toFixed(1)]), showSymbol: false,
              lineStyle: { color: C.accent, width: 2.2 }, itemStyle: { color: C.accent }, z: 2,
              ...(tStart != null ? {
                markArea: {
                  silent: true,
                  itemStyle: { color: "rgba(200, 40, 45, 0.10)", borderColor: "rgba(200, 40, 45, 0.45)", borderWidth: 1, borderType: "dashed" },
                  data: [[{ xAxis: tStart }, { xAxis: Math.max(tEnd, tStart + 0.1) }]],
                },
              } : {}),
            },
            { name: bLbl, type: "line", data: trajB.filter((p) => p.speed != null).map((p) => [p.t, +(p.speed * 3.6).toFixed(1)]), showSymbol: false, lineStyle: { color: C.high, width: 2.2 }, itemStyle: { color: C.high }, z: 2 },
          ],
        },
      });
    }

    const leftCol = pathPanel ? pathPanel.html : "";
    const rightCol = factorPanel ? factorPanel.html : `<section class="panel pad-lg"><h2 class="sec-title">Factor Breakdown</h2><p class="caption">No factor attribution stored.</p></section>`;

    const rawModelPeak = e.risk_model_peak ?? e.raw_model_score ?? null;
    const ssmCardsHtml = `
      <div class="ssm-grid" style="margin-bottom:${speedPanel ? "16px" : "0"}">
        <div class="ssm-card"><div class="ssm-lbl">MTTC</div><div class="ssm-val num">${e.mttc != null ? `${Number(e.mttc).toFixed(2)} s` : "—"}</div><div class="ssm-sub">Modified TTC</div></div>
        <div class="ssm-card"><div class="ssm-lbl">DRAC</div><div class="ssm-val num">${e.drac != null ? `${Number(e.drac).toFixed(2)} m/s²` : "—"}</div><div class="ssm-sub">Emergency &ge; 3.35</div></div>
        <div class="ssm-card"><div class="ssm-lbl">PSD Ratio</div><div class="ssm-val num">${e.psd != null ? Number(e.psd).toFixed(2) : "—"}</div><div class="ssm-sub">&lt; 1.0 unsafe margin</div></div>
        <div class="ssm-card"><div class="ssm-lbl">Impact &Delta;V</div><div class="ssm-val num">${e.delta_v_kmh != null ? `${Number(e.delta_v_kmh).toFixed(1)} km/h` : "—"}</div><div class="ssm-sub">Relative closing ΔV</div></div>
        <div class="ssm-card"><div class="ssm-lbl">Raw ML Peak</div><div class="ssm-val num">${rawModelPeak != null ? `${Math.round(Number(rawModelPeak))}%` : "—"}</div><div class="ssm-sub">${e.kinematic_override ? "Before kinematic floor" : "Unmodified ML score"}</div></div>
        <div class="ssm-card"><div class="ssm-lbl">Adjusted Peak</div><div class="ssm-val num">${peakRisk}%</div><div class="ssm-sub">${e.kinematic_override ? "Kinematic floor active" : "Calibrated score"}</div></div>
      </div>`;

    const ssmSummaryParts = [];
    if (e.mttc != null) ssmSummaryParts.push(`MTTC ${Number(e.mttc).toFixed(2)} s`);
    if (e.drac != null) ssmSummaryParts.push(`DRAC ${Number(e.drac).toFixed(2)} m/s²`);
    if (e.kinematic_override && rawModelPeak != null) ssmSummaryParts.push(`ML ${Math.round(Number(rawModelPeak))}% → ${peakRisk}%`);

    const extendedDisclosure = disclosurePanel({
      id: "event-ssm-disclosure",
      title: "Speed Profile, Braking Window & Extended SSM Telemetry",
      subtitle: "Time-series speed traces during the conflict window plus MTTC, DRAC, PSD, ΔV, and ML vs kinematic-override peaks.",
      badge: ssmSummaryParts.length ? ssmSummaryParts.join(" · ") : "Extended SSMs",
      open: false,
      bodyHtml: ssmCardsHtml + (speedPanel ? speedPanel.html : ""),
    });

    detail.innerHTML = info + kpis(kpiItems, 0) + `<div class="grid c32">${leftCol}${rightCol}</div>` + extendedDisclosure;
    if (pathPanel) pathPanel.mount(detail, render);
    if (factorPanel) factorPanel.mount(detail, render);
    if (speedPanel) bindDisclosureCharts(detail, [speedPanel], render);

    const visibleVals = [...select.options].map((o) => Number(o.value)).filter((n) => !Number.isNaN(n));
    const curPos = visibleVals.indexOf(idx);
    const posEl = root.querySelector("#ev-pos");
    const prevBtn = root.querySelector("#ev-prev");
    const nextBtn = root.querySelector("#ev-next");
    if (posEl) posEl.textContent = visibleVals.length && curPos >= 0 ? `${curPos + 1} / ${visibleVals.length}` : "0 / 0";
    if (prevBtn) prevBtn.disabled = curPos <= 0;
    if (nextBtn) nextBtn.disabled = curPos < 0 || curPos >= visibleVals.length - 1;
  }

  root.querySelectorAll("#ev-sev-pills .fpill").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll("#ev-sev-pills .fpill").forEach((b) => {
        b.classList.remove("on");
        b.setAttribute("aria-pressed", "false");
      });
      btn.classList.add("on");
      btn.setAttribute("aria-pressed", "true");
      activeFilter = btn.dataset.lvl;
      populateOptions();
    });
  });

  function stepEvent(delta) {
    const visibleVals = [...select.options].map((o) => Number(o.value)).filter((n) => !Number.isNaN(n));
    if (!visibleVals.length) return;
    const curPos = visibleVals.indexOf(+select.value);
    const nextPos = Math.max(0, Math.min(visibleVals.length - 1, (curPos < 0 ? 0 : curPos) + delta));
    const nextIdx = visibleVals[nextPos];
    if (nextIdx != null && String(nextIdx) !== select.value) {
      select.value = String(nextIdx);
      upgradeAllControls(select.parentElement || select);
      showEvent(nextIdx);
    }
  }

  root.querySelector("#ev-prev")?.addEventListener("click", () => stepEvent(-1));
  root.querySelector("#ev-next")?.addEventListener("click", () => stepEvent(1));
  select.addEventListener("change", () => showEvent(+select.value));
  populateOptions(initialIdx);

  const onArrowKey = (e) => {
    if (!root.isConnected || e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(tag)) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepEvent(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepEvent(1);
    }
  };
  document.addEventListener("keydown", onArrowKey);
  return () => document.removeEventListener("keydown", onArrowKey);
}
