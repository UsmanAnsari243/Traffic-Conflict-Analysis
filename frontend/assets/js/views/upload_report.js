// Upload report renderer: Layer 1 verdict + video + drivers/counterfactuals,
// and Layer 2 progressive disclosures for calibration/SSMs, timeline/BEV, corridor telemetry, audit comparison, and full events.
import { mediaUrl, openExport, token } from "../auth.js";
import { render, disposeAll, speedDistribution, flowTimeline, chartColors as C, chartFont } from "../charts.js";
import { loadVideoIntoStudio, computeCalibrationDiagnostics } from "../data.js";
import { kpis, sectionHead, pill, esc, meter, searchInput, enhanceTable, cleanDisplayName, upgradeAllControls, showToast, apiRequest, setButtonBusy, disclosurePanel } from "./ui.js";

const VRU_SET = new Set(["person", "bicycle", "motorcycle"]);

const VIOLATION_LABELS = {
  wrong_way: "Wrong-Way",
  hard_braking: "Hard Braking",
  crosswalk_non_yield: "Crosswalk Non-Yield",
  vru_non_yield: "VRU Non-Yield",
  rolling_stops: "Slow Pass Through Zone",
};

function prettyCode(s) {
  return String(s || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function formatDeviceTelemetry(rep) {
  const tel = rep.telemetry || {};
  const parts = [];
  const devRaw = String(tel.device ?? rep.device ?? "").trim();
  if (devRaw) {
    if (/cuda|gpu|^0$/i.test(devRaw)) {
      parts.push(tel.half || tel.fp16 ? "CUDA GPU (FP16)" : "CUDA GPU");
    } else if (/cpu/i.test(devRaw)) {
      parts.push("CPU");
    } else {
      parts.push(devRaw);
    }
  }
  const isVfr = Boolean(tel.vfr ?? tel.is_vfr ?? rep.vfr ?? (tel.fps_mode === "vfr"));
  if (isVfr) parts.push("VFR");
  if (tel.inference_fps != null && Number.isFinite(Number(tel.inference_fps))) {
    parts.push(`${Number(tel.inference_fps).toFixed(1)} inf FPS`);
  }
  if (tel.calibration_mode) {
    parts.push(String(tel.calibration_mode));
  } else if (rep.auto_calibrated) {
    parts.push("Auto-Calibrated VP");
  }
  return parts;
}

export function renderTrafficTelemetryBody(container, ta, seekAndPlay) {
  if (!container) return;
  disposeAll(container);

  if (!ta || typeof ta !== "object") {
    container.innerHTML = `
      <div class="empty" style="padding:20px;background:var(--surface)">
        <p style="margin:0 0 6px;font-weight:600;color:var(--ink)">Traffic telemetry not yet attached to this report.</p>
        <p style="margin:0;color:var(--muted)">Click <b>Recalculate Tripwires &amp; Speeds</b> above to compute flow, speeds, headways, TMC/O-D &amp; compliance violations from saved trajectories.</p>
      </div>`;
    return;
  }

  const vm = ta.volume_and_mix || {};
  const sp = ta.speeds_kmh || {};
  const hw = ta.headways || {};
  const tm = ta.turning_movements || {};
  const exp = ta.exposure_rates || {};
  const cv = ta.compliance_violations || {};
  const ts = Array.isArray(ta.time_series) ? ta.time_series : [];

  const flowVal = vm.hourly_flow_rate != null ? Math.round(Number(vm.hourly_flow_rate)).toLocaleString("en-US") : "—";
  const flowReliable = Boolean(vm.flow_reliable);
  const durS = vm.observation_duration_s ?? 0;
  const totalUsers = vm.total_road_users ?? 0;
  const userNoun = totalUsers === 1 ? "user" : "users";
  const flowNote = flowReliable
    ? `Reliable (>= 60 s window) | ${totalUsers} ${userNoun} (${vm.vru_count ?? 0} VRU)`
    : `Short clip (${durS} s) | ${totalUsers} ${userNoun} (${vm.vru_count ?? 0} VRU)`;

  const speedLimit = sp.speed_limit_kmh ?? 50;
  const medianSpd = sp.median_v50 ?? "—";
  const v85Spd = sp.p85_v85 ?? "—";
  const medianDisp = sp.median_v50 == null ? "—" : Math.round(Number(medianSpd));
  const v85Disp = sp.p85_v85 == null ? "—" : Math.round(Number(v85Spd));
  const expVal = exp.conflicts_per_1k_vehicles != null ? Math.round(Number(exp.conflicts_per_1k_vehicles)) : "—";

  const counts = cv.counts || {};
  const totalViol = Number(cv.total_violations ?? 0);

  const telemKpis = [
    {
      label: "Total Flow",
      value: `<span class="num">${flowVal === "—" ? "—" : `${flowVal} veh/hr`}</span>`,
      note: flowNote,
    },
    {
      label: "Median / V85 Speed",
      value: `<span class="num">${medianDisp} / ${v85Disp} km/h</span>`,
      note: `Limit ${speedLimit} km/h (${sp.speeding_pct ?? 0}% over) | ${sp.parked_count ?? 0} parked`,
    },
    {
      label: "Tailgating (< 1s)",
      value: `<span class="num">${hw.tailgating_events ?? 0} (${hw.tailgating_pct ?? 0}%)</span>`,
      note: `Median headway ${hw.median_headway_s != null ? hw.median_headway_s + " s" : "—"} (${hw.following_pairs_count ?? 0} pairs)`,
    },
    {
      label: "Exposure Rate",
      value: `<span class="num">${expVal === "—" ? "—" : `${expVal} / 1k veh`}</span>`,
      note: `${exp.high_risk_per_1k_vehicles ?? 0} high/1k | ${exp.vru_conflicts_per_100_vrus ?? 0} per 100 VRUs`,
    },
    {
      label: "Compliance Alerts",
      value: `<span class="num">${totalViol}</span>`,
      note: `${counts.wrong_way ?? 0} wrong-way | ${counts.hard_braking ?? 0} brake | ${(counts.crosswalk_non_yield ?? 0) + (counts.vru_non_yield ?? 0)} non-yield`,
      tone: totalViol > 0 ? "danger" : "",
    },
  ];

  const gateEntries = Object.entries(tm.gate_counts || {});
  const gateChipsHtml = gateEntries.length
    ? `<div class="tmc-gates">${gateEntries.map(([name, g]) => `
        <div class="tmc-gate-chip">
          <strong>${esc(name)}</strong>
          <span class="num">In ${g.in ?? 0} / Out ${g.out ?? 0}</span>
        </div>`).join("")}</div>`
    : "";

  const odRows = Array.isArray(tm.od_matrix) ? tm.od_matrix : [];
  const odTableHtml = odRows.length
    ? `<div class="table-wrap"><table class="data" aria-label="Origin-destination turning movement counts">
        <thead><tr><th>From</th><th>To</th><th>Movement</th><th class="num">Count</th><th>Class Mix</th></tr></thead>
        <tbody>
          ${odRows.map((r) => {
            const clsMix = Object.entries(r.by_class || {}).map(([c, n]) => `${c} (${n})`).join(", ");
            const mv = String(r.movement || "Through");
            const mvCls = mv === "U-Turn" ? "high" : mv === "Left" ? "medium" : "info";
            return `<tr>
              <td class="strong">${esc(r.from)}</td>
              <td class="strong">${esc(r.to)}</td>
              <td>${pill(mvCls, mv)}</td>
              <td class="num">${r.count ?? 0}</td>
              <td style="font-size:12px">${esc(clsMix || "—")}</td>
            </tr>`;
          }).join("")}
        </tbody>
      </table></div>`
    : `<p class="caption" style="margin:0">No Origin-Destination movements recorded across active gates/quadrants.</p>`;

  const violCountsHtml = totalViol > 0
    ? `<div class="viol-counts">
        ${Object.entries(VIOLATION_LABELS)
          .filter(([k]) => Number(counts[k] ?? 0) > 0)
          .map(([k, lbl]) => `<span class="cls-chip vru"><span>${esc(lbl)}</span><span class="num">${Number(counts[k])}</span></span>`)
          .join("")}
      </div>`
    : "";

  const violEvents = Array.isArray(cv.events) ? cv.events : [];
  const violListHtml = violEvents.length
    ? `<div class="viol-list">
        ${violEvents.map((ev) => {
          const sev = String(ev.severity || "medium").toLowerCase();
          const typeLabel = VIOLATION_LABELS[ev.type] || prettyCode(ev.type || "violation");
          return `
            <button type="button" class="viol-row" data-seek="${ev.t ?? 0}" title="Jump video to ${ev.t ?? 0} s">
              <div class="viol-row-top">
                <span style="display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap">
                  ${pill(sev, sev.toUpperCase())}
                  <span class="strong" style="font-size:12.5px">${esc(typeLabel)}</span>
                  <span style="font-size:12px;color:var(--muted)">#${esc(ev.track_id)} (${esc(ev.cls || "vehicle")})</span>
                </span>
                <span class="num" style="font-size:11.5px;color:var(--accent-text)">${ev.t ?? 0} s</span>
              </div>
              <div class="viol-row-detail">${esc(ev.detail || "")}</div>
            </button>`;
        }).join("")}
      </div>`
    : `<p class="caption" style="margin:0">No behavioral or compliance violations detected (wrong-way, hard braking, non-yield to road users, slow zone passes).</p>`;

  const tmModeLabel = tm.mode === "virtual_tripwires" ? "Virtual Tripwires" : "Auto-Quadrant (N/S/E/W)";

  container.innerHTML = `
    ${kpis(telemKpis, 0)}

    <div class="grid c2" style="margin-bottom:16px">
      <div class="panel" style="padding:18px 20px;box-shadow:none">
        ${sectionHead("Speed Distribution", `Mean ${sp.mean ?? "—"} km/h | V50 ${medianSpd} km/h | V85 ${v85Spd} km/h (red bands >= ${speedLimit} km/h limit)`)}
        <div id="traffic-speed-chart" class="chart" style="height:230px"></div>
      </div>
      <div class="panel" style="padding:18px 20px;box-shadow:none">
        ${sectionHead("Flow & Mean Speed Timeline", "Road users present in each equal time interval & average flowing speed")}
        <div id="traffic-flow-chart" class="chart" style="height:230px"></div>
      </div>
    </div>

    <div class="grid c2" style="margin-bottom:0">
      <div class="panel" style="padding:18px 20px;box-shadow:none">
        ${sectionHead("Turning Movement Counts (TMC) & O-D Matrix", "Origin-destination transitions across configured gates or approach corridors", pill("info", tmModeLabel))}
        ${gateChipsHtml}
        ${odTableHtml}
      </div>
      <div class="panel" style="padding:18px 20px;box-shadow:none">
        ${sectionHead("Compliance & Behavioral Violations", "Click any flagged violation row to seek the annotated video")}
        ${violCountsHtml}
        ${violListHtml}
      </div>
    </div>
  `;

  const mountCharts = () => {
    const hostDetails = container.closest("details");
    if (hostDetails && !hostDetails.open) return;
    const spdChartEl = container.querySelector("#traffic-speed-chart");
    const spdHist = Array.isArray(sp.histogram) ? sp.histogram : [];
    if (spdChartEl && spdHist.length) {
      render(spdChartEl, speedDistribution(spdHist, { speedLimit }), 230);
    } else if (spdChartEl) {
      spdChartEl.innerHTML = `<p class="caption">No flowing vehicle speed samples recorded.</p>`;
    }

    const flowChartEl = container.querySelector("#traffic-flow-chart");
    if (flowChartEl && ts.length) {
      render(flowChartEl, flowTimeline(ts), 230);
    } else if (flowChartEl) {
      flowChartEl.innerHTML = `<p class="caption">No time-series bins available.</p>`;
    }
  };

  mountCharts();
  const hostDetails = container.closest("details");
  if (hostDetails && !hostDetails.dataset.telemToggleBound) {
    hostDetails.dataset.telemToggleBound = "1";
    hostDetails.addEventListener("toggle", () => {
      if (hostDetails.open) mountCharts();
    });
  }

  container.querySelectorAll(".viol-row[data-seek]").forEach((btn) => {
    btn.addEventListener("click", () => seekAndPlay(btn.dataset.seek));
  });
}

export function renderUploadReport({ reportContainer, rep, recentJobsCache, calibrator, onReportMutated, showError }) {
  disposeAll(reportContainer);

  const unassessed = rep.assessment?.status === "not_evaluated" ? rep.assessment.reason : null;
  const peakConflictScore = rep.surrogate_conflict_score ?? rep.accident_probability ?? null;
  const isHigh = peakConflictScore != null && peakConflictScore >= 60;
  const isMed = peakConflictScore != null && peakConflictScore >= 30;
  const isLow = peakConflictScore != null && peakConflictScore >= 10;
  const levelCls = isHigh ? "high" : isMed ? "medium" : isLow ? "low" : peakConflictScore == null ? "info" : "good";

  const ttcs = (rep.events || []).map((e) => e.min_ttc).filter((v) => v !== null && v !== undefined);
  const minTtc = ttcs.length ? Math.min(...ttcs) : null;
  const closings = (rep.events || []).map((e) => e.closing_speed_kmh).filter((v) => v !== null && v !== undefined);
  const maxClosing = closings.length ? Math.max(...closings) : null;

  const evt = rep.evt_metrics || {};
  const extrapValid = Boolean(evt.extrapolation_valid);
  const crashProbPct = evt.crash_prob_gpd != null ? `${(Number(evt.crash_prob_gpd) * 100).toFixed(2)}%` : "not estimable";
  const tailRate = evt.severe_tail_rate_per_hr != null ? `${evt.severe_tail_rate_per_hr} / hr` : "Not estimable";
  const gpdSamples = evt.gpd_samples ?? 0;

  const clsMap = rep.class_breakdown || {};
  const clsChips = Object.entries(clsMap)
    .sort((a, b) => b[1] - a[1])
    .map(([cls, count]) => `<span class="cls-chip${VRU_SET.has(cls) ? " vru" : ""}"><span>${esc(cls)}</span><span class="num">${count}</span></span>`)
    .join("");

  const factorBars = (rep.primary_factors || []).map((f) => {
    const m = String(f.impact || "").match(/(\d+(?:\.\d+)?)%/);
    const share = m ? Math.min(100, parseFloat(m[1])) : 0;
    return `
      <div class="shap-item">
        <div class="shap-row">
          <span class="shap-name">${esc(f.factor)}</span>
          <span class="shap-share">${esc(f.impact)}</span>
        </div>
        <div class="shap-track"><div class="shap-fill" style="width:${share}%"></div></div>
      </div>`;
  }).join("");

  const kpiItems = [
    { label: "Peak Conflict Risk", value: `<span class="num">${peakConflictScore == null ? "—" : `${peakConflictScore}%`}</span>`, note: unassessed || (rep.assessment?.status === "partial" ? `partial: ${rep.assessment.reason}` : "surrogate conflict score; not a crash probability"), tone: isHigh ? "danger" : "" },
    { label: "Critical Events", value: `<span class="num">${unassessed ? "—" : rep.total_conflicts}</span>`, note: unassessed ? "not evaluated" : "Near-miss incidents flagged" },
    { label: "Closest TTC", value: `<span class="num">${minTtc !== null ? minTtc + " s" : "—"}</span>`, note: "Danger below 1.5 s", tone: minTtc !== null && minTtc < 1.5 ? "danger" : "" },
    { label: "Peak Closing Speed", value: `<span class="num">${maxClosing !== null ? maxClosing + " km/h" : "—"}</span>`, note: rep.analysis_seconds ? `Analyzed in ${rep.analysis_seconds} s` : `${rep.vehicles_analyzed} road users` },
  ];

  const otherCompleted = recentJobsCache.filter((j) => j.job_id !== rep.job_id && j.status === "completed");
  const compareOpts = otherCompleted.map((j) => `<option value="${esc(j.job_id)}">${esc(cleanDisplayName(j.video_filename || j.job_id))} (${j.surrogate_conflict_score ?? j.accident_probability ?? "—"}%)</option>`).join("");

  const diag = computeCalibrationDiagnostics(rep) || {};
  const mountMeta = diag.camera_mount_type ? ` | Mount: ${diag.camera_mount_type}` : "";
  const limitText = Array.isArray(diag.calibration_limitations)
    ? diag.calibration_limitations.join("; ")
    : (diag.calibration_limitations ? String(diag.calibration_limitations) : "");

  const eventsRows = (rep.events || []).map((e) => {
    const aBase = e.track_a_label || (e.track_a === 0 ? "Host Vehicle" : `#${e.track_a}`);
    const bBase = e.track_b_label || (e.track_b === 0 ? "Host Vehicle" : `#${e.track_b}`);
    const aTag = e.track_a_cls && e.track_a !== 0 ? ` (${e.track_a_cls})` : "";
    const bTag = e.track_b_cls && e.track_b !== 0 ? ` (${e.track_b_cls})` : "";
    const lvl = String(e.risk_level).toLowerCase();
    const isOverride = Boolean(e.kinematic_override ?? e.kinematicOverride);
    const rawScore = e.risk_model_peak ?? e.raw_model_score ?? e.rawModelScore;
    const overrideHtml = isOverride
      ? `<div style="margin-top:4px">${pill("medium", rawScore != null ? `Override (raw ${Math.round(Number(rawScore))}%)` : "Physical Override")}</div>`
      : "";
    const subtypeVal = e.subtype ? String(e.subtype) : "";
    const subtypePretty = subtypeVal ? prettyCode(subtypeVal) : "";
    const showSubtype = subtypePretty && subtypePretty.toLowerCase() !== String(e.conflict_type || "").toLowerCase();
    const subtypeHtml = showSubtype
      ? `<div style="margin-top:4px">${pill("info", subtypePretty)}</div>`
      : "";

    const tSec = Number(e.time_s ?? 0);
    const evUncM = e.uncertainty_m != null ? Number(e.uncertainty_m) : null;
    const evConf = e.confidence != null ? Number(e.confidence) : null;
    const instTtcVal = e.instantaneous_ttc ?? e.ttc_obb ?? e.min_ttc;

    return `
    <tr class="row-click" data-level="${esc(lvl)}" data-seek="${tSec}" title="Click to jump video to ${tSec} s">
      <td style="width:130px" data-sort="${Number(e.risk_score ?? 0)}">${meter(Number(e.risk_score ?? 0), lvl)}</td>
      <td>${pill(lvl, e.risk_level || lvl.toUpperCase())}${overrideHtml}</td>
      <td class="strong">${esc(aBase + aTag)} vs ${esc(bBase + bTag)}</td>
      <td class="strong">${esc(e.conflict_type || "Conflict")}${subtypeHtml}</td>
      <td class="num" data-sort="${tSec}">${tSec} s</td>
      <td class="num ${e.min_ttc != null && e.min_ttc < 1.5 ? "danger" : ""}" data-sort="${e.min_ttc ?? 999}">${e.min_ttc != null ? e.min_ttc + " s" : "—"}</td>
      <td class="num ${instTtcVal != null && instTtcVal < 1.5 ? "danger" : ""}" data-sort="${instTtcVal ?? 999}">${instTtcVal != null ? instTtcVal + " s" : "—"}</td>
      <td class="num" data-sort="${e.mttc ?? 999}">${e.mttc != null ? e.mttc + " s" : "—"}</td>
      <td class="num ${e.drac != null && e.drac >= 3.35 ? "danger" : ""}" data-sort="${e.drac ?? 0}">${e.drac != null ? e.drac + " m/s²" : "—"}</td>
      <td class="num ${e.psd != null && e.psd < 1.0 ? "danger" : ""}" data-sort="${e.psd ?? 999}">${e.psd != null ? e.psd : "—"}</td>
      <td class="num" data-sort="${e.delta_v_kmh ?? 0}">${e.delta_v_kmh != null ? e.delta_v_kmh + " km/h" : "—"}</td>
      <td class="num" data-sort="${e.distance_m}">${e.distance_m} m</td>
      <td class="num" data-sort="${evConf ?? -1}" style="font-size:11.5px">${evConf != null ? `${Math.round(evConf * 100)}%` : "Not reported"} (${evUncM != null ? `&plusmn;${evUncM.toFixed(2)} m` : "uncertainty not measured"})</td>
      <td style="font-size:12px">${esc(e.reason)}</td>
    </tr>`;
  }).join("");

  const telParts = formatDeviceTelemetry(rep);
  const telText = telParts.length ? ` | Runtime: ${telParts.map((p) => esc(p)).join(" | ")}` : "";
  const initSpeedLimit = rep.traffic_analytics?.speeds_kmh?.speed_limit_kmh ?? calibrator.getSpeedLimitKmh();

  const diagSsmBodyHtml = `
    <div class="calib-diag-inline" style="margin-bottom:20px">
      <div class="diag-grid">
        <div class="diag-card">
          <div class="diag-lbl">Calibration Status</div>
          <div class="diag-val">${esc(diag.calibration_status || "Calibration not reported")}</div>
          <div class="diag-sub">Mode: <code>${esc(diag.calibration_mode || "unknown")}</code>${esc(mountMeta)}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Ego-Motion Confidence</div>
          <div class="diag-val num">${diag.ego_motion_confidence != null ? Math.round(diag.ego_motion_confidence * 100) + "%" : "—"}</div>
          <div class="diag-sub">${esc(diag.ego_speed_kmh != null ? `Host speed ~${diag.ego_speed_kmh} km/h` : `Odometry: ${diag.ego_motion || "static"}`)}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Depth Estimation Confidence</div>
          <div class="diag-val num">${diag.depth_confidence != null ? Math.round(diag.depth_confidence * 100) + "%" : "—"}</div>
          <div class="diag-sub">Baseline uncertainty ${diag.baseline_uncertainty_m != null ? `&plusmn;${Number(diag.baseline_uncertainty_m).toFixed(2)} m` : "not measured"}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Camera Stability</div>
          <div class="diag-val">${esc(diag.camera_stability || "Camera stability not reported")}</div>
          <div class="diag-sub">${diag.vfr_detected == null ? "Frame timing not reported" : diag.vfr_detected ? "VFR timestamp compensation" : "No VFR timing flagged"}</div>
        </div>
        <div class="diag-card" ${limitText ? `title="${esc(limitText)}"` : ""}>
          <div class="diag-lbl">Ground-Plane Validity</div>
          <div class="diag-val">${esc(diag.ground_plane_validity || "Not measured / not reported")}</div>
          <div class="diag-sub">${diag.valid_tracks ?? rep.vehicles_analyzed ?? 0} valid road-user tracks${limitText ? ` — ${esc(limitText)}` : ""}</div>
        </div>
      </div>
    </div>

    <div class="ssm-grid">
      <div class="ssm-card">
        <div class="ssm-lbl">Max DRAC</div>
        <div class="ssm-val" style="color:${(evt.max_drac_ms2 || 0) >= 3.35 ? "var(--high)" : "var(--ink)"}">${evt.max_drac_ms2 != null ? evt.max_drac_ms2 + " m/s²" : "—"}</div>
        <div class="ssm-sub">Emergency &gt; 3.35 m/s²</div>
      </div>
      <div class="ssm-card">
        <div class="ssm-lbl">Min MTTC</div>
        <div class="ssm-val">${evt.min_mttc_s != null ? evt.min_mttc_s + " s" : "—"}</div>
        <div class="ssm-sub">Accel-aware TTC</div>
      </div>
      <div class="ssm-card">
        <div class="ssm-lbl">Min PSD Ratio</div>
        <div class="ssm-val" style="color:${evt.min_psd != null && evt.min_psd < 1.0 ? "var(--high)" : "var(--ink)"}">${evt.min_psd != null ? evt.min_psd : "—"}</div>
        <div class="ssm-sub">&lt; 1.0 insufficient stop</div>
      </div>
      <div class="ssm-card">
        <div class="ssm-lbl">Peak Impact &Delta;V</div>
        <div class="ssm-val">${evt.peak_delta_v_kmh != null ? evt.peak_delta_v_kmh + " km/h" : "—"}</div>
        <div class="ssm-sub">Mass-weighted impulse</div>
      </div>
      <div class="ssm-card">
        <div class="ssm-lbl">VRU Conflicts</div>
        <div class="ssm-val">${evt.vru_events ?? 0}</div>
        <div class="ssm-sub">Pedestrians / bikes / moto</div>
      </div>
      <div class="ssm-card">
        <div class="ssm-lbl">EVT Crash Tail</div>
        <div class="ssm-val">${tailRate}</div>
        <div class="ssm-sub">GPD crash prob: ${crashProbPct}</div>
      </div>
    </div>

    ${extrapValid ? "" : `
      <div class="evt-note caution" style="margin-bottom:0">
        <div>
          <b>No crash-tail estimate:</b> ${esc(evt.evt_warning || "not enough data")} (${gpdSamples} independent time-to-collision exceedances).
        </div>
        ${pill("medium", "Not estimable")}
      </div>`}`;

  const diagSsmDisclosure = disclosurePanel({
    id: "upload-diag-disclosure",
    title: "Calibration, SSM Tail Metrics & Uncertainty Diagnostics",
    subtitle: "Homography confidence, ego-motion stability, DRAC, MTTC, PSD, ΔV & EVT crash-tail screening.",
    badge: `${diag.calibration_status || "Calibration not reported"}${evt.max_drac_ms2 != null ? ` · Max DRAC ${evt.max_drac_ms2}` : ""}`,
    open: false,
    bodyHtml: diagSsmBodyHtml,
  });

  const tlCount = (rep.timeline || []).length;
  const bevTrackCount = (rep.bev_map?.tracks || []).length;
  const chartsDisclosure = disclosurePanel({
    id: "upload-charts-disclosure",
    title: "Synchronized Risk Timeline & BEV Spatial Map",
    subtitle: "Click any spike or spatial conflict pin to seek annotated video playback.",
    badge: `${tlCount} time bin${tlCount === 1 ? "" : "s"} · ${bevTrackCount} path${bevTrackCount === 1 ? "" : "s"}`,
    open: false,
    bodyHtml: `
      <div class="grid c2" style="margin-bottom:0">
        <div class="panel" style="padding:18px 20px;background:var(--surface-2);box-shadow:none">
          ${sectionHead("Synchronized Risk & TTC Timeline", "Click any point on the curve to jump video playback")}
          <div id="upload-timeline-chart" class="chart" style="height:220px"></div>
        </div>
        <div class="panel" style="padding:18px 20px;background:var(--surface-2);box-shadow:none">
          ${sectionHead("Bird's-Eye-View (BEV) Spatial Paths", "Projected metric trajectories (m) & conflict locations")}
          <div id="upload-bev-chart" class="chart" style="height:220px"></div>
        </div>
      </div>`,
  });

  const telemUsers = rep.traffic_analytics?.volume_and_mix?.total_road_users ?? rep.vehicles_analyzed ?? 0;
  const telemetryDisclosure = disclosurePanel({
    id: "upload-telemetry-disclosure",
    title: "Traffic Engineering Telemetry & Virtual Tripwire Gates",
    subtitle: "Corridor volume, V50/V85 speeds, car-following headways, O-D turning counts & compliance violations.",
    badge: `${telemUsers} road user${telemUsers === 1 ? "" : "s"}`,
    open: false,
    bodyHtml: `
      <section class="telem-section" id="traffic-telemetry-section" style="margin-bottom:0">
        <div class="telem-toolbar">
          <div>
            <span style="font-family:var(--font);font-size:10.5px;font-weight:700;color:var(--accent-text);text-transform:uppercase;letter-spacing:0.06em">Corridor Analytics</span>
            <h3 style="margin:2px 0 2px;font-size:17px;font-weight:700;color:var(--ink)">Traffic Engineering Telemetry</h3>
            <p class="sec-find">Corridor volume, V50/V85 speeds, car-following headways, tripwire turning counts, exposure rates &amp; behavioral compliance.</p>
          </div>
          <div class="telem-ctl">
            <label>Speed Limit (km/h)<input type="number" id="report-speed-limit" class="telem-input" value="${initSpeedLimit}" min="10" max="150" step="5"></label>
            <button type="button" class="btn btn-ghost btn-sm" id="edit-gates-btn">Draw / Edit Gates</button>
            <button type="button" class="btn btn-cyan btn-sm" id="reanalyze-analytics-btn">Recalculate Tripwires &amp; Speeds</button>
          </div>
        </div>
        <div id="reanalyze-status" class="caption" style="margin:0 0 10px;display:none"></div>
        <div id="traffic-telemetry-body"></div>
      </section>`,
  });

  const compareDisclosure = otherCompleted.length
    ? disclosurePanel({
        id: "upload-compare-disclosure",
        title: "Before / After Video Audit Comparison",
        subtitle: "Compare this footage against any previously analyzed clip.",
        badge: `${otherCompleted.length} baseline clip${otherCompleted.length === 1 ? "" : "s"}`,
        open: false,
        bodyHtml: `
          <div class="compare-bar" style="margin-bottom:0">
            <div>
              <div style="font-size:13.5px;font-weight:700;color:var(--ink)">Select Baseline Video Audit</div>
              <div style="font-size:12px;color:var(--muted)">Compute delta in peak risk, conflicts, max DRAC &amp; EVT tail rate</div>
            </div>
            <div class="select-wrap" style="min-width:250px">
              <select id="compare-job-select" aria-label="Compare against previous audit">
                <option value="">Select baseline video…</option>
                ${compareOpts}
              </select>
            </div>
            <div class="compare-deltas" id="compare-deltas" style="display:none"></div>
          </div>`,
      })
    : "";

  const eventsDisclosure = (rep.events || []).length
    ? disclosurePanel({
        id: "upload-events-disclosure",
        title: "Detected Conflict Events (Full SSM Table)",
        subtitle: "Click any row to seek video to the incident — full TTC, MTTC, DRAC, PSD, ΔV & confidence breakdown.",
        badge: `${(rep.events || []).length} event${(rep.events || []).length === 1 ? "" : "s"}`,
        open: false,
        bodyHtml: `
          <div class="sec-head" style="margin-bottom:14px">
            <div class="filter-pills" id="upload-sev-filter" role="group" aria-label="Filter detected conflicts by severity">
              <button type="button" class="fpill on" data-lvl="all" aria-pressed="true">All (${(rep.events || []).length})</button>
              <button type="button" class="fpill" data-lvl="high" aria-pressed="false">High</button>
              <button type="button" class="fpill" data-lvl="medium" aria-pressed="false">Medium</button>
            </div>
            ${searchInput("Search events…")}
          </div>
          <div class="table-wrap"><table class="data" id="upload-events-table" aria-label="Detected real-video conflict events">
            <thead>
              <tr>
                <th>Peak Risk</th><th>Level</th><th>Road Users</th><th>Type</th>
                <th class="num">Time</th><th class="num" title="Minimum TTC reached across the entire conflict window">Event Window Min TTC</th>
                <th class="num" title="Instantaneous frame TTC at peak risk moment">Instantaneous Frame TTC</th>
                <th class="num">MTTC</th>
                <th class="num">DRAC</th><th class="num">PSD</th><th class="num">&Delta;V</th>
                <th class="num">Gap</th>
                <th class="num" title="Measurement confidence and localization uncertainty (±m)">Confidence / Uncertainty</th>
                <th>SHAP Explanation</th>
              </tr>
            </thead>
            <tbody>${eventsRows}</tbody>
          </table></div>`,
      })
    : "";

  reportContainer.innerHTML = `
    <div class="panel pad-lg" style="margin-bottom:20px">
      <div class="print-header" style="display:none">
        <div style="display:flex;justify-content:space-between;align-items:flex-end;border-bottom:2px solid #111;padding-bottom:12px;margin-bottom:16px">
          <div>
            <h1 style="font-size:18pt;margin:0;color:#000;font-weight:800">TRAFFIC CONFLICT SAFETY AUDIT REPORT</h1>
            <p style="font-size:10pt;margin:3px 0 0;color:#444">Traffic Conflict AI Surrogate Safety Platform</p>
          </div>
          <div style="text-align:right">
            <p style="font-size:9pt;margin:0;color:#444">Inspection ID: <b>${esc(rep.job_id)}</b></p>
            <p style="font-size:8.5pt;margin:2px 0 0;color:#666">Generated: ${new Date().toLocaleString()}</p>
          </div>
        </div>
      </div>

      <div class="sec-head" style="margin-bottom:16px">
        <div class="sec-head-copy">
          <span style="font-family:var(--font);font-size:11px;font-weight:700;color:var(--accent-text);text-transform:uppercase;letter-spacing:0.08em">Completed Safety Audit</span>
          <h2 style="margin:4px 0 2px;font-size:22px;font-weight:700;color:var(--ink)">${esc(cleanDisplayName(rep.video_filename))}</h2>
          <p class="sec-find">
            ${rep.vehicles_analyzed} road users tracked across ${rep.video_duration_s} s | Detector: <code>${esc(rep.detector || "not reported")}</code> |
            ${rep.camera === "moving"
              ? `Moving camera (ego ${rep.ego_speed_kmh != null ? "~" + rep.ego_speed_kmh + " km/h" : "speed unknown"})`
              : "Fixed camera view"}${telText}
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          ${pill(levelCls, rep.overall_rating)}
          <button type="button" class="btn btn-primary btn-sm" id="load-studio-dashboard-btn" title="Load this analyzed video into the main Studio Dashboard (Overview, Events, Hotspots, What-If, Compare, Evidence)">
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 13h7V4H4v9Zm0 7h7v-5H4v5Zm9 0h7V11h-7v9Zm0-16v5h7V4h-7Z"/></svg>
            Load into Studio Dashboard
          </button>
          <button type="button" class="btn btn-secondary btn-sm" id="print-report-btn">Print / PDF</button>
          <button type="button" class="btn btn-secondary btn-sm" id="export-md-btn">Export Markdown</button>
          <button type="button" class="btn btn-secondary btn-sm" id="export-json-btn">Export JSON</button>
        </div>
      </div>

      ${clsChips ? `<div class="class-pills">${clsChips}</div>` : ""}

      ${(rep.warnings || []).length ? `
        <div role="note" style="margin-bottom:16px;padding:12px 16px;border-radius:14px;background:var(--medium-soft);border:1px solid var(--medium-border);font-size:13px;color:var(--ink-2)">
          <b style="color:var(--medium-ink)">Telemetry Notes &amp; Caveats</b>
          <ul style="margin:4px 0 0;padding-left:18px">${rep.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
        </div>` : ""}

      ${kpis(kpiItems, 0)}

      <div class="grid c2" style="align-items:start;margin-bottom:0">
        <div>
          ${sectionHead("AI Annotated HD Video", "Click any event row, violation row, or timeline spike to jump directly to the incident")}
          <div class="video-frame-wrap">
            <video id="annotated-player" ${token() ? "" : `src="${esc(rep.annotated_video_url)}?t=${Date.now()}"`} controls autoplay loop muted playsinline preload="auto" style="width:100%;max-height:440px;display:block">
              ${token() ? "" : `<source src="${esc(rep.annotated_video_url)}?t=${Date.now()}" type="video/mp4">`}
            </video>
          </div>
          <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
            <div style="display:flex;gap:8px;flex-wrap:wrap">
              <a id="annotated-download" ${token() ? "" : `href="${esc(rep.annotated_video_url)}"`} download="annotated_${esc(rep.job_id)}.mp4" class="btn btn-secondary btn-sm">
                <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                Download Annotated MP4
              </a>
              <button type="button" class="btn btn-ghost btn-sm" id="load-active-calib-btn">Calibrate Frame</button>
            </div>
            <span class="num" style="font-size:12px;color:var(--muted)">H.264 FastStart | ${rep.fps ? Math.round(rep.fps) : "—"} FPS HUD</span>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px">
          <div>
            ${sectionHead("Primary Risk Drivers (TreeSHAP)", "Features pushing surrogate conflict score upward")}
            <div class="shap-bar-list">
              ${factorBars || `<div class="shap-item" style="color:var(--muted);font-size:13px">${esc(unassessed || "No assessed moment exceeded the alert threshold.")}</div>`}
            </div>
          </div>

          <div class="shap-item" style="border-color:#F3CFAF;background:var(--accent-soft)">
            <div style="font-size:13px;font-weight:700;color:var(--accent-text);margin-bottom:8px">Counterfactual Mitigation (Riskiest Event)</div>
            ${(rep.interventions || []).length
              ? `<div style="display:grid;gap:6px">${rep.interventions.map((c) => `
                  <div style="padding:8px 11px;border-radius:10px;background:var(--surface)">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12.5px">
                      <span><b>${esc(c.intervention)}</b> <span style="color:var(--muted)">(${esc(c.vehicle)})</span></span>
                      <span class="num" style="color:var(--good-ink);font-weight:700">${c.risk_before}% &rarr; ${c.risk_after}% (-${c.reduction_pct}%)</span>
                    </div>
                    ${c.secondary_risk_created ? `
                      <div class="cf-warn">
                        <span>Warning: Intervention creates secondary conflict risk</span>
                        <span class="num">${c.max_secondary_risk != null ? `Max adjacent risk ${esc(c.max_secondary_risk)}%` : ">= 30%"}</span>
                      </div>` : ""}
                  </div>`).join("")}</div>`
              : `<p style="margin:0;font-size:12.5px;color:var(--muted)">No critical interaction required intervention simulation.</p>`}
          </div>
        </div>
      </div>
    </div>

    ${diagSsmDisclosure}
    ${chartsDisclosure}
    ${telemetryDisclosure}
    ${compareDisclosure}
    ${eventsDisclosure}
  `;

  const vid = reportContainer.querySelector("#annotated-player");
  upgradeAllControls(reportContainer);

  const seekAndPlay = (tSec) => {
    if (!vid) return;
    const target = Math.max(0, Number(tSec) - 1.2);
    vid.currentTime = target;
    vid.play?.().catch(() => {});
    vid.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  };

  if (vid) {
    vid.load?.();
    vid.play?.().catch(() => {});
  }

  reportContainer.querySelector("#load-active-calib-btn")?.addEventListener("click", () => {
    calibrator.openCalibFromReport("road", rep.annotated_video_url, rep.events?.[0]?.time_s || 1.0);
  });
  reportContainer.querySelector("#edit-gates-btn")?.addEventListener("click", () => {
    calibrator.openCalibFromReport("tripwire", rep.annotated_video_url, rep.events?.[0]?.time_s || 1.0);
  });

  // Render Section 4B Traffic Telemetry body inside its disclosure
  const telemetryBody = reportContainer.querySelector("#traffic-telemetry-body");
  renderTrafficTelemetryBody(telemetryBody, rep.traffic_analytics, seekAndPlay);

  const reanalyzeBtn = reportContainer.querySelector("#reanalyze-analytics-btn");
  const reanalyzeStatus = reportContainer.querySelector("#reanalyze-status");
  const reportSpeedInput = reportContainer.querySelector("#report-speed-limit");

  reanalyzeBtn?.addEventListener("click", async () => {
    const spdLimit = Math.max(10, parseFloat(reportSpeedInput?.value) || 50);
    let calibObj = null;
    const cState = calibrator.calibState;
    const rawJson = calibrator.getJsonCalibrationText();
    if (cState.roadPts.length === 4 && (cState.tripwiresPx.length || cState.zonePts.length >= 3 || !rawJson)) {
      calibObj = await calibrator.buildCalibPayloadFromVisual();
    } else if (rawJson) {
      try { calibObj = JSON.parse(rawJson); } catch { calibObj = null; }
    }
    const tripwires = Array.isArray(calibObj?.tripwires) ? calibObj.tripwires : [];
    const zoneWorld = calibObj?.zone_world ?? rep.bev_map?.zone ?? null;

    setButtonBusy(reanalyzeBtn, true, "Recalculating…");
    if (reanalyzeStatus) reanalyzeStatus.style.display = "none";
    try {
      const data = await apiRequest("/api/reanalyze-analytics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: rep.job_id,
          tripwires,
          zone_world: zoneWorld,
          speed_limit_kmh: spdLimit,
        }),
      });
      const updatedTa = data.traffic_analytics || data.report?.traffic_analytics || data;
      rep.traffic_analytics = updatedTa;
      onReportMutated?.(rep);
      renderTrafficTelemetryBody(telemetryBody, updatedTa, seekAndPlay);
      if (reanalyzeStatus) {
        reanalyzeStatus.style.display = "block";
        reanalyzeStatus.style.color = "var(--good-ink)";
        reanalyzeStatus.textContent = `Updated telemetry in place (${tripwires.length ? `${tripwires.length} virtual gate(s)` : "auto-quadrant"}, limit ${spdLimit} km/h).`;
      }
      showToast("Recalculated virtual tripwires & corridor speeds.", "good");
    } catch (err) {
      if (reanalyzeStatus) {
        reanalyzeStatus.style.display = "block";
        reanalyzeStatus.style.color = "var(--high)";
        reanalyzeStatus.textContent = `Could not recalculate telemetry: ${err.message}`;
      }
      showToast(err.message, "error");
    } finally {
      setButtonBusy(reanalyzeBtn, false);
    }
  });

  // Mount Synchronized Timeline & BEV charts when chartsDisclosure opens (or immediately if open)
  let chartsMounted = false;
  const mountTimelineAndBev = () => {
    if (chartsMounted) return;
    const disc = reportContainer.querySelector("#upload-charts-disclosure");
    if (disc && !disc.open) return;
    chartsMounted = true;

    const tlEl = reportContainer.querySelector("#upload-timeline-chart");
    const tl = rep.timeline || [];
    if (tlEl && tl.length) {
      const tlChart = render(tlEl, {
        grid: { left: 44, right: 44, top: 44, bottom: 26 },
        legend: { show: true, top: 0, left: "center", itemWidth: 10, itemHeight: 10, textStyle: { color: C.ink2, fontSize: 11.5, fontFamily: chartFont } },
        tooltip: {
          trigger: "axis", backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1,
          textStyle: { color: C.ink, fontSize: 12, fontFamily: chartFont },
        },
        xAxis: { type: "category", data: tl.map((d) => `${d.t}s`), axisLabel: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLine: { lineStyle: { color: C.line } } },
        yAxis: [
          { type: "value", name: "Risk %", min: 0, max: 100, nameGap: 12, nameTextStyle: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLabel: { color: C.muted, fontSize: 11, fontFamily: chartFont }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } } },
          { type: "value", name: "TTC (s)", min: 0, max: 6, nameGap: 12, nameTextStyle: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLabel: { color: C.muted, fontSize: 11, fontFamily: chartFont }, splitLine: { show: false } },
        ],
        series: [
          { name: "Peak Risk %", type: "bar", data: tl.map((d) => d.risk), barMaxWidth: 18, itemStyle: { color: C.accent, borderRadius: [4, 4, 0, 0] } },
          { name: "Min TTC (s)", type: "line", yAxisIndex: 1, data: tl.map((d) => (d.min_ttc == null ? null : Math.min(d.min_ttc, 6))), smooth: true, showSymbol: false, lineStyle: { color: C.high, width: 2 }, itemStyle: { color: C.high } },
        ],
      }, 220, "Synchronized video risk and min TTC timeline");
      tlChart?.on("click", (params) => {
        const pt = tl[params.dataIndex];
        if (pt) seekAndPlay(pt.t);
      });
    } else if (tlEl) {
      tlEl.innerHTML = `<p class="caption">No pairwise interaction timeline recorded for this clip.</p>`;
    }

    const bevEl = reportContainer.querySelector("#upload-bev-chart");
    const bev = rep.bev_map || { tracks: [], pins: [] };
    if (bevEl && (bev.tracks?.length || bev.pins?.length)) {
      const series = [];
      (bev.tracks || []).forEach((tr) => {
        const isDanger = tr.peak_risk >= 60;
        const color = tr.is_ego ? C.accent : isDanger ? C.high : tr.peak_risk >= 30 ? C.medium : "#8C8074";
        series.push({
          name: tr.label, type: "line", data: tr.points, showSymbol: false,
          lineStyle: { color, width: tr.is_ego || isDanger ? 2.5 : 1.4, type: tr.is_ego ? "dashed" : "solid", opacity: tr.is_ego || isDanger ? 1 : 0.65 },
          itemStyle: { color },
          z: tr.is_ego || isDanger ? 3 : 1,
        });
      });
      if (bev.pins?.length) {
        series.push({
          name: "Conflicts", type: "scatter",
          data: bev.pins.map((p) => ({ value: [p.x, p.y], meta: p })),
          symbol: "diamond", symbolSize: 13,
          itemStyle: { color: C.high, borderColor: "#FFFFFF", borderWidth: 1.5 },
          z: 5,
        });
      }
      const bevChart = render(bevEl, {
        grid: { left: 44, right: 20, top: 32, bottom: 42 },
        tooltip: {
          trigger: "item", backgroundColor: "#FFFFFF", borderColor: "#E8DDD1", borderWidth: 1,
          textStyle: { color: C.ink, fontSize: 12, fontFamily: chartFont },
          formatter: (p) => (p.data?.meta
            ? `<b>${esc(p.data.meta.type)}</b> (${p.data.meta.risk}%)<br>${esc(p.data.meta.label)} at ${p.data.meta.t} s`
            : `${esc(p.seriesName)} (${p.value?.[0]} m, ${p.value?.[1]} m)`),
        },
        xAxis: { type: "value", name: "x (m)", nameLocation: "middle", nameGap: 24, scale: true, nameTextStyle: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLabel: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLine: { lineStyle: { color: C.line } }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } } },
        yAxis: { type: "value", name: "y (m)", scale: true, nameTextStyle: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLabel: { color: C.muted, fontSize: 11, fontFamily: chartFont }, axisLine: { show: false }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } } },
        series,
      }, 220, "Bird's-eye-view ground trajectory and conflict pin map");
      bevChart?.on("click", (params) => {
        const tVal = params.data?.meta?.t;
        if (tVal != null) seekAndPlay(tVal);
      });
    } else if (bevEl) {
      bevEl.innerHTML = `<p class="caption">No spatial tracks projected into metric ground space.</p>`;
    }
  };
  reportContainer.querySelector("#upload-charts-disclosure")?.addEventListener("toggle", (e) => {
    if (e.currentTarget.open) mountTimelineAndBev();
  });

  // Before/After Audit Comparator
  const cmpSel = reportContainer.querySelector("#compare-job-select");
  const cmpOut = reportContainer.querySelector("#compare-deltas");
  cmpSel?.addEventListener("change", async () => {
    const baseId = cmpSel.value;
    if (!baseId || !cmpOut) {
      if (cmpOut) cmpOut.style.display = "none";
      return;
    }
    try {
      const b = await apiRequest(`/api/report?job_id=${encodeURIComponent(baseId)}`);
      const bScore = b.surrogate_conflict_score ?? b.accident_probability ?? null;
      const comparable = peakConflictScore != null && bScore != null;
      const dRisk = comparable ? +(peakConflictScore - bScore).toFixed(1) : null;
      const dConf = comparable ? (rep.total_conflicts ?? 0) - (b.total_conflicts ?? 0) : null;
      const delta = (now, then, digits) => (now == null || then == null ? null : +(now - then).toFixed(digits));
      const dDrac = delta(evt.max_drac_ms2, b.evt_metrics?.max_drac_ms2, 2);
      const dEvt = delta(evt.severe_tail_rate_per_hr, b.evt_metrics?.severe_tail_rate_per_hr, 1);
      const fmtDelta = (val, unit = "") => {
        if (val == null || !comparable) return "not evaluated";
        const sign = val > 0 ? "+" : "";
        const cls = val < 0 ? "var(--good-ink)" : val > 0 ? "var(--high)" : "var(--muted)";
        return `<span style="color:${cls}">${sign}${val}${unit}</span>`;
      };
      cmpOut.innerHTML = `
        <div class="cdelta"><div class="cdelta-lbl">Peak Risk &Delta;</div><div class="cdelta-val">${fmtDelta(dRisk, "%")}</div></div>
        <div class="cdelta"><div class="cdelta-lbl">Conflicts &Delta;</div><div class="cdelta-val">${fmtDelta(dConf)}</div></div>
        <div class="cdelta"><div class="cdelta-lbl">Max DRAC &Delta;</div><div class="cdelta-val">${fmtDelta(dDrac, " m/s²")}</div></div>
        <div class="cdelta"><div class="cdelta-lbl">EVT Severe/hr &Delta;</div><div class="cdelta-val">${fmtDelta(dEvt)}</div></div>
      `;
      cmpOut.style.display = "grid";
    } catch (err) {
      cmpOut.style.display = "none";
      showToast(err.message || "Could not load comparison baseline report.", "error");
    }
  });

  const tbl = reportContainer.querySelector("#upload-events-table");
  if (tbl) {
    const searchBox = reportContainer.querySelector('input[type="search"]');
    enhanceTable(tbl, { search: searchBox });
    tbl.tBodies[0]?.querySelectorAll("tr[data-seek]").forEach((tr) => {
      tr.addEventListener("click", () => seekAndPlay(tr.dataset.seek));
    });
    reportContainer.querySelectorAll("#upload-sev-filter .fpill").forEach((btn) => {
      btn.addEventListener("click", () => {
        reportContainer.querySelectorAll("#upload-sev-filter .fpill").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("on", on);
          b.setAttribute("aria-pressed", String(on));
        });
        const lvl = btn.dataset.lvl;
        tbl.tBodies[0].querySelectorAll("tr").forEach((tr) => {
          tr.dataset.filtered = lvl === "all" || tr.dataset.level === lvl ? "" : "1";
        });
        if (searchBox) searchBox.dispatchEvent(new Event("input"));
      });
    });
  }

  reportContainer.querySelector("#load-studio-dashboard-btn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    setButtonBusy(btn, true, "Loading Studio…");
    try {
      await loadVideoIntoStudio(rep);
      location.hash = "#/overview";
    } catch (err) {
      setButtonBusy(btn, false);
      showError?.("Could not load report into Studio Dashboard: " + err.message);
    }
  });

  if (token()) {
    mediaUrl(rep.annotated_video_url).then((url) => {
      const player = reportContainer.querySelector("#annotated-player");
      const link = reportContainer.querySelector("#annotated-download");
      if (player) player.src = url;
      if (link) link.href = url;
    }).catch(() => showToast("Could not load the annotated video.", "error"));
  }

  reportContainer.querySelector("#print-report-btn")?.addEventListener("click", () => window.print());
  reportContainer.querySelector("#export-md-btn")?.addEventListener("click", () => {
    openExport(`/api/export-report?job_id=${encodeURIComponent(rep.job_id)}&format=markdown`, `report_${rep.job_id}.md`);
  });
  reportContainer.querySelector("#export-json-btn")?.addEventListener("click", () => {
    openExport(`/api/export-report?job_id=${encodeURIComponent(rep.job_id)}&format=json`, `report_${rep.job_id}.json`);
  });
}
