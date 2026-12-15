// Shared state & Unified Studio Data Architecture.
// Supports both the held-out SUMO Test Split Baseline and any analyzed Real Video Audit
// loaded into the Studio Dashboard (via /api/videos/{job_id}/studio or 1:1 client-side transformer).

const TTC_DANGER = 1.5;
const LEVEL_CUTS = { medium: 30, high: 60 };
const DEFAULT_CELL = 10;

const TYPE_NAMES = {
  crossing: "Crossing",
  head_on: "Head-on",
  rear_end: "Rear-end",
  unsafe_lane_merge: "Unsafe lane merge",
  vru_crossing: "VRU Crossing",
  vru_side_conflict: "VRU Side Conflict",
  vru_right_hook: "VRU Right Hook",
  vru_merge: "VRU Merge",
  vru_rear_end: "VRU Rear-end",
  vru_head_on: "VRU Head-on",
};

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

const INTERVENTION_NAMES = {
  slow_down: "Slow down 20%",
  delay: "Delay 1 s",
  "Slow down by 20% from 2 s before": "Slow down 20%",
  "Arrive 1 s later (yield)": "Delay 1 s",
};

export const state = {
  data: null,
  dashboard: null,
  baselineDashboard: null,
  activeVideoReport: null,
  sceneId: null,
  listeners: new Set(),
};

function _notify() {
  state.listeners.forEach((fn) => fn(state.sceneId, state.data));
}

export async function loadData() {
  const res = await fetch("data/dashboard.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`Could not load dashboard.json (${res.status})`);
  const baseline = await res.json();
  if (!baseline.data_source) {
    baseline.data_source = {
      source_type: "real_video_workspace",
      label: "NO REAL VIDEO LOADED — Analyze or Select Real Footage",
    };
  }
  state.baselineDashboard = baseline;
  state.data = baseline;
  state.dashboard = baseline;
  state.activeVideoReport = null;
  const scList = state.data.scenes || [];
  const withEvents = scList.find((s) => s.events > 0) || scList[0];
  state.sceneId = withEvents ? withEvents.id : null;

  // Real-Video-First: immediately promote the newest analyzed real video if API has completed jobs
  try {
    const vidRes = await fetch("/api/videos", { cache: "no-store" });
    if (vidRes.ok) {
      const payload = await vidRes.json();
      const completed = (payload.videos || []).filter((v) => (!v.status || v.status === "completed") && v.job_id);
      if (completed.length > 0) {
        await loadVideoIntoStudio(completed[0].job_id);
        return state.data;
      }
    }
  } catch (err) {
    console.warn("Could not load the latest analysis", err);    // static mode has no API
  }
  return state.data;
}

export function resetToSimulationBaseline() {
  if (!state.baselineDashboard) return null;
  state.data = state.baselineDashboard;
  state.dashboard = state.baselineDashboard;
  state.activeVideoReport = null;
  const scList = state.data.scenes || [];
  const withEvents = scList.find((s) => s.events > 0) || scList[0];
  state.sceneId = withEvents ? withEvents.id : null;
  _notify();
  return state.data;
}

export function setStudioDashboard(studioData, rawReport = null) {
  if (!studioData) return null;
  state.data = studioData;
  state.dashboard = studioData;
  state.activeVideoReport = rawReport || studioData.raw_report || null;
  const scList = studioData.scenes || [];
  state.sceneId = scList[0] ? scList[0].id : null;
  _notify();
  return state.data;
}

export async function loadVideoIntoStudio(jobIdOrReport) {
  let reportObj = typeof jobIdOrReport === "object" && jobIdOrReport !== null ? jobIdOrReport : null;
  const jobId = reportObj ? reportObj.job_id : String(jobIdOrReport || "").trim();
  if (!jobId && !reportObj) throw new Error("Missing video job ID or report payload.");

  // 1. Try server endpoint `/api/videos/{job_id}/studio` first (if wired by API server)
  if (jobId) {
    try {
      const res = await fetch(`/api/videos/${encodeURIComponent(jobId)}/studio`, { cache: "no-store" });
      if (res.ok) {
        const studioPayload = await res.json();
        if (studioPayload && studioPayload.scenes && studioPayload.overview) {
          if (!reportObj && studioPayload.raw_report) reportObj = studioPayload.raw_report;
          return setStudioDashboard(studioPayload, reportObj);
        }
      }
    } catch {
      /* fallback to client-side transformer */
    }
  }

  // 2. Fetch report.json if only jobId was provided
  if (!reportObj && jobId) {
    const repRes = await fetch(`/api/report?job_id=${encodeURIComponent(jobId)}`, { cache: "no-store" });
    const repJson = await repRes.json();
    if (!repRes.ok) throw new Error(repJson.error || `Could not fetch report for ${jobId}`);
    reportObj = repJson;
  }

  // 3. Transform 1:1 on the client matching studio_bridge.py
  const studioPayload = convertVideoReportToStudioDashboard(reportObj, state.baselineDashboard);
  return setStudioDashboard(studioPayload, reportObj);
}

// ---------- 1:1 Client-Side Studio Bridge Transformer ----------
function _rnd(x, dp = 2) {
  if (x === null || x === undefined) return null;
  const v = Number(x);
  if (!Number.isFinite(v)) return null;
  const f = 10 ** dp;
  return Math.round(v * f) / f;
}

function _fmtTime(seconds) {
  if (seconds == null || !Number.isFinite(Number(seconds))) return "—";
  const tot = Math.max(0, Math.round(Number(seconds)));
  const m = Math.floor(tot / 60);
  const s = tot % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function _cleanDisplayName(s) {
  let out = String(s || "").trim();
  if (/^annotated_conflict_video_\d+_[0-9a-f]+\./i.test(out)) {
    return out.replace(/^annotated_conflict_video_\d+_([0-9a-f]+)\./i, "Recorded Conflict ($1).");
  }
  return out.replace(/^(?:annotated_conflict_|annotated_)?video_\d+_[0-9a-f]+_/i, "").trim() || String(s || "Video Audit");
}

function _hist(values, start, end, size) {
  const clean = (values || []).map(Number).filter((v) => Number.isFinite(v));
  const buckets = [];
  for (let x0 = start; x0 < end; x0 = +(x0 + size).toFixed(4)) {
    const x1 = +(x0 + size).toFixed(4);
    const isLast = x1 >= end;
    const c = clean.filter((v) => (isLast ? v >= x0 && v <= x1 : v >= x0 && v < x1)).length;
    buckets.push({ x0: _rnd(x0, 3), x1: _rnd(x1, 3), c });
  }
  return buckets;
}

function _normalizeConflictType(rawType) {
  const s = String(rawType || "Conflict").trim();
  const key = s.toLowerCase().replace(/[-\s]+/g, "_");
  if (TYPE_NAMES[key]) return TYPE_NAMES[key];
  if (key.includes("head")) return "Head-on";
  if (key.includes("rear")) return "Rear-end";
  if (key.includes("merge") || key.includes("lane")) return "Unsafe lane merge";
  if (key.includes("cross")) return "Crossing";
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function measuredConfidence(value) {
  const n = _rnd(value, 2);
  return n != null && n > 0 && n <= 1 ? n : null;
}

export function computeCalibrationDiagnostics(report) {
  if (!report || typeof report !== "object") return null;
  if (report.calibration_diagnostics?.diagnostics_schema_version === 2) {
    return report.calibration_diagnostics;
  }
  const autoCalib = Boolean(report.auto_calibrated);
  const modeRaw = String(report.calibration_mode || "").trim().toLowerCase();
  const statusRaw = String(report.calibration_status || "").trim();
  const hasManualCalib = ["manual_4pt_homography", "manual_homography"].includes(modeRaw) || /manual/i.test(statusRaw);

  let calibStatus, calibMode;
  if (hasManualCalib) {
    calibStatus = statusRaw || "Manual Homography (quality unverified)";
    calibMode = "manual_4pt_homography";
  } else if (autoCalib) {
    calibStatus = statusRaw || "Automatic Calibration (quality unverified)";
    calibMode = "auto_vp_pinhole";
  } else if (modeRaw === "default_perspective") {
    calibStatus = "Assumed road perspective (not calibrated)";
    calibMode = modeRaw;
  } else {
    calibStatus = statusRaw || "Calibration not reported";
    calibMode = modeRaw || "unknown";
  }

  const cameraMode = String(report.camera || "unknown").toLowerCase();
  const egoMotion = String(report.ego_motion || "unknown").toLowerCase();
  const egoSpeed = _rnd(report.ego_speed_kmh, 1);
  const isVfr = report.vfr == null ? null : Boolean(report.vfr);

  let camStability;
  if (cameraMode === "static" || egoMotion === "none" || egoMotion === "static") {
    camStability = "Static camera reported; stability score not reported";
  } else if (egoMotion === "visual_odometry") {
    camStability = egoSpeed != null
      ? `Moving Host Compensated (~${egoSpeed} km/h Optical Odometry)`
      : "Moving Camera (Visual Odometry Active)";
  } else if (cameraMode !== "unknown" || egoMotion !== "unknown") {
    camStability = "Moving Camera (Uncompensated Residual Ego Motion)";
  } else {
    camStability = "Camera stability not reported";
  }

  const bevTracks = report.bev_map?.tracks || [];
  const validTracks = Number(report.vehicles_analyzed ?? bevTracks.filter((t) => !t.is_ego).length);
  const egoConf = measuredConfidence(report.ego_motion_confidence);
  const depthConf = measuredConfidence(report.depth_confidence);
  const rawUncertainty = _rnd(report.baseline_uncertainty_m, 2);
  const baseUncM = rawUncertainty != null && rawUncertainty > 0 ? rawUncertainty : null;
  const groundValidity = String(report.ground_plane_validity || "Not measured / not reported");
  const uncertaintySummary = baseUncM != null
    ? `Baseline localization uncertainty: ±${baseUncM.toFixed(2)} m.`
    : "Baseline localization uncertainty not measured.";

  return {
    diagnostics_schema_version: 2,
    calibration_status: calibStatus,
    calibration_mode: calibMode,
    camera_mode: cameraMode,
    ego_motion: egoMotion,
    ego_speed_kmh: egoSpeed,
    ego_motion_confidence: _rnd(egoConf, 2),
    depth_confidence: _rnd(depthConf, 2),
    camera_stability: String(report.camera_stability || camStability),
    ground_plane_validity: groundValidity,
    baseline_uncertainty_m: baseUncM,
    valid_tracks: validTracks,
    vfr_detected: isVfr,
    uncertainty_summary: uncertaintySummary,
  };
}

export function convertVideoReportToStudioDashboard(report, baselineDashboard = null) {
  const base = baselineDashboard || state.baselineDashboard || {};
  const jobId = String(report.job_id || "real_video_audit");
  const sceneId = jobId;
  const videoFilename = String(report.video_filename || jobId);
  const cleanName = _cleanDisplayName(videoFilename);
  const durationS = Number(report.video_duration_s || 0);
  const reportedFps = Number(report.fps);
  const fps = Number.isFinite(reportedFps) && reportedFps > 0 ? reportedFps : null;
  const vehiclesAnalyzed = Number(report.vehicles_analyzed || 0);
  const detector = report.detector ? String(report.detector) : null;
  const device = report.device ? String(report.device) : null;

  const calibDiag = computeCalibrationDiagnostics(report);
  const baseUncM = Number(calibDiag.baseline_uncertainty_m);

  // Synthesize time-stamped trajectory points from report.bev_map.tracks
  const bevTracks = report.bev_map?.tracks || [];
  const meanSpdKmh = report.traffic_analytics?.speeds_kmh?.mean;
  const defaultSpdMs = meanSpdKmh != null && Number.isFinite(Number(meanSpdKmh))
    ? Math.max(0, Number(meanSpdKmh) / 3.6) : null;
  const dur = Math.max(durationS, 1.0);

  const trajSamples = [];
  const tracksById = new Map();
  bevTracks.forEach((tr) => {
    const tid = tr.id ?? 0;
    const pts = Array.isArray(tr.points) ? tr.points : [];
    const nPts = pts.length;
    if (!nPts) return;
    const list = [];
    pts.forEach((pt, idx) => {
      if (!Array.isArray(pt) || pt.length < 2) return;
      const tEst = nPts > 1 ? _rnd((idx / (nPts - 1)) * dur, 2) : null;
      const xVal = _rnd(pt[0], 2);
      const yVal = _rnd(pt[1], 2);
      if (xVal == null || yVal == null) return;
      let spd = defaultSpdMs;
      if (idx > 0 && nPts > 1 && tEst != null) {
        const dt = Math.max(dur / (nPts - 1), 0.05);
        const dx = xVal - (_rnd(pts[idx - 1][0], 2) ?? 0);
        const dy = yVal - (_rnd(pts[idx - 1][1], 2) ?? 0);
        spd = Math.min(45, Math.hypot(dx, dy) / dt);
      }
      const sample = { t: tEst, track_id: tid, x: xVal, y: yVal, speed: _rnd(spd, 3), cls: tr.cls ? String(tr.cls) : "unknown" };
      trajSamples.push(sample);
      list.push(sample);
    });
    tracksById.set(tid, list);
  });

  // Primary factors fallback map
  const interventionsByEvent = {};
  (report.interventions || []).forEach((iv) => {
    const eid = String(iv.event_id || "");
    (interventionsByEvent[eid] ||= []).push(iv);
  });

  const rawEvents = Array.isArray(report.events) ? report.events : [];
  const studioEvents = rawEvents.map((ev, idx) => {
    const eid = String(ev.event_id || `${jobId}_${idx + 1}`);
    const trackA = ev.track_a ?? 0;
    const trackB = ev.track_b ?? 1;
    const trackALabel = String(ev.track_a_label || (trackA === 0 ? "Host Vehicle" : `#${trackA}`));
    const trackBLabel = String(ev.track_b_label || (trackB === 0 ? "Host Vehicle" : `#${trackB}`));
    const trackACls = String(ev.track_a_cls || (trackA === 0 ? "ego_vehicle" : "car"));
    const trackBCls = String(ev.track_b_cls || (trackB === 0 ? "ego_vehicle" : "car"));

    const tPeak = _rnd(ev.time_s ?? ev.t_peak ?? 0, 2) ?? 0;
    const tStart = _rnd(ev.t_start ?? Math.max(0, tPeak - 0.5), 2) ?? 0;
    const tEnd = _rnd(ev.t_end ?? tPeak + 0.5, 2) ?? tPeak;

    const peakRisk = _rnd(ev.risk_score ?? ev.risk_peak ?? 0, 1) ?? 0;
    const rawLvl = String(ev.risk_level || (peakRisk >= 60 ? "high" : peakRisk >= 30 ? "medium" : "low")).toLowerCase();
    const riskLevel = rawLvl.includes("high") || peakRisk >= 60 ? "high" : rawLvl.includes("med") || peakRisk >= 30 ? "medium" : "low";

    const minTtc = _rnd(ev.min_ttc, 2);
    const instTtc = _rnd(ev.instantaneous_ttc ?? ev.ttc_obb ?? minTtc, 2);
    const ttcObb = _rnd(ev.ttc_obb, 2);
    const mttc = _rnd(ev.mttc, 2);
    const drac = _rnd(ev.drac, 2);
    const psd = _rnd(ev.psd, 2);
    const deltaVKmh = _rnd(ev.delta_v_kmh, 1);
    const minDist = _rnd(ev.distance_m ?? ev.distance, 2);
    const closingKmh = _rnd(ev.closing_speed_kmh, 1);
    const closingMs = _rnd(closingKmh != null ? closingKmh / 3.6 : ev.closing_speed, 3);

    const ctypePretty = _normalizeConflictType(ev.conflict_type);
    const subtype = String(ev.subtype || ctypePretty.toLowerCase().replace(/[-\s]+/g, "_"));
    const kinOverride = Boolean(ev.kinematic_override);
    const vruInvolved = Boolean(ev.vru_involved || ["person", "bicycle", "motorcycle"].includes(trackACls) || ["person", "bicycle", "motorcycle"].includes(trackBCls));
    const reason = String(ev.reason || "No explanation was included in the source report.");

    let xA = _rnd(ev.x_a, 2), yA = _rnd(ev.y_a, 2), xB = _rnd(ev.x_b, 2), yB = _rnd(ev.y_b, 2);
    if (xA == null && tracksById.has(trackA)) {
      const listA = tracksById.get(trackA);
      if (listA.length) { xA = listA[0].x; yA = listA[0].y; }
    }
    if (xB == null && tracksById.has(trackB)) {
      const listB = tracksById.get(trackB);
      if (listB.length) { xB = listB[0].x; yB = listB[0].y; }
    }

    const facDict = (ev.factors && typeof ev.factors === "object" && Object.keys(ev.factors).length)
      ? { ...ev.factors }
      : {};   // clip-level primary_factors are not this event's attribution
    const primFac = Object.keys(facDict).sort((a, b) => facDict[b] - facDict[a])[0] || null;

    const trajWindow = trajSamples.filter(
      (p) => (p.track_id === trackA || p.track_id === trackB) && p.t >= tStart - 3.5 && p.t <= tEnd + 3.5
    );

    const evUncM = _rnd(ev.uncertainty_m, 2) ?? (Number.isFinite(baseUncM) && baseUncM > 0 ? baseUncM : null);
    const evConf = measuredConfidence(ev.confidence);
    const evValidity = ev.validity || (calibDiag.calibration_mode === "manual_4pt_homography"
      ? "manual_homography_quality_unverified"
      : calibDiag.calibration_mode === "auto_vp_pinhole"
        ? "auto_vp_estimated_quality_unverified"
        : "not_reported");

    const evCfs = interventionsByEvent[eid] || (idx === 0 ? report.interventions || [] : []);

    return {
      event_id: eid,
      scene_id: sceneId,
      scenario: "real_video",
      track_a: trackA,
      track_b: trackB,
      track_id_a: trackA,
      track_id_b: trackB,
      track_a_label: trackALabel,
      track_b_label: trackBLabel,
      track_a_cls: trackACls,
      track_b_cls: trackBCls,
      vru_involved: vruInvolved,
      conflict_type: ctypePretty,
      type_name: ctypePretty,
      subtype,
      peak_time: tPeak,
      t_peak: tPeak,
      t_start: tStart,
      t_end: tEnd,
      peak_risk: peakRisk,
      risk_peak: peakRisk,
      risk_level: riskLevel,
      min_ttc: minTtc,
      instantaneous_ttc: instTtc,
      ttc_obb: ttcObb,
      mttc,
      drac,
      psd,
      delta_v_kmh: deltaVKmh,
      min_distance: minDist,
      distance: minDist,
      closing_speed: closingMs,
      closing_speed_kmh: closingKmh,
      x_a: xA,
      y_a: yA,
      x_b: xB,
      y_b: yB,
      kinematic_override: kinOverride,
      confidence: evConf,
      uncertainty_m: evUncM,
      validity: evValidity,
      reason,
      primary_factor: primFac,
      factors: facDict,
      counterfactual: evCfs,
      trajectory_window: trajWindow,
    };
  });

  const nEvents = studioEvents.length;
  const nHigh = studioEvents.filter((e) => e.risk_level === "high").length;
  const ttcVals = studioEvents.map((e) => e.min_ttc).filter((v) => v != null);
  const nDanger = ttcVals.filter((v) => v < TTC_DANGER).length;
  const closestTtc = ttcVals.length ? _rnd(Math.min(...ttcVals), 2) : null;
  const riskVals = studioEvents.map((e) => e.peak_risk).sort((a, b) => a - b);
  const medianRisk = riskVals.length ? Math.round(riskVals[Math.floor(riskVals.length / 2)]) : null;

  const typeCounts = {};
  studioEvents.forEach((e) => {
    typeCounts[e.type_name] = (typeCounts[e.type_name] || 0) + 1;
  });
  const sortedTypes = Object.entries(typeCounts).sort((a, b) => b[1] - a[1]);
  const topType = sortedTypes.length
    ? { name: sortedTypes[0][0], count: sortedTypes[0][1], share: _rnd(sortedTypes[0][1] / Math.max(nEvents, 1), 3) }
    : { name: "None (Safe Flow)", count: 0, share: 0 };

  const maxMinIdx = Math.max(0, Math.floor(durationS / 60));
  const minutesAxis = Array.from({ length: maxMinIdx + 1 }, (_, i) => i);
  const highPerMin = new Array(minutesAxis.length).fill(0);
  const medPerMin = new Array(minutesAxis.length).fill(0);
  studioEvents.forEach((e) => {
    const mI = Math.min(maxMinIdx, Math.max(0, Math.floor((e.t_peak || 0) / 60)));
    if (e.risk_level === "high") highPerMin[mI] += 1;
    else medPerMin[mI] += 1;
  });
  let busiestMin = 0;
  let maxTot = -1;
  minutesAxis.forEach((m, i) => {
    if (highPerMin[i] + medPerMin[i] > maxTot) {
      maxTot = highPerMin[i] + medPerMin[i];
      busiestMin = m;
    }
  });

  const topEventsOv = [...studioEvents]
    .sort((a, b) => b.peak_risk - a.peak_risk)
    .slice(0, 15)
    .map((e) => ({
      event_id: e.event_id,
      risk: Math.round(e.peak_risk),
      level: e.risk_level,
      type: e.type_name,
      when: _fmtTime(e.t_peak),
      time_s: e.t_peak,
      ttc: e.min_ttc,
      instantaneous_ttc: e.instantaneous_ttc,
      ttc_obb: e.ttc_obb,
      mttc: e.mttc,
      drac: e.drac,
      psd: e.psd,
      delta_v_kmh: e.delta_v_kmh,
      confidence: e.confidence,
      uncertainty_m: e.uncertainty_m,
      validity: e.validity,
      vru_involved: e.vru_involved,
      reason: e.reason,
    }));

  const peakScore = _rnd(report.surrogate_conflict_score ?? report.accident_probability, 1) ?? null;

  const overviewSlice = {
    n: nEvents,
    minutes: _rnd(Math.max(durationS / 60, 0.1), 1),
    duration_s: _rnd(durationS, 1),
    vehicles: vehiclesAnalyzed,
    n_high: nHigh,
    n_danger: nDanger,
    conflicts_per_min: _rnd(nEvents / Math.max(durationS / 60, 0.1), 1),
    closest_ttc: closestTtc,
    median_risk: medianRisk,
    peak_risk: peakScore,
    surrogate_conflict_score: peakScore,
    overall_rating: String(report.overall_rating || "NOT RATED"),
    top_type: topType,
    when: { minutes: minutesAxis, busiest: busiestMin, high: highPerMin, medium: medPerMin },
    types: sortedTypes.map(([name, count]) => ({ name, count })),
    risk_hist: _hist(riskVals, 0, 100.01, 5),
    ttc_hist: _hist(ttcVals.map((v) => Math.min(v, 6)), 0, 6.01, 0.25),
    top_events: topEventsOv,
    calibration_diagnostics: calibDiag,
    traffic_analytics: report.traffic_analytics || {},
    evt_metrics: report.evt_metrics || {},
    class_breakdown: report.class_breakdown || {},
    annotated_video_url: report.annotated_video_url || `/outputs/${jobId}/annotated.mp4`,
  };

  // Hotspots slice (truthfully populated from conflicts or road tracks if 0 conflicts)
  const roadPts = trajSamples.map((p) => [_rnd(p.x, 1), _rnd(p.y, 1)]);
  const cellSize = DEFAULT_CELL;
  const half = cellSize / 2;
  const cellMap = new Map();
  const fineMap = new Map();
  const hotspotMode = nEvents > 0 ? "conflict_density" : "corridor_track_exposure";

  if (nEvents > 0) {
    studioEvents.forEach((e) => {
      if (e.x_a == null || e.y_a == null) return;
      const mx = e.x_b != null ? 0.5 * (e.x_a + e.x_b) : e.x_a;
      const my = e.y_b != null ? 0.5 * (e.y_a + e.y_b) : e.y_a;
      const cx = Math.floor(mx / cellSize) * cellSize + cellSize / 2;
      const cy = Math.floor(my / cellSize) * cellSize + cellSize / 2;
      const k = `${cx},${cy}`;
      const cur = cellMap.get(k) || { x: cx, y: cy, events: 0, high: 0 };
      cur.events += 1;
      if (e.risk_level === "high") cur.high += 1;
      cellMap.set(k, cur);

      const gx = Math.floor(mx / half) * half + half / 2;
      const gy = Math.floor(my / half) * half + half / 2;
      const gk = `${gx},${gy}`;
      fineMap.set(gk, [gx, gy, (fineMap.get(gk)?.[2] || 0) + 1]);
    });
  } else {
    roadPts.forEach(([rx, ry]) => {
      const cx = Math.floor(rx / cellSize) * cellSize + cellSize / 2;
      const cy = Math.floor(ry / cellSize) * cellSize + cellSize / 2;
      const k = `${cx},${cy}`;
      const cur = cellMap.get(k) || { x: cx, y: cy, events: 0, high: 0 };
      cur.events += 1;
      cellMap.set(k, cur);

      const gx = Math.floor(rx / half) * half + half / 2;
      const gy = Math.floor(ry / half) * half + half / 2;
      const gk = `${gx},${gy}`;
      fineMap.set(gk, [gx, gy, (fineMap.get(gk)?.[2] || 0) + 1]);
    });
  }

  const sortedCells = [...cellMap.values()].sort((a, b) => b.events - a.events);
  const topCells = sortedCells.slice(0, 5);
  const totalMapped = sortedCells.reduce((acc, c) => acc + c.events, 0);

  const hotspotsSlice = topCells.length && totalMapped > 0
    ? {
        empty: false,
        mode: hotspotMode,
        conflict_count: nEvents,
        cell: cellSize,
        total: nEvents > 0 ? nEvents : roadPts.length,
        top_share: _rnd(topCells[0].events / Math.max(totalMapped, 1), 3),
        top3_share: _rnd(topCells.slice(0, 3).reduce((s, c) => s + c.events, 0) / Math.max(totalMapped, 1), 3),
        grid: [...fineMap.values()],
        road: roadPts,
        top: topCells,
        types: sortedTypes.length
          ? sortedTypes.map(([name, count]) => ({ name, count }))
          : Object.entries(report.class_breakdown || {}).map(([cls, cnt]) => ({ name: `${cls} tracks`, count: Number(cnt) })),
      }
    : { empty: true, mode: hotspotMode, conflict_count: 0, road: roadPts };

  // What-If slice
  const cfRows = [];
  const evById = new Map(studioEvents.map((e) => [e.event_id, e]));
  (report.interventions || []).forEach((iv) => {
    const eid = String(iv.event_id || (studioEvents[0]?.event_id ?? ""));
    const evObj = evById.get(eid) || studioEvents[0];
    const rawChange = String(iv.intervention || "Slow down 20%");
    cfRows.push({
      event_id: eid,
      when: evObj ? _fmtTime(evObj.t_peak) : "0:00",
      type: evObj ? evObj.type_name : "Conflict",
      vehicle: String(iv.vehicle || "Host Vehicle"),
      change: INTERVENTION_NAMES[rawChange] || rawChange,
      before: Math.round(Number(iv.risk_before || 0)),
      after: Math.round(Number(iv.risk_after || 0)),
      reduction: Math.round(Number(iv.reduction_pct || 0)),
      secondary_risk_created: Boolean(iv.secondary_risk_created),
      max_secondary_risk: _rnd(iv.max_secondary_risk, 1),
    });
  });

  let whatifSlice = { empty: true, n: 0 };
  if (cfRows.length) {
    const bestByEid = new Map();
    cfRows.forEach((r) => {
      const cur = bestByEid.get(r.event_id);
      if (!cur || r.reduction > cur.reduction) bestByEid.set(r.event_id, r);
    });
    const bestList = [...bestByEid.values()].sort((a, b) => b.before - a.before);
    const nWf = bestList.length;
    const defused = bestList.filter((r) => r.after < LEVEL_CUTS.medium).length;
    const avgCut = Math.round(bestList.reduce((s, r) => s + r.reduction, 0) / Math.max(nWf, 1));
    const avgBefore = Math.round(bestList.reduce((s, r) => s + r.before, 0) / Math.max(nWf, 1));
    const avgAfter = Math.round(bestList.reduce((s, r) => s + r.after, 0) / Math.max(nWf, 1));
    const byChangeMap = {};
    cfRows.forEach((r) => {
      (byChangeMap[r.change] ||= []).push(r.reduction);
    });
    const byChange = Object.entries(byChangeMap)
      .map(([name, vals]) => ({ name, cut: _rnd(vals.reduce((a, b) => a + b, 0) / vals.length, 1) }))
      .sort((a, b) => b.cut - a.cut);
    whatifSlice = {
      empty: false,
      n: nWf,
      defused,
      avg_cut: avgCut,
      avg_before: avgBefore,
      avg_after: avgAfter,
      best_change: { name: byChange[0]?.name || "Slow down 20%", count: nWf },
      by_change: byChange,
      dumbbell: bestList.slice(0, 15).map((r) => ({
        label: `${r.type} at ${r.when} (${r.vehicle})`,
        before: r.before,
        after: r.after,
        change: r.change,
      })),
      rows: bestList,
      min_cut: null,
    };
  }

  // Compare slice (strictly this real video run; multi-video comparisons load via /api/videos in compare.js)
  const realScenEntry = {
    scenario: jobId,
    job_id: jobId,
    name: cleanName.slice(0, 26),
    events: nEvents,
    high: nHigh,
    medium: Math.max(0, nEvents - nHigh),
    median_risk: medianRisk,
    runs: 1,
    peak_risk: peakScore,
    surrogate_conflict_score: peakScore,
    rating: String(report.overall_rating || "NOT RATED"),
    vehicles: vehiclesAnalyzed,
  };
  const compareSlice = {
    summary: null,
    lead: 0,
    per_scenario: [realScenEntry],
    share: [{ name: realScenEntry.name, share: nEvents > 0 ? _rnd((nHigh / nEvents) * 100, 1) : 0 }],
    runs: [
      {
        job_id: jobId,
        scenario: jobId,
        name: cleanName,
        scene: cleanName,
        events: nEvents,
        high: nHigh,
        medium: Math.max(0, nEvents - nHigh),
        median_risk: medianRisk,
        peak_risk: peakScore,
        surrogate_conflict_score: peakScore,
        rating: String(report.overall_rating || "NOT RATED"),
        vehicles: vehiclesAnalyzed,
        duration_s: _rnd(durationS, 1) ?? 0,
      },
    ],
  };

  const evidenceSlice = {
    ...(base.evidence || {}),
    real_video_audit: {
      job_id: jobId,
      video_filename: videoFilename,
      clean_name: cleanName,
      detector,
      device,
      duration_s: durationS,
      fps,
      vehicles_analyzed: vehiclesAnalyzed,
      total_conflicts: nEvents,
      peak_risk: peakScore,
      surrogate_conflict_score: peakScore,
      overall_rating: String(report.overall_rating || "NOT RATED"),
      calibration_diagnostics: calibDiag,
      primary_factors: report.primary_factors || [],
      evt_metrics: report.evt_metrics || {},
    },
  };

  const dataSourceBlock = {
    source_type: "real_video",
    job_id: jobId,
    video_filename: videoFilename,
    clean_name: cleanName,
    video_duration_s: durationS,
    fps,
    detector,
    device,
    overall_rating: String(report.overall_rating || "NOT RATED"),
    surrogate_conflict_score: peakScore,
    accident_probability: peakScore,
    total_conflicts: nEvents,
    vehicles_analyzed: vehiclesAnalyzed,
    annotated_video_url: report.annotated_video_url || `/outputs/${jobId}/annotated.mp4`,
    calibration_diagnostics: calibDiag,
    assessment: report.assessment || null,
  };

  return {
    generated_at: new Date().toISOString(),
    data_source: dataSourceBlock,
    provenance: dataSourceBlock,
    calibration_diagnostics: calibDiag,
    config: { ttc_danger: TTC_DANGER, level_cuts: LEVEL_CUTS, type_names: TYPE_NAMES, factor_names: FACTOR_NAMES },
    scenes: [
      {
        id: sceneId,
        label: `Real Video — ${cleanName}`,
        scenario: "real_video",
        events: nEvents,
        has_video: true,
        sumo_conflicts: null,
        source_type: "real_video",
        job_id: jobId,
        video_filename: videoFilename,
        duration_s: durationS,
      },
    ],
    events_list: studioEvents,
    overview: { [sceneId]: overviewSlice },
    hotspots: { [sceneId]: hotspotsSlice },
    whatif: { [sceneId]: whatifSlice },
    events: { [sceneId]: { events: studioEvents, traj: trajSamples } },
    compare: compareSlice,
    evidence: evidenceSlice,
    raw_report: report,
  };
}

export const data = () => state.data;
export const dataSource = () => state.data?.data_source || { source_type: "real_video_workspace" };
export const isRealVideoMode = () => dataSource().source_type === "real_video";
// why the loaded clip has no result at all, or null when it was assessed
export const notEvaluatedReason = () => {
  const found = dataSource().assessment;
  return found?.status === "not_evaluated" ? found.reason : null;
};
export const calibrationDiagnostics = () => state.data?.calibration_diagnostics || dataSource()?.calibration_diagnostics || null;
export const scenes = () => (state.data ? state.data.scenes : []);
export const sceneId = () => state.sceneId;
export const config = () => (state.data ? state.data.config : {});

export function scene() {
  return scenes().find((s) => s.id === state.sceneId) || scenes()[0] || null;
}

export function setScene(id) {
  if (id === state.sceneId) return;
  state.sceneId = id;
  _notify();
}

export function onSceneChange(fn) {
  state.listeners.add(fn);
  return () => state.listeners.delete(fn);
}

// per-view slices for the current scene
export const overviewOf = (id = state.sceneId) => state.data?.overview?.[id] || null;
export const hotspotsOf = (id = state.sceneId) => state.data?.hotspots?.[id] || null;
export const whatifOf = (id = state.sceneId) => state.data?.whatif?.[id] || null;
export const compare = () => state.data?.compare || null;
export const evidence = () => state.data?.evidence || null;
export const eventsOf = (id = state.sceneId) => state.data?.events?.[id] || null;

// ---------- formatting ----------
export const fmtInt = (n) =>
  n == null ? "—" : Math.round(n).toLocaleString("en-US");

export const fmtTtc = (s) => (s == null ? "—" : `${Number(s).toFixed(2)} s`);

export function capitalize(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

/** Split a 1 Hz signal timeline into contiguous windows per group and state. */
export function signalWindows(timeline) {
  const windows = [];
  const open = new Map();
  [...timeline].sort((a, b) => a.timestamp_s - b.timestamp_s).forEach((o) => {
    const key = `${o.signal_group}|${o.state}`;
    let w = open.get(key);
    if (!w || o.timestamp_s - w.t1 > 1.5) {
      w = { sg: o.signal_group, state: o.state, t0: o.timestamp_s, t1: o.timestamp_s, items: [] };
      open.set(key, w);
      windows.push(w);
    }
    w.t1 = o.timestamp_s;
    w.items.push(o);
  });
  return windows;
}
