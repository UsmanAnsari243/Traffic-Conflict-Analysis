// Shared state & Unified Studio Data Architecture.
// Supports both the held-out SUMO Test Split Baseline and any analyzed Real Video Audit
// loaded into the Studio Dashboard (built by the server at /api/videos/{job_id}/studio).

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

  let serverError = "";
  if (jobId) {
    try {
      const res = await fetch(`/api/videos/${encodeURIComponent(jobId)}/studio`, { cache: "no-store" });
      if (res.ok) {
        const studioPayload = await res.json();
        if (studioPayload && studioPayload.scenes && studioPayload.overview) {
          if (!reportObj && studioPayload.raw_report) reportObj = studioPayload.raw_report;
          return setStudioDashboard(studioPayload, reportObj);
        }
      } else {
        serverError = (await res.json().catch(() => ({}))).error || "";
      }
    } catch (err) {
      serverError = String(err.message || err);
    }
  }

  // 2. The server builds the Studio payload; there is no second copy of that logic here
  if (!jobId) throw new Error("This report has no job id, so the server cannot build its Studio view.");
  throw new Error(serverError || `The server could not build the Studio view for ${jobId}.`);
}

function _rnd(x, dp = 2) {
  if (x === null || x === undefined) return null;
  const v = Number(x);
  if (!Number.isFinite(v)) return null;
  const f = 10 ** dp;
  return Math.round(v * f) / f;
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
