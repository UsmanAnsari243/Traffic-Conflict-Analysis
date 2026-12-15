// Video Analysis Studio — SOTA Detection, True Perspective Visual Calibration + Virtual Tripwires,
// Traffic Engineering Telemetry, BEV Spatial Map, Synchronized Risk Timeline, EVT Crash Tail & Audit Comparator
import { mediaUrl, openExport, token } from "../auth.js";
import { render, disposeAll, speedDistribution, flowTimeline, chartColors as C, chartFont } from "../charts.js";
import { loadVideoIntoStudio, computeCalibrationDiagnostics } from "../data.js";
import { failedJobLabel } from "../job_labels.js";
import { pageHead, callout, kpis, sectionHead, pill, esc, meter, searchInput, enhanceTable, cleanDisplayName, upgradeAllControls, showToast, apiRequest, setButtonBusy, askInlineConfirm, keyboardPointer } from "./ui.js";

const STAGES = [
  { key: "ingest", label: "Upload & Ingest" },
  { key: "detect", label: "YOLO26 + Tracker" },
  { key: "project", label: "Homography" },
  { key: "score", label: "ML Risk & EVT" },
  { key: "render", label: "HD HUD Render" },
];

const STAGE_INDEX = { queue: 0, ingest: 0, detect: 1, project: 2, score: 3, render: 4, done: 5 };
const VRU_SET = new Set(["person", "bicycle", "motorcycle"]);
const ROAD_CORNER_STEPS = ["1 Top-Left", "2 Top-Right", "3 Bottom-Right", "4 Bottom-Left"];
const ROAD_CORNER_TAGS = ["1 TL", "2 TR", "3 BR", "4 BL"];

const MODE_LABELS = {
  fast: "Fast (YOLO26n/SOTA + ByteTrack, 640px) — lowest latency turnaround",
  balanced: "Balanced (YOLO26s / Traffic SOTA + BoT-SORT GMC, 832px) — recommended for moving dashcams & CCTV",
  accurate: "SOTA Precision (YOLO26s/l + Horizon-ROI Zoom + BoT-SORT, 960–1280px) — maximum recall on distant vehicles & VRUs",
};

const VIOLATION_LABELS = {
  wrong_way: "Wrong-Way",
  hard_braking: "Hard Braking",
  crosswalk_non_yield: "Crosswalk Non-Yield",
  vru_non_yield: "VRU Non-Yield",
  rolling_stops: "Slow Pass Through Zone",
};

function fmtBytes(bytes) {
  if (!bytes) return "0 MB";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${(bytes / 1024).toFixed(0)} KB`;
}

function prettyCode(s) {
  return String(s || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatDeviceTelemetry(rep) {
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

export function renderUpload(root) {
  let analysisMode = "balanced";
  let currentReport = null;
  let lastUploadMeta = null;
  let recentJobsCache = [];

  // Visual 4-point homography, zone polygon & tripwire gate calibrator state
  const calibState = {
    img: null,
    naturalW: 1280,
    naturalH: 720,
    roadPts: [],
    zonePts: [],
    tripwiresPx: [],
    pendingTripwirePt: null,
    hoverPt: null,
    gridLines: [],
    reprojErrorM: null,
    tool: "road", // "road" | "zone" | "tripwire"
  };

  root.innerHTML = `
    ${pageHead(
      "Video Analysis Studio",
      "YOLO26 + BoT-SORT camera-compensated tracking, 4-point homography calibration, visual odometry, uncertainty-gated SSMs, EVT crash-tail screening & TreeSHAP causes."
    )}

    <div class="upload-shell" id="upload-shell">
      <section class="panel pad-lg">
        ${sectionHead(
          "Submit traffic footage",
          "Supports MP4, WEBM, AVI, and MOV files. Streaming upload with automatic perspective scaling or custom 4-point visual calibration."
        )}

        <div id="drop-zone" class="dropzone">
          <div class="dropzone-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
          </div>
          <h3>Drag &amp; drop traffic footage here</h3>
          <p>Direct binary chunk streaming to the AI engine — low memory overhead up to 500 MB</p>
          <input type="file" id="video-input" accept="video/*" style="display:none">
          <div class="dropzone-actions">
            <button type="button" class="btn btn-primary" id="browse-btn">
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="14" height="12" rx="2"/><polygon points="22 8 16 12 22 16 22 8"/></svg>
              Choose Video File
            </button>
          </div>
        </div>

        <div class="mode-bar">
          <div>
            <div style="font-size:13px;font-weight:700;color:var(--ink)">Detection &amp; Tracking Profile</div>
            <div style="font-size:12px;color:var(--muted)" id="mode-desc">${MODE_LABELS[analysisMode]}</div>
          </div>
          <div class="seg" id="mode-seg" role="group" aria-label="Analysis speed profile">
            <button type="button" data-mode="fast" aria-pressed="false">Fast</button>
            <button type="button" data-mode="balanced" class="on" aria-pressed="true">Balanced (BoT-SORT)</button>
            <button type="button" data-mode="accurate" aria-pressed="false">SOTA Multi-Scale</button>
          </div>
        </div>

        <details class="calib-box" id="calib-details">
          <summary>Visual Camera Calibration, Conflict Zone &amp; Virtual Tripwire Gates (Optional)</summary>

          <div style="display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap">
            <button type="button" class="btn btn-secondary btn-sm" data-picks="calib-video-file">Load Preview Frame</button>
            <input type="file" id="calib-video-file" accept="video/*" style="display:none">
            <button type="button" class="btn btn-secondary btn-sm" data-picks="calib-file">Import JSON</button>
            <input type="file" id="calib-file" accept=".json,application/json" style="display:none">
            <button type="button" class="btn btn-ghost btn-sm" id="calib-undo-btn">Undo Last</button>
            <button type="button" class="btn btn-ghost btn-sm" id="calib-clear">Clear Points</button>
            <span id="calib-status" role="status" style="font-size:12px;color:var(--muted)">Automatic perspective &amp; class-width auto-scaling enabled</span>
          </div>

          <div class="calib-grid" id="calib-visual-grid" style="display:none">
            <div class="calib-canvas-wrap">
              <canvas id="calib-canvas" width="640" height="360" role="img" aria-label="Video frame 4-point perspective calibration canvas"></canvas>
            </div>
            <div class="calib-controls">
              <div class="seg" id="calib-tool-seg" role="group" aria-label="Calibration drawing tool">
                <button type="button" data-tool="road" class="on" aria-pressed="true">4 Road Corners</button>
                <button type="button" data-tool="zone" aria-pressed="false">Zone Polygon</button>
                <button type="button" data-tool="tripwire" aria-pressed="false">Tripwire Gate</button>
              </div>
              <div class="calib-guidance" id="calib-guidance">
                Order: <b>1 Top-Left &rarr; 2 Top-Right &rarr; 3 Bottom-Right &rarr; 4 Bottom-Left</b> clockwise on road surface.
              </div>
              <div class="calib-dims calib-dims-3">
                <label>Width (m)<input type="number" id="calib-width" value="7.0" min="1" max="120" step="0.5"></label>
                <label>Length (m)<input type="number" id="calib-length" value="20.0" min="1" max="200" step="0.5"></label>
                <label>Speed Limit (km/h)<input type="number" id="calib-speed-limit" value="50" min="10" max="150" step="5"></label>
              </div>
              <div id="calib-pts-readout" style="font-size:11.5px;color:var(--muted);font-family:var(--mono)">Next corner: 1 Top-Left (0/4)</div>
              <div id="calib-reproj-readout" style="font-size:11.5px;color:var(--accent-text);font-family:var(--mono);display:none"></div>
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                <button type="button" class="btn btn-primary btn-sm" id="calib-apply-btn">Build Calibration JSON</button>
                <button type="button" class="btn btn-cyan btn-sm" id="calib-rerun-btn" style="display:none">Re-Analyze Last Video</button>
              </div>
            </div>
          </div>

          <textarea id="calib-json" rows="2" placeholder='{"pixel_pts": [[...]], "world_pts": [[...]], "zone_world": [[...]], "tripwires": [{"name": "Gate 1", "p1": [...], "p2": [...]}]}'></textarea>
        </details>
      </section>

      <aside class="panel pad-lg">
        ${sectionHead("Recent Analyses", "Saved video audit reports persisted on disk.")}
        <div id="jobs-list" class="job-list">
          <p class="caption" style="margin:0">Loading saved video audits…</p>
        </div>
      </aside>
    </div>

    <div id="progress-card" class="panel pad-lg" style="display:none;margin-bottom:20px" role="status" aria-live="polite">
      <div class="pipeline-head">
        <div class="pipeline-left">
          <div class="spinner" aria-hidden="true"></div>
          <div>
            <div id="progress-step" style="font-weight:700;font-size:14.5px;color:var(--ink)">Uploading footage...</div>
            <div id="progress-sub" class="num" style="font-size:12px;color:var(--muted)">Preparing pipeline</div>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:14px">
          <span id="progress-elapsed" class="num" style="font-size:12.5px;color:var(--muted)">0.0 s</span>
          <span id="progress-pct" class="num" style="font-size:16px;font-weight:800;color:var(--accent-text)">0%</span>
        </div>
      </div>

      <div class="progress-track" id="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" aria-label="Video analysis pipeline progress">
        <div id="progress-bar" class="progress-fill"></div>
      </div>

      <div class="pipeline-steps" id="pipeline-steps">
        ${STAGES.map(
          (s, idx) => `<div class="pstep" data-stage="${s.key}"><span class="pstep-idx">${idx + 1}</span><span>${s.label}</span></div>`
        ).join("")}
      </div>
    </div>

    <div id="report-container"></div>
  `;

  const dropZone = root.querySelector("#drop-zone");
  const fileInput = root.querySelector("#video-input");
  const browseBtn = root.querySelector("#browse-btn");
  const modeSeg = root.querySelector("#mode-seg");
  const modeDesc = root.querySelector("#mode-desc");

  const calibVideoFile = root.querySelector("#calib-video-file");
  const calibFile = root.querySelector("#calib-file");
  const calibUndoBtn = root.querySelector("#calib-undo-btn");
  const calibClear = root.querySelector("#calib-clear");
  const calibJson = root.querySelector("#calib-json");
  const calibStatus = root.querySelector("#calib-status");
  const calibVisualGrid = root.querySelector("#calib-visual-grid");
  const calibCanvas = root.querySelector("#calib-canvas");
  keyboardPointer(calibCanvas);
  const calibToolSeg = root.querySelector("#calib-tool-seg");
  const calibGuidance = root.querySelector("#calib-guidance");
  const calibWidth = root.querySelector("#calib-width");
  const calibLength = root.querySelector("#calib-length");
  const calibSpeedLimit = root.querySelector("#calib-speed-limit");
  const calibReadout = root.querySelector("#calib-pts-readout");
  const calibReprojReadout = root.querySelector("#calib-reproj-readout");
  const calibApplyBtn = root.querySelector("#calib-apply-btn");
  const calibRerunBtn = root.querySelector("#calib-rerun-btn");

  const jobsList = root.querySelector("#jobs-list");
  const progressCard = root.querySelector("#progress-card");
  const progressTrack = root.querySelector("#progress-track");
  const progressStep = root.querySelector("#progress-step");
  const progressSub = root.querySelector("#progress-sub");
  const progressElapsed = root.querySelector("#progress-elapsed");
  const progressPct = root.querySelector("#progress-pct");
  const progressBar = root.querySelector("#progress-bar");
  const reportContainer = root.querySelector("#report-container");

  let activeTimer = null;
  let isUploading = false;

  modeSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-mode]");
    if (!btn) return;
    analysisMode = btn.dataset.mode;
    modeSeg.querySelectorAll("button").forEach((b) => {
      const on = b === btn;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
    modeDesc.textContent = MODE_LABELS[analysisMode] || MODE_LABELS.balanced;
  });

  function updateCalibReadout() {
    if (!calibReadout) return;
    if (calibState.tool === "road") {
      const stepIdx = calibState.roadPts.length;
      const stepLabel = stepIdx < 4
        ? `Next corner: ${ROAD_CORNER_STEPS[stepIdx]} (${stepIdx}/4)`
        : "4/4 Road corners placed";
      calibReadout.textContent = `${stepLabel} | Zone: ${calibState.zonePts.length} pts | Gates: ${calibState.tripwiresPx.length}`;
    } else if (calibState.tool === "zone") {
      calibReadout.textContent = `Zone polygon: ${calibState.zonePts.length} vertices (need >= 3) | Road: ${calibState.roadPts.length}/4 | Gates: ${calibState.tripwiresPx.length}`;
    } else {
      const nextGate = `Gate ${calibState.tripwiresPx.length + 1}`;
      const prompt = calibState.pendingTripwirePt
        ? `Click ${nextGate} end point (p2)`
        : `Click ${nextGate} start point (p1)`;
      calibReadout.textContent = `${prompt} | Saved gates: ${calibState.tripwiresPx.length} | Road: ${calibState.roadPts.length}/4`;
    }

    if (calibReprojReadout) {
      if (calibState.reprojErrorM != null) {
        calibReprojReadout.style.display = "block";
        calibReprojReadout.textContent = `Homography H reprojection error: ${Number(calibState.reprojErrorM).toFixed(2)} m`;
      } else {
        calibReprojReadout.style.display = "none";
      }
    }
  }

  function updateCalibTool(toolName) {
    calibState.tool = toolName;
    if (toolName !== "tripwire") calibState.pendingTripwirePt = null;
    calibToolSeg?.querySelectorAll("button").forEach((el) => {
      const on = el.dataset.tool === toolName;
      el.classList.toggle("on", on);
      el.setAttribute("aria-pressed", String(on));
    });
    if (calibGuidance) {
      if (toolName === "road") {
        calibGuidance.innerHTML = "Order: <b>1 Top-Left &rarr; 2 Top-Right &rarr; 3 Bottom-Right &rarr; 4 Bottom-Left</b> clockwise on road surface.";
      } else if (toolName === "zone") {
        calibGuidance.innerHTML = "Click <b>3+ vertices</b> around the intersection box or crosswalk polygon to map <code>zone_world</code>.";
      } else {
        calibGuidance.innerHTML = "Click <b>start (p1) &amp; end (p2)</b> pairs across approach lanes to place counting gates (<code>Gate 1</code>, <code>Gate 2</code>, ...).";
      }
    }
    updateCalibReadout();
    if (calibState.img) drawCalibCanvas();
  }

  // ---------- Visual 4-Point Road, Zone & Tripwire Calibrator ----------
  function drawCalibCanvas() {
    if (!calibCanvas || !calibState.img) return;
    const ctx = calibCanvas.getContext("2d");
    const cw = calibCanvas.width, ch = calibCanvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(calibState.img, 0, 0, cw, ch);

    const sx = cw / Math.max(calibState.naturalW, 1);
    const sy = ch / Math.max(calibState.naturalH, 1);

    // 1. Draw projected perspective ground-plane grid lines from solved H
    if (calibState.gridLines.length) {
      ctx.save();
      ctx.strokeStyle = "rgba(217, 107, 24, 0.58)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 5]);
      calibState.gridLines.forEach((seg) => {
        let pts = null;
        if (Array.isArray(seg) && seg.length >= 2 && Array.isArray(seg[0])) {
          pts = seg;
        } else if (seg && Array.isArray(seg.p1) && Array.isArray(seg.p2)) {
          pts = [seg.p1, seg.p2];
        } else if (seg && seg.x1 != null && seg.y1 != null && seg.x2 != null && seg.y2 != null) {
          pts = [[seg.x1, seg.y1], [seg.x2, seg.y2]];
        }
        if (!pts || pts.length < 2) return;
        ctx.beginPath();
        pts.forEach(([x, y], idx) => {
          if (idx === 0) ctx.moveTo(x * sx, y * sy);
          else ctx.lineTo(x * sx, y * sy);
        });
        ctx.stroke();
      });
      ctx.restore();
    }

    // 2. Draw zone polygon
    if (calibState.zonePts.length) {
      ctx.save();
      ctx.beginPath();
      calibState.zonePts.forEach(([x, y], idx) => {
        if (idx === 0) ctx.moveTo(x * sx, y * sy);
        else ctx.lineTo(x * sx, y * sy);
      });
      if (calibState.zonePts.length >= 3) ctx.closePath();
      ctx.fillStyle = "rgba(200, 40, 45, 0.16)";
      ctx.strokeStyle = "#C8282D";
      ctx.lineWidth = 2;
      if (calibState.zonePts.length >= 3) ctx.fill();
      ctx.stroke();
      calibState.zonePts.forEach(([x, y], idx) => {
        ctx.fillStyle = "#C8282D";
        ctx.beginPath(); ctx.arc(x * sx, y * sy, 5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#FFFFFF"; ctx.font = "700 10px Montserrat, sans-serif";
        ctx.fillText(`Z${idx + 1}`, x * sx + 7, y * sy - 4);
      });
      ctx.restore();
    }

    // 3. Draw 4-point road calibration quad with clockwise step tags
    if (calibState.roadPts.length) {
      ctx.save();
      ctx.beginPath();
      calibState.roadPts.forEach(([x, y], idx) => {
        if (idx === 0) ctx.moveTo(x * sx, y * sy);
        else ctx.lineTo(x * sx, y * sy);
      });
      if (calibState.roadPts.length === 4) ctx.closePath();
      ctx.fillStyle = "rgba(217, 107, 24, 0.18)";
      ctx.strokeStyle = "#D96B18";
      ctx.lineWidth = 2.5;
      if (calibState.roadPts.length === 4) ctx.fill();
      ctx.stroke();
      calibState.roadPts.forEach(([x, y], idx) => {
        const px = x * sx, py = y * sy;
        ctx.fillStyle = "#D96B18";
        ctx.beginPath(); ctx.arc(px, py, 8, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 10.5px Montserrat, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(idx + 1), px, py + 3.5);
        ctx.font = "700 10px Montserrat, sans-serif";
        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(ROAD_CORNER_TAGS[idx] || String(idx + 1), px, py - 11);
      });
      ctx.restore();
    }

    // 4. Draw completed Tripwire Gates
    calibState.tripwiresPx.forEach((tw, idx) => {
      const [x1, y1] = tw.p1;
      const [x2, y2] = tw.p2;
      const ax = x1 * sx, ay = y1 * sy, bx = x2 * sx, by = y2 * sy;
      ctx.save();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 4.5;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();

      ctx.strokeStyle = "#1F7A3E";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();

      [[ax, ay], [bx, by]].forEach(([px, py]) => {
        ctx.fillStyle = "#1F7A3E";
        ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
      });

      const mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
      const label = tw.name || `Gate ${idx + 1}`;
      ctx.font = "700 10.5px Montserrat, sans-serif";
      const twW = ctx.measureText(label).width + 12;
      ctx.fillStyle = "#1F7A3E";
      ctx.beginPath(); ctx.roundRect(mx - twW / 2, my - 19, twW, 17, 6); ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.textAlign = "center";
      ctx.fillText(label, mx, my - 7);
      ctx.restore();
    });

    // 5. Draw pending Tripwire Gate start point & hover preview
    if (calibState.pendingTripwirePt) {
      const [x1, y1] = calibState.pendingTripwirePt;
      const ax = x1 * sx, ay = y1 * sy;
      ctx.save();
      if (calibState.hoverPt) {
        ctx.strokeStyle = "#1F7A3E";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(calibState.hoverPt[0] * sx, calibState.hoverPt[1] * sy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = "#1F7A3E";
      ctx.beginPath(); ctx.arc(ax, ay, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "700 10px Montserrat, sans-serif";
      ctx.fillText(`G${calibState.tripwiresPx.length + 1} p1`, ax + 8, ay - 5);
      ctx.restore();
    }

    updateCalibReadout();
  }

  function loadVideoFrameForCalib(srcUrl, seekTime = 1.0) {
    const tmpVid = document.createElement("video");
    tmpVid.muted = true;
    tmpVid.playsInline = true;
    tmpVid.preload = "auto";
    mediaUrl(srcUrl).then((url) => { tmpVid.src = url; })
      .catch(() => showToast("Could not load the video frame.", "error"));
    tmpVid.onloadeddata = () => {
      tmpVid.currentTime = Math.min(seekTime, Math.max((tmpVid.duration || 2) * 0.25, 0));
    };
    tmpVid.onseeked = () => {
      const w = tmpVid.videoWidth || 1280;
      const h = tmpVid.videoHeight || 720;
      const snap = document.createElement("canvas");
      snap.width = 640;
      snap.height = Math.max(200, Math.round(640 * (h / Math.max(w, 1))));
      snap.getContext("2d").drawImage(tmpVid, 0, 0, snap.width, snap.height);
      const img = new Image();
      img.onload = () => {
        calibState.img = img;
        calibState.naturalW = w;
        calibState.naturalH = h;
        calibCanvas.width = snap.width;
        calibCanvas.height = snap.height;
        calibVisualGrid.style.display = "grid";
        drawCalibCanvas();
      };
      img.src = snap.toDataURL("image/jpeg", 0.9);
      if (srcUrl.startsWith("blob:")) URL.revokeObjectURL(srcUrl);
    };
  }

  calibVideoFile?.addEventListener("change", () => {
    const f = calibVideoFile.files?.[0];
    if (!f) return;
    calibState.roadPts = [];
    calibState.zonePts = [];
    calibState.tripwiresPx = [];
    calibState.pendingTripwirePt = null;
    calibState.gridLines = [];
    calibState.reprojErrorM = null;
    loadVideoFrameForCalib(URL.createObjectURL(f), 1.5);
    root.querySelector("#calib-details").open = true;
  });

  calibToolSeg?.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tool]");
    if (!b) return;
    updateCalibTool(b.dataset.tool);
  });

  function canvasEventToNaturalPt(e) {
    const rect = calibCanvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (calibState.naturalW / Math.max(rect.width, 1));
    const cy = (e.clientY - rect.top) * (calibState.naturalH / Math.max(rect.height, 1));
    return [Math.round(cx), Math.round(cy)];
  }

  calibCanvas?.addEventListener("mousemove", (e) => {
    if (calibState.tool !== "tripwire" || !calibState.pendingTripwirePt) return;
    calibState.hoverPt = canvasEventToNaturalPt(e);
    drawCalibCanvas();
  });

  calibCanvas?.addEventListener("mouseleave", () => {
    if (calibState.hoverPt) {
      calibState.hoverPt = null;
      if (calibState.img) drawCalibCanvas();
    }
  });

  calibCanvas?.addEventListener("click", (e) => {
    const pt = canvasEventToNaturalPt(e);
    if (calibState.tool === "road") {
      if (calibState.roadPts.length >= 4) {
        calibState.roadPts = [];
        calibState.gridLines = [];
        calibState.reprojErrorM = null;
      }
      calibState.roadPts.push(pt);
    } else if (calibState.tool === "zone") {
      calibState.zonePts.push(pt);
    } else if (calibState.tool === "tripwire") {
      if (!calibState.pendingTripwirePt) {
        calibState.pendingTripwirePt = pt;
      } else {
        const idx = calibState.tripwiresPx.length + 1;
        calibState.tripwiresPx.push({
          name: `Gate ${idx}`,
          p1: calibState.pendingTripwirePt,
          p2: pt,
        });
        calibState.pendingTripwirePt = null;
        calibState.hoverPt = null;
      }
    }
    drawCalibCanvas();
  });

  calibUndoBtn?.addEventListener("click", () => {
    if (calibState.tool === "road") {
      calibState.roadPts.pop();
      calibState.gridLines = [];
      calibState.reprojErrorM = null;
    } else if (calibState.tool === "zone") {
      calibState.zonePts.pop();
    } else if (calibState.tool === "tripwire") {
      if (calibState.pendingTripwirePt) {
        calibState.pendingTripwirePt = null;
      } else {
        calibState.tripwiresPx.pop();
      }
    }
    if (calibState.img) drawCalibCanvas();
    else updateCalibReadout();
  });

  async function buildCalibPayloadFromVisual() {
    if (calibState.roadPts.length < 4) {
      calibStatus.textContent = "Select 4 clockwise ground road corners first (1 TL -> 2 TR -> 3 BR -> 4 BL).";
      return null;
    }
    const W = Math.max(1, parseFloat(calibWidth.value) || 7.0);
    const L = Math.max(1, parseFloat(calibLength.value) || 20.0);
    const reqBody = {
      pixel_pts: calibState.roadPts.slice(0, 4),
      world_pts: [[0, L], [W, L], [W, 0], [0, 0]],
      zone_pts: calibState.zonePts,
      tripwires_px: calibState.tripwiresPx,
      img_w: calibState.naturalW,
      img_h: calibState.naturalH,
    };

    if (calibApplyBtn) {
      calibApplyBtn.disabled = true;
      calibApplyBtn.textContent = "Solving Homography...";
    }

    let result = null;
    try {
      const resp = await fetch("/api/calibrate-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      result = await resp.json();
    } catch (err) {
      calibStatus.textContent = `Calibration API error (${err.message}). Start api_server.py to solve homography.`;
      return null;
    } finally {
      if (calibApplyBtn) {
        calibApplyBtn.disabled = false;
        calibApplyBtn.textContent = "Build Calibration JSON";
      }
    }

    const payload = {
      pixel_pts: result.pixel_pts || reqBody.pixel_pts,
      world_pts: result.world_pts || reqBody.world_pts,
    };
    if (Array.isArray(result.zone_world) && result.zone_world.length >= 3) {
      payload.zone_world = result.zone_world;
    }
    if (Array.isArray(result.tripwires) && result.tripwires.length) {
      payload.tripwires = result.tripwires;
    }

    calibState.gridLines = Array.isArray(result.grid_lines) ? result.grid_lines : [];
    const rawErr = result.reprojection_error_m ?? result.reproj_error_m ?? result.error_m ?? null;
    calibState.reprojErrorM = rawErr != null && Number.isFinite(Number(rawErr)) ? Number(rawErr) : null;

    calibJson.value = JSON.stringify(payload);
    if (calibState.img) drawCalibCanvas();
    else updateCalibReadout();

    const errStr = calibState.reprojErrorM != null ? `, error ${calibState.reprojErrorM.toFixed(2)} m` : "";
    const gateStr = payload.tripwires?.length ? `, ${payload.tripwires.length} gate(s)` : "";
    const zoneStr = payload.zone_world ? ", zone mapped" : "";
    calibStatus.textContent = `Homography H built (${W} m x ${L} m${errStr}${zoneStr}${gateStr})`;
    return payload;
  }

  calibApplyBtn?.addEventListener("click", async () => {
    setButtonBusy(calibApplyBtn, true, "Building…");
    try {
      const built = await buildCalibPayloadFromVisual();
      if (built) {
        showToast("Homography calibration JSON updated.", "good");
        if (lastUploadMeta && calibRerunBtn) {
          calibRerunBtn.style.display = "inline-flex";
        }
      }
    } finally {
      setButtonBusy(calibApplyBtn, false);
    }
  });

  calibRerunBtn?.addEventListener("click", async () => {
    if (!lastUploadMeta) return;
    let built = null;
    if (calibState.roadPts.length === 4) {
      built = await buildCalibPayloadFromVisual();
    } else if (calibJson.value.trim()) {
      try { built = JSON.parse(calibJson.value); } catch { built = null; }
    }
    if (!built) {
      showToast("Provide 4 valid road corners or valid calibration JSON before re-analyzing.", "warn");
      return;
    }
    setButtonBusy(calibRerunBtn, true, "Queueing…");
    try {
      await launchAnalyzeJob(lastUploadMeta.job_id, lastUploadMeta.filename, built);
    } finally {
      setButtonBusy(calibRerunBtn, false);
    }
  });

  if (calibFile) {
    calibFile.addEventListener("change", async () => {
      if (!calibFile.files.length) return;
      const text = await calibFile.files[0].text();
      try {
        JSON.parse(text);
        calibJson.value = text;
        calibStatus.textContent = `Loaded ${calibFile.files[0].name}`;
        showToast(`Loaded calibration JSON (${calibFile.files[0].name}).`, "good");
      } catch {
        calibStatus.textContent = `Invalid JSON syntax in ${calibFile.files[0].name}`;
        showToast("Selected calibration file is not valid JSON.", "error");
        calibFile.value = "";
      }
    });
  }

  calibClear?.addEventListener("click", () => {
    askInlineConfirm(calibClear, {
      confirmLabel: "Confirm Clear",
      onConfirm: () => {
        calibJson.value = "";
        calibState.roadPts = [];
        calibState.zonePts = [];
        calibState.tripwiresPx = [];
        calibState.pendingTripwirePt = null;
        calibState.hoverPt = null;
        calibState.gridLines = [];
        calibState.reprojErrorM = null;
        if (calibFile) calibFile.value = "";
        if (calibState.img) drawCalibCanvas();
        else updateCalibReadout();
        calibStatus.textContent = "Automatic perspective & class-width auto-scaling enabled";
        showToast("Cleared manual calibration points.", "info");
      },
    });
  });

  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropZone.addEventListener("click", () => fileInput.click());
  root.querySelectorAll("[data-picks]").forEach((btn) => {
    btn.addEventListener("click", () => root.querySelector(`#${btn.dataset.picks}`)?.click());
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
  });

  function updateStageTracker(stageKey) {
    const cur = STAGE_INDEX[stageKey] ?? 0;
    root.querySelectorAll("#pipeline-steps .pstep").forEach((el, idx) => {
      el.classList.toggle("done", idx < cur);
      el.classList.toggle("active", idx === cur);
    });
  }

  function showProgress(step, pct, stageKey = "ingest", sub = "", elapsed = null) {
    const roundedPct = Math.round(pct);
    progressCard.style.display = "block";
    progressTrack?.setAttribute("aria-valuenow", String(Math.max(0, Math.min(100, roundedPct))));
    progressStep.textContent = step;
    progressPct.textContent = `${roundedPct}%`;
    progressBar.style.width = `${Math.max(2, Math.min(100, pct))}%`;
    if (sub) progressSub.textContent = sub;
    if (elapsed != null) progressElapsed.textContent = `${Number(elapsed).toFixed(1)} s`;
    updateStageTracker(stageKey);
  }

  function showError(msg) {
    isUploading = false;
    progressCard.style.display = "none";
    disposeAll(reportContainer);
    reportContainer.innerHTML = `<div role="alert">${callout(`<span class="danger">Pipeline Error:</span> ${esc(msg)}`)}</div>`;
    showToast(msg, "error");
  }

  function uploadWithProgress(file) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append("video", file);
      const t0 = performance.now();

      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable) return;
        const frac = ev.loaded / ev.total;
        const pct = Math.min(12, Math.round(frac * 12));
        const sec = Math.max((performance.now() - t0) / 1000, 0.1);
        const speed = (ev.loaded / (1024 * 1024) / sec).toFixed(1);
        showProgress(
          `Uploading ${file.name} (${Math.round(frac * 100)}%)...`,
          pct,
          "ingest",
          `${fmtBytes(ev.loaded)} / ${fmtBytes(ev.total)} | ${speed} MB/s`,
          sec
        );
      };

      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText);
          if (xhr.status >= 200 && xhr.status < 300 && data.success) resolve(data);
          else reject(new Error(data.error || `Upload HTTP ${xhr.status}`));
        } catch {
          reject(new Error(`Invalid server response (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error while streaming video"));
      xhr.open("POST", "/api/upload");
      if (token()) xhr.setRequestHeader("Authorization", `Bearer ${token()}`);
      xhr.send(formData);
    });
  }

  async function launchAnalyzeJob(jobId, filename, calibration) {
    showProgress("Starting AI detection & conflict analysis...", 14, "detect", `Job ID: ${jobId}`);
    const tripwires = Array.isArray(calibration?.tripwires) ? calibration.tripwires : [];
    const speedLimitKmh = Math.max(10, parseFloat(calibSpeedLimit?.value) || 50);
    const startRes = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_id: jobId,
        filename,
        calibration,
        mode: analysisMode,
        tripwires,
        speed_limit_kmh: speedLimitKmh,
      }),
    });
    const startData = await startRes.json();
    if (!startRes.ok || !startData.started) throw new Error(startData.error || "Failed to queue job");
    pollStatus(startData.job_id);
  }

  async function handleFileUpload(file) {
    if (isUploading) {
      showToast("An upload or pipeline job is already active. Wait for completion before starting another.", "warn");
      return;
    }

    let calibration = null;
    const rawCalib = calibJson?.value?.trim();
    if (rawCalib) {
      try {
        calibration = JSON.parse(rawCalib);
      } catch {
        showError("Invalid calibration JSON syntax. Fix or clear the calibration field before uploading.");
        return;
      }
    }

    isUploading = true;
    if (activeTimer) clearInterval(activeTimer);
    disposeAll(reportContainer);
    reportContainer.innerHTML = "";
    showProgress(`Streaming ${file.name}...`, 2, "ingest", fmtBytes(file.size), 0);

    try {
      if (!calibration && calibState.roadPts.length === 4) {
        calibration = await buildCalibPayloadFromVisual();
      }

      const up = await uploadWithProgress(file);
      lastUploadMeta = { job_id: up.job_id, filename: up.filename };
      await launchAnalyzeJob(up.job_id, up.filename, calibration);
    } catch (err) {
      showError(err.message);
    }
  }

  function pollStatus(jobId) {
    if (activeTimer) clearInterval(activeTimer);
    activeTimer = setInterval(async () => {
      if (!root.isConnected) {
        clearInterval(activeTimer);
        return;
      }
      try {
        const res = await fetch(`/api/status?job_id=${encodeURIComponent(jobId)}`);
        const st = await res.json();

        if (st.status === "processing") {
          showProgress(
            st.step || "Running AI pipeline...",
            st.progress || 15,
            st.stage || "detect",
            `Profile: ${analysisMode}`,
            st.elapsed_s
          );
        } else if (st.status === "completed") {
          clearInterval(activeTimer);
          activeTimer = null;
          isUploading = false;
          showProgress("Finalizing audit report...", 100, "done", "Done", st.elapsed_s);
          showToast("Video conflict audit complete.", "good");
          await fetchReport(jobId);
          loadRecentJobs();
        } else if (st.status === "not_found") {
          clearInterval(activeTimer);
          activeTimer = null;
          isUploading = false;
          showError("The server no longer knows this analysis job. Upload the video again.");
        } else if (st.status === "failed") {
          clearInterval(activeTimer);
          activeTimer = null;
          isUploading = false;
          showError(st.error || "Analysis pipeline failed");
        }
      } catch (err) {
        clearInterval(activeTimer);
        activeTimer = null;
        isUploading = false;
        showError("Lost connection to analysis server: " + err.message);
      }
    }, 500);
  }

  async function fetchReport(jobId) {
    try {
      const res = await fetch(`/api/report?job_id=${encodeURIComponent(jobId)}`);
      const rep = await res.json();
      if (!res.ok) throw new Error(rep.error || "Report not found");
      progressCard.style.display = "none";
      currentReport = rep;
      renderReportHtml(rep);
    } catch (err) {
      showError("Could not load report: " + err.message);
    }
  }

  async function loadRecentJobs() {
    try {
      const res = await fetch("/api/jobs", { cache: "no-store" });
      if (!res.ok) throw new Error("API unavailable");
      const payload = await res.json();

      const jobs = payload.jobs || [];
      recentJobsCache = jobs;
      if (!jobs.length) {
        jobsList.innerHTML = `<p class="caption" style="margin:0">No uploaded videos analyzed yet. Drop a clip on the left to generate your first audit report.</p>`;
        return;
      }
      jobsList.innerHTML = jobs.map((j) => {
        const rating = String(j.overall_rating || j.status || "").toLowerCase();
        const failed = j.status === "failed";
        const unassessed = j.assessment?.status === "not_evaluated";
        const badgeCls = failed ? "high" : unassessed ? "info" : rating.includes("high") ? "high" : rating.includes("med") ? "medium" : j.status === "processing" ? "info" : "good";
        const jScore = j.surrogate_conflict_score ?? j.accident_probability;
        const pctLabel = failed ? "failed" : unassessed ? "not evaluated" : jScore != null ? `${jScore}%` : (j.progress != null ? `${j.progress}%` : "—");
        const isDone = !j.status || j.status === "completed";
        return `
          <div class="job-card-row">
            <button type="button" class="job-item" data-job="${esc(j.job_id)}" data-status="${esc(j.status)}">
              <div style="min-width:0">
                <div class="job-item-title">${esc(cleanDisplayName(j.video_filename || j.job_id))}</div>
                <div class="job-item-meta">${failed ? esc(failedJobLabel(j)) : `${unassessed ? "not assessed" : j.total_conflicts == null ? "analysing" : `${j.total_conflicts} conflicts`} | ${j.analysis_seconds ? `${j.analysis_seconds}s` : (j.status || "ready")}`}</div>
              </div>
              ${pill(badgeCls, pctLabel)}
            </button>
            ${isDone ? `<button type="button" class="btn btn-cyan btn-sm job-studio-btn" data-studio-job="${esc(j.job_id)}" title="Load this analyzed video into the main Studio Dashboard (Overview, Events, Hotspots, What-If, Compare, Evidence)">Load into Studio Dashboard</button>` : ""}
            ${j.status === "processing" ? "" : `<button type="button" class="btn btn-ghost btn-sm job-delete-btn" data-delete-job="${esc(j.job_id)}" title="Delete this analysis, its outputs and its uploaded video">Delete</button>`}
          </div>`;
      }).join("");

      jobsList.querySelectorAll(".job-item").forEach((btn) => {
        btn.addEventListener("click", () => {
          const jid = btn.dataset.job;
          if (btn.dataset.status === "processing") {
            pollStatus(jid);
          } else {
            fetchReport(jid);
          }
        });
      });

      jobsList.querySelectorAll(".job-delete-btn").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          askInlineConfirm(btn, "Confirm Delete", async () => {
            setButtonBusy(btn, true, "Deleting…");
            try {
              const done = await apiRequest(`/api/v1/analyses/${encodeURIComponent(btn.dataset.deleteJob)}`, { method: "DELETE" });
              showToast(done.video_deleted ? "Analysis and uploaded video deleted" : "Analysis deleted; its video was kept", "good");
              await loadRecentJobs();
            } catch (err) {
              setButtonBusy(btn, false);
              showToast(err.message, "error");
            }
          });
        });
      });

      jobsList.querySelectorAll(".job-studio-btn").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const jid = btn.dataset.studioJob;
          if (!jid) return;
          const origTxt = btn.textContent;
          btn.disabled = true;
          btn.textContent = "Loading Studio…";
          try {
            await loadVideoIntoStudio(jid);
            location.hash = "#/overview";
          } catch (err) {
            btn.disabled = false;
            btn.textContent = origTxt;
            showError("Could not load video into Studio: " + err.message);
          }
        });
      });
    } catch {
      jobsList.innerHTML = `<p class="caption" style="margin:0">Start the API server (<code>api_server.py</code>) to unlock live video uploads and audit history.</p>`;
    }
  }

  // ---------- Section 4B Traffic Data Telemetry Renderer ----------
  function renderTrafficTelemetryBody(container, ta, seekAndPlay) {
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

    const flowVal = Math.round(Number(vm.hourly_flow_rate || 0)).toLocaleString("en-US");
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
    const expVal = Math.round(Number(exp.conflicts_per_1k_vehicles ?? 0));

    const counts = cv.counts || {};
    const totalViol = Number(cv.total_violations ?? 0);

    const telemKpis = [
      {
        label: "Total Flow",
        value: `<span class="num">${flowVal} veh/hr</span>`,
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
        value: `<span class="num">${expVal} / 1k veh</span>`,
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
      ? `<div class="table-wrap"><table class="data">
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

    container.querySelectorAll(".viol-row[data-seek]").forEach((btn) => {
      btn.addEventListener("click", () => seekAndPlay(btn.dataset.seek));
    });
  }

  function renderReportHtml(rep) {
    disposeAll(reportContainer);

    const unassessed = rep.assessment?.status === "not_evaluated" ? rep.assessment.reason : null;
    const peakConflictScore = rep.surrogate_conflict_score ?? rep.accident_probability ?? null;
    const isHigh = peakConflictScore >= 60;
    const isMed = peakConflictScore >= 30;
    const isLow = peakConflictScore >= 10;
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
      const rawScore = e.raw_model_score ?? e.rawModelScore;
      const overrideHtml = isOverride
        ? `<div style="margin-top:4px">${pill("medium", rawScore != null ? `Override (raw ${Math.round(rawScore)}%)` : "Physical Override")}</div>`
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
    const initSpeedLimit = rep.traffic_analytics?.speeds_kmh?.speed_limit_kmh ?? (parseFloat(calibSpeedLimit?.value) || 50);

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
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 13h7V4H4v9Zm0 7h7v-5H4v5Zm9 0h7V11h-7v9Zm0-16v5h7V4h-7Z"/></svg>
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
          <div class="evt-note caution">
            <div>
              <b>No crash-tail estimate:</b> ${esc(evt.evt_warning || "not enough data")} (${gpdSamples} independent time-to-collision exceedances).
            </div>
            ${pill("medium", "Not estimable")}
          </div>`}

        <div class="grid c2" style="align-items:start;margin-bottom:20px">
          <div>
            ${sectionHead("AI Annotated HD Video", "Click any event row, violation row, or timeline spike below to jump directly to the incident")}
            <div class="video-frame-wrap">
              <video id="annotated-player" ${token() ? "" : `src="${esc(rep.annotated_video_url)}?t=${Date.now()}"`} controls autoplay loop muted playsinline preload="auto" style="width:100%;max-height:440px;display:block">
                ${token() ? "" : `<source src="${esc(rep.annotated_video_url)}?t=${Date.now()}" type="video/mp4">`}
              </video>
            </div>
            <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                <a id="annotated-download" ${token() ? "" : `href="${esc(rep.annotated_video_url)}"`} download="annotated_${esc(rep.job_id)}.mp4" class="btn btn-secondary btn-sm">
                  <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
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

        <div class="grid c2" style="margin-bottom:20px">
          <div class="panel" style="padding:18px 20px;background:var(--surface-2);box-shadow:none">
            ${sectionHead("Synchronized Risk & TTC Timeline", "Click any point on the curve to jump video playback")}
            <div id="upload-timeline-chart" class="chart" style="height:220px"></div>
          </div>
          <div class="panel" style="padding:18px 20px;background:var(--surface-2);box-shadow:none">
            ${sectionHead("Bird's-Eye-View (BEV) Spatial Paths", "Projected metric trajectories (m) & conflict locations")}
            <div id="upload-bev-chart" class="chart" style="height:220px"></div>
          </div>
        </div>

        <section class="telem-section" id="traffic-telemetry-section">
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
        </section>

        ${otherCompleted.length ? `
          <div class="compare-bar">
            <div>
              <div style="font-size:13.5px;font-weight:700;color:var(--ink)">Before / After Video Audit Comparison</div>
              <div style="font-size:12px;color:var(--muted)">Compare this footage against any previously analyzed clip</div>
            </div>
            <div class="select-wrap" style="min-width:250px">
              <select id="compare-job-select" aria-label="Compare against previous audit">
                <option value="">Select baseline video…</option>
                ${compareOpts}
              </select>
            </div>
            <div class="compare-deltas" id="compare-deltas" style="display:none"></div>
          </div>` : ""}

        ${(rep.events || []).length ? `
          ${sectionHead(
            "Detected Conflict Events",
            "Click any row to seek video to the incident — complete SSM breakdown (Event Window Min TTC vs Instantaneous Frame TTC, MTTC, DRAC, PSD, Delta-V & Measurement Confidence / Uncertainty)",
            `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
              <div class="filter-pills" id="upload-sev-filter" role="group" aria-label="Filter detected conflicts by severity">
                <button type="button" class="fpill on" data-lvl="all" aria-pressed="true">All (${(rep.events || []).length})</button>
                <button type="button" class="fpill" data-lvl="high" aria-pressed="false">High</button>
                <button type="button" class="fpill" data-lvl="medium" aria-pressed="false">Medium</button>
              </div>
              ${searchInput("Search events…")}
            </div>`
          )}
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
          </table></div>
        ` : ""}
      </div>
    `;

    const vid = reportContainer.querySelector("#annotated-player");
    upgradeAllControls(reportContainer);
    const seekAndPlay = (tSec) => {
      if (!vid) return;
      const target = Math.max(0, Number(tSec) - 1.2);
      vid.currentTime = target;
      vid.play().catch(() => {});
      vid.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };

    if (vid) {
      vid.load();
      vid.play().catch(() => {});
    }

    const openCalibFromReport = (targetTool = "road") => {
      root.querySelector("#calib-details").open = true;
      updateCalibTool(targetTool);
      if (!calibState.img) {
        loadVideoFrameForCalib(rep.annotated_video_url, Math.max(0.5, rep.events?.[0]?.time_s || 1.0));
      }
      root.querySelector("#calib-details").scrollIntoView({ behavior: "smooth", block: "nearest" });
    };

    reportContainer.querySelector("#load-active-calib-btn")?.addEventListener("click", () => openCalibFromReport("road"));
    reportContainer.querySelector("#edit-gates-btn")?.addEventListener("click", () => openCalibFromReport("tripwire"));

    // Render Section 4B Traffic Telemetry body
    const telemetryBody = reportContainer.querySelector("#traffic-telemetry-body");
    renderTrafficTelemetryBody(telemetryBody, rep.traffic_analytics, seekAndPlay);

    // Quick "Recalculate Tripwires & Speeds" (< 0.3s without re-running YOLO)
    const reanalyzeBtn = reportContainer.querySelector("#reanalyze-analytics-btn");
    const reanalyzeStatus = reportContainer.querySelector("#reanalyze-status");
    const reportSpeedInput = reportContainer.querySelector("#report-speed-limit");

    reanalyzeBtn?.addEventListener("click", async () => {
      const spdLimit = Math.max(10, parseFloat(reportSpeedInput?.value) || 50);
      let calibObj = null;
      if (calibState.roadPts.length === 4 && (calibState.tripwiresPx.length || calibState.zonePts.length >= 3 || !calibJson?.value?.trim())) {
        calibObj = await buildCalibPayloadFromVisual();
      } else if (calibJson?.value?.trim()) {
        try { calibObj = JSON.parse(calibJson.value); } catch { calibObj = null; }
      }
      const tripwires = Array.isArray(calibObj?.tripwires) ? calibObj.tripwires : [];
      const zoneWorld = calibObj?.zone_world ?? rep.bev_map?.zone ?? null;

      setButtonBusy(reanalyzeBtn, true, "Recalculating…");
      if (reanalyzeStatus) {
        reanalyzeStatus.style.display = "none";
      }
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
        if (currentReport && currentReport.job_id === rep.job_id) {
          currentReport.traffic_analytics = updatedTa;
        }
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

    // Mount Synchronized Timeline Chart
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

    // Mount BEV Spatial Trajectory Map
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
          if (searchBox) searchBox.dispatchEvent(new Event("input"));     // search applies both filters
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
        showError("Could not load report into Studio Dashboard: " + err.message);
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

  loadRecentJobs();

  return () => {
    if (activeTimer) {
      clearInterval(activeTimer);
      activeTimer = null;
    }
  };
}
