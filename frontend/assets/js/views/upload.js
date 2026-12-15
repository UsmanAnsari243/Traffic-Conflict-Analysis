// Video Analysis Studio — Dropzone, Profile Selector, Recent Audits & Pipeline Runner.
// Calibrator and post-run report rendering are modularized into upload_calibrator.js & upload_report.js.
import { token } from "../auth.js";
import { disposeAll } from "../charts.js";
import { loadVideoIntoStudio } from "../data.js";
import { failedJobLabel } from "../job_labels.js";
import { pageHead, callout, sectionHead, pill, esc, cleanDisplayName, upgradeAllControls, showToast, apiRequest, setButtonBusy, askInlineConfirm } from "./ui.js";
import { createCalibratorController } from "./upload_calibrator.js";
import { renderUploadReport } from "./upload_report.js";

const STAGES = [
  { key: "ingest", label: "Upload & Ingest" },
  { key: "detect", label: "YOLO26 + Tracker" },
  { key: "project", label: "Homography" },
  { key: "score", label: "ML Risk & EVT" },
  { key: "render", label: "HD HUD Render" },
];

const STAGE_INDEX = { queue: 0, ingest: 0, detect: 1, project: 2, score: 3, render: 4, done: 5 };

const MODE_LABELS = {
  fast: "Fast (YOLO26n/SOTA + ByteTrack, 640px) — lowest latency turnaround",
  balanced: "Balanced (YOLO26s / Traffic SOTA + BoT-SORT GMC, 832px) — recommended for moving dashcams & CCTV",
  accurate: "SOTA Precision (YOLO26s/l + Horizon-ROI Zoom + BoT-SORT, 960–1280px) — maximum recall on distant vehicles & VRUs",
};

function fmtBytes(bytes) {
  if (!bytes) return "0 MB";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${(bytes / 1024).toFixed(0)} KB`;
}

export function renderUpload(root) {
  let analysisMode = "balanced";
  let currentReport = null;
  let lastUploadMeta = null;
  let recentJobsCache = [];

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
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="6" width="14" height="12" rx="2"/><polygon points="22 8 16 12 22 16 22 8"/></svg>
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

        <details class="disclosure-panel calib-box" id="calib-details" style="margin-bottom:0">
          <summary class="disclosure-summary" style="padding:12px 14px;min-block-size:44px">
            <span class="disclosure-summary-copy">
              <span class="disclosure-title" style="font-size:13.5px">Visual Camera Calibration, Conflict Zone &amp; Virtual Tripwire Gates</span>
              <span class="disclosure-sub">Optional 4-point road homography, conflict box polygon, or counting gates.</span>
            </span>
            <span class="disclosure-badge" id="calib-summary-badge">Optional · Auto perspective</span>
          </summary>

          <div class="disclosure-body" style="padding:12px 14px 14px">
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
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

            <textarea id="calib-json" rows="2" aria-label="Calibration JSON payload" placeholder='{"pixel_pts": [[...]], "world_pts": [[...]], "zone_world": [[...]], "tripwires": [{"name": "Gate 1", "p1": [...], "p2": [...]}]}'></textarea>
          </div>
        </details>

        <details class="disclosure-panel" id="upload-runtime-disclosure" style="margin-top:12px;margin-bottom:0">
          <summary class="disclosure-summary" style="padding:12px 14px;min-block-size:44px">
            <span class="disclosure-summary-copy">
              <span class="disclosure-title" style="font-size:13.5px">Runtime Accelerator &amp; Model Selection</span>
              <span class="disclosure-sub">Detected GPU/CPU tier, precision, ONNX Runtime provider, and active .pt / .joblib risk &amp; detector models.</span>
            </span>
            <span class="disclosure-badge" id="upload-runtime-badge">Checking runtime…</span>
          </summary>
          <div class="disclosure-body" id="upload-runtime-body" style="padding:12px 14px 14px">
            <p class="caption" style="margin:0">Loading hardware &amp; model status…</p>
          </div>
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
  const jobsList = root.querySelector("#jobs-list");
  const progressCard = root.querySelector("#progress-card");
  const progressTrack = root.querySelector("#progress-track");
  const progressStep = root.querySelector("#progress-step");
  const progressSub = root.querySelector("#progress-sub");
  const progressElapsed = root.querySelector("#progress-elapsed");
  const progressPct = root.querySelector("#progress-pct");
  const progressBar = root.querySelector("#progress-bar");
  const reportContainer = root.querySelector("#report-container");
  upgradeAllControls(root);

  let activeTimer = null;
  let isUploading = false;

  const calibrator = createCalibratorController({
    root,
    getLastUploadMeta: () => lastUploadMeta,
    onRerunJob: (jobId, filename, built) => launchAnalyzeJob(jobId, filename, built),
  });

  modeSeg?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-mode]");
    if (!btn) return;
    analysisMode = btn.dataset.mode;
    modeSeg.querySelectorAll("button").forEach((b) => {
      const on = b === btn;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
    if (modeDesc) modeDesc.textContent = MODE_LABELS[analysisMode] || MODE_LABELS.balanced;
  });

  browseBtn?.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput?.click();
  });
  dropZone?.addEventListener("click", () => fileInput?.click());
  root.querySelectorAll("[data-picks]").forEach((btn) => {
    btn.addEventListener("click", () => root.querySelector(`#${btn.dataset.picks}`)?.click());
  });
  dropZone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) handleFileUpload(e.dataTransfer.files[0]);
  });
  fileInput?.addEventListener("change", () => {
    if (fileInput.files?.length) handleFileUpload(fileInput.files[0]);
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
    if (progressCard) progressCard.style.display = "block";
    progressTrack?.setAttribute("aria-valuenow", String(Math.max(0, Math.min(100, roundedPct))));
    if (progressStep) progressStep.textContent = step;
    if (progressPct) progressPct.textContent = `${roundedPct}%`;
    if (progressBar) progressBar.style.width = `${Math.max(2, Math.min(100, pct))}%`;
    if (sub && progressSub) progressSub.textContent = sub;
    if (elapsed != null && progressElapsed) progressElapsed.textContent = `${Number(elapsed).toFixed(1)} s`;
    updateStageTracker(stageKey);
  }

  function showError(msg) {
    isUploading = false;
    if (progressCard) progressCard.style.display = "none";
    if (reportContainer) {
      disposeAll(reportContainer);
      reportContainer.innerHTML = `<div role="alert">${callout(`<span class="danger">Pipeline Error:</span> ${esc(msg)}`)}</div>`;
    }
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
    const speedLimitKmh = calibrator.getSpeedLimitKmh();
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
    const rawCalib = calibrator.getJsonCalibrationText();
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
    if (reportContainer) {
      disposeAll(reportContainer);
      reportContainer.innerHTML = "";
    }
    showProgress(`Streaming ${file.name}...`, 2, "ingest", fmtBytes(file.size), 0);

    try {
      if (!calibration && calibrator.calibState.roadPts.length === 4) {
        calibration = await calibrator.buildCalibPayloadFromVisual();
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

  async function loadUploadRuntimeDiagnostics() {
    const badgeEl = root.querySelector("#upload-runtime-badge");
    const bodyEl = root.querySelector("#upload-runtime-body");
    if (!bodyEl) return;
    try {
      const [hwR, modR] = await Promise.all([
        apiRequest("/api/v1/system/hardware"),
        apiRequest("/api/v1/models"),
      ]);
      if (!root.isConnected) return;
      const hw = hwR.hardware || {};
      const acc = hw.accelerator || {};
      const mods = Array.isArray(modR.models) ? modR.models : [];
      if (!Object.keys(hw).length && !mods.length) {
        if (badgeEl) badgeEl.textContent = "Unavailable";
        bodyEl.innerHTML = `<p class="caption" style="margin:0">Runtime hardware &amp; model probe unavailable.</p>`;
        return;
      }
      const accelStr = String(acc.accelerator || (hw.cuda_available ? "cuda" : hw.mps_available ? "mps" : "cpu")).toUpperCase();
      const gpuTier = String(hw.gpu_tier || acc.tier || (hw.cuda_available ? "cuda" : "cpu")).toUpperCase();
      const vramGb = hw.vram_gb ?? acc.vram_gb ?? 0;
      const precision = String(hw.precision || acc.precision || "float32");
      const ortProv = String(hw.preferred_ort_provider || acc.onnxruntime?.preferred_provider || "CPUExecutionProvider");
      if (badgeEl) {
        badgeEl.textContent = hw.cuda_available
          ? `${accelStr} · ${gpuTier} · ${precision}`
          : `${accelStr} · ${ortProv}`;
      }
      const riskMods = mods.filter((m) => m.model_type === "risk");
      const detMods = mods.filter((m) => m.model_type === "detector");
      bodyEl.innerHTML = `
        <div class="diag-grid" style="margin-bottom:12px">
          <div class="diag-card"><div class="diag-lbl">Accelerator</div><div class="diag-val">${esc(accelStr)} (${esc(gpuTier)})</div><div class="diag-sub">${esc(hw.gpu_name || "CPU-Only")} | ${Number(vramGb) > 0 ? esc(`${vramGb} GB VRAM`) : "No GPU VRAM"}</div></div>
          <div class="diag-card"><div class="diag-lbl">Precision &amp; ORT</div><div class="diag-val">${esc(precision)}</div><div class="diag-sub">ORT: ${esc(ortProv)}</div></div>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:end">
          <div style="min-width:180px;flex:1">
            <label for="upload-risk-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Risk Model (.pt / .joblib)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="upload-risk-model-sel" class="live-input" aria-label="Upload risk model" style="flex:1;min-width:140px">
                ${riskMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="upload-act-risk-btn"${riskMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
          <div style="min-width:180px;flex:1">
            <label for="upload-det-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Detector Model (.pt / .onnx)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="upload-det-model-sel" class="live-input" aria-label="Upload detector model" style="flex:1;min-width:140px">
                ${detMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="upload-act-det-btn"${detMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
        </div>`;

      const bindAct = (btnId, selId) => {
        const btn = bodyEl.querySelector(btnId);
        const sel = bodyEl.querySelector(selId);
        btn?.addEventListener("click", async () => {
          const mid = sel?.value;
          if (!mid) return;
          setButtonBusy(btn, true, "Activating…");
          try {
            await apiRequest("/api/v1/models/activate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model_id: mid }),
            });
            showToast(`Activated model ${mid}`, "good");
            await loadUploadRuntimeDiagnostics();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      };
      bindAct("#upload-act-risk-btn", "#upload-risk-model-sel");
      bindAct("#upload-act-det-btn", "#upload-det-model-sel");
    } catch (err) {
      if (badgeEl) badgeEl.textContent = "Unavailable";
      bodyEl.innerHTML = `<p class="caption" style="margin:0">${esc(err.message || "Hardware & model probe unavailable.")}</p>`;
    }
  }
  loadUploadRuntimeDiagnostics();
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
      if (progressCard) progressCard.style.display = "none";
      currentReport = rep;
      renderUploadReport({
        reportContainer,
        rep,
        recentJobsCache,
        calibrator,
        onReportMutated: (updated) => {
          if (currentReport && currentReport.job_id === updated.job_id) {
            currentReport.traffic_analytics = updated.traffic_analytics;
          }
        },
        showError,
      });
    } catch (err) {
      showError("Could not load report: " + err.message);
    }
  }

  async function loadRecentJobs() {
    if (!jobsList) return;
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

  loadRecentJobs();

  async function loadUploadRuntimeDiagnostics() {
    const badgeEl = root.querySelector("#upload-runtime-badge");
    const bodyEl = root.querySelector("#upload-runtime-body");
    if (!bodyEl) return;
    try {
      const [hwR, modR] = await Promise.all([
        apiRequest("/api/v1/system/hardware"),
        apiRequest("/api/v1/models"),
      ]);
      if (!root.isConnected) return;
      const hw = hwR.hardware || {};
      const acc = hw.accelerator || {};
      const mods = Array.isArray(modR.models) ? modR.models : [];
      if (!Object.keys(hw).length && !mods.length) {
        if (badgeEl) badgeEl.textContent = "Unavailable";
        bodyEl.innerHTML = `<p class="caption" style="margin:0">Runtime hardware &amp; model probe unavailable.</p>`;
        return;
      }
      const accelStr = String(acc.accelerator || (hw.cuda_available ? "cuda" : hw.mps_available ? "mps" : "cpu")).toUpperCase();
      const gpuTier = String(hw.gpu_tier || acc.tier || (hw.cuda_available ? "cuda" : "cpu")).toUpperCase();
      const vramGb = hw.vram_gb ?? acc.vram_gb ?? 0;
      const precision = String(hw.precision || acc.precision || "float32");
      const ortProv = String(hw.preferred_ort_provider || acc.onnxruntime?.preferred_provider || "CPUExecutionProvider");
      if (badgeEl) {
        badgeEl.textContent = hw.cuda_available
          ? `${accelStr} · ${gpuTier} · ${precision}`
          : `${accelStr} · ${ortProv}`;
      }
      const riskMods = mods.filter((m) => m.model_type === "risk");
      const detMods = mods.filter((m) => m.model_type === "detector");
      bodyEl.innerHTML = `
        <div class="diag-grid" style="margin-bottom:12px">
          <div class="diag-card"><div class="diag-lbl">Accelerator</div><div class="diag-val">${esc(accelStr)} (${esc(gpuTier)})</div><div class="diag-sub">${esc(hw.gpu_name || "CPU-Only")} | ${Number(vramGb) > 0 ? esc(`${vramGb} GB VRAM`) : "No GPU VRAM"}</div></div>
          <div class="diag-card"><div class="diag-lbl">Precision &amp; ORT</div><div class="diag-val">${esc(precision)}</div><div class="diag-sub">ORT: ${esc(ortProv)}</div></div>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:end">
          <div style="min-width:180px;flex:1">
            <label for="upload-risk-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Risk Model (.pt / .joblib)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="upload-risk-model-sel" class="live-input" aria-label="Upload risk model" style="flex:1;min-width:140px">
                ${riskMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="upload-act-risk-btn"${riskMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
          <div style="min-width:180px;flex:1">
            <label for="upload-det-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Detector Model (.pt / .onnx)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="upload-det-model-sel" class="live-input" aria-label="Upload detector model" style="flex:1;min-width:140px">
                ${detMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="upload-act-det-btn"${detMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
        </div>`;

      const bindAct = (btnId, selId) => {
        const btn = bodyEl.querySelector(btnId);
        const sel = bodyEl.querySelector(selId);
        btn?.addEventListener("click", async () => {
          const mid = sel?.value;
          if (!mid) return;
          setButtonBusy(btn, true, "Activating…");
          try {
            await apiRequest("/api/v1/models/activate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model_id: mid }),
            });
            showToast(`Activated model ${mid}`, "good");
            await loadUploadRuntimeDiagnostics();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      };
      bindAct("#upload-act-risk-btn", "#upload-risk-model-sel");
      bindAct("#upload-act-det-btn", "#upload-det-model-sel");
    } catch (err) {
      if (badgeEl) badgeEl.textContent = "Unavailable";
      bodyEl.innerHTML = `<p class="caption" style="margin:0">${esc(err.message || "Hardware & model probe unavailable.")}</p>`;
    }
  }
  loadUploadRuntimeDiagnostics();

  return () => {
    if (activeTimer) {
      clearInterval(activeTimer);
      activeTimer = null;
    }
  };
}
