// Live Camera / RTSP / Uploaded Clip Monitor — in-browser MJPEG HUD & 700ms telemetry polling.
import { showStream } from "../auth.js";
import { pageHead, sectionHead, pill, esc, cleanDisplayName, apiRequest, setButtonBusy, showToast, askInlineConfirm, upgradeAllControls } from "./ui.js";

let _pollTimer = null;
let _isStreaming = false;
let _sawRunning = false;   // this viewer's stream has been reported running at least once
let _activeRoot = null;
let _unloadHandler = null;

function resetLiveTelemetry(root, tracksMsg = "Start the stream to list active tracked objects.") {
  if (!root || !root.isConnected) return;
  const fpsEl = root.querySelector("#live-fps");
  const vehEl = root.querySelector("#live-vehicles");
  const egoEl = root.querySelector("#live-ego-speed");
  const alertCountEl = root.querySelector("#live-alert-count");
  const alertsCard = root.querySelector("#live-alerts-card");
  const tracksWrapEl = root.querySelector("#live-tracks-wrap");
  const activeAlertsEl = root.querySelector("#live-active-alerts");

  if (fpsEl) fpsEl.textContent = "0.0";
  if (vehEl) vehEl.textContent = "0";
  if (egoEl) egoEl.textContent = "—";
  if (alertCountEl) {
    alertCountEl.textContent = "0";
    alertCountEl.style.color = "var(--ink)";
  }
  if (alertsCard) {
    alertsCard.style.borderColor = "var(--border)";
    alertsCard.style.background = "var(--surface-2)";
  }
  if (tracksWrapEl) {
    tracksWrapEl.innerHTML = `<p class="caption" style="margin:0">${esc(tracksMsg)}</p>`;
  }
  if (activeAlertsEl) {
    activeAlertsEl.style.display = "none";
    activeAlertsEl.innerHTML = "";
  }
}

function setIdleUi(root, statusText = "Idle", statusCls = "info", noteText = "") {
  if (!root || !root.isConnected) return;
  const startBtn = root.querySelector("#live-start-btn");
  const stopBtn = root.querySelector("#live-stop-btn");
  const stateSlot = root.querySelector("#live-state-pill");
  const placeholder = root.querySelector("#live-placeholder");
  const phTitle = root.querySelector("#live-placeholder-title") || placeholder?.querySelector(".live-placeholder-title");
  const phSub = root.querySelector("#live-placeholder-sub") || placeholder?.querySelector(".live-placeholder-sub");
  const img = root.querySelector("#live-stream-img");
  const noteEl = root.querySelector("#live-note");

  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
  if (stateSlot) stateSlot.innerHTML = pill(statusCls, statusText);
  if (img) {
    img.removeAttribute("src");
    img.style.display = "none";
  }
  if (placeholder) {
    placeholder.style.display = "flex";
    const isErr = statusCls === "high";
    placeholder.classList.toggle("live-placeholder--error", isErr);
    if (phTitle) {
      phTitle.textContent = isErr
        ? "Stream unavailable"
        : statusText === "Ended"
          ? "Stream ended"
          : "Stream ready";
    }
    if (phSub) {
      phSub.textContent = isErr
        ? (noteText || "Live stream closed or unreachable.")
        : statusText === "Ended"
          ? (noteText || "The stream ended.")
          : (noteText || "Select a source above and press Start Stream to monitor live detections, speeds, and distances.");
    }
  }
  if (statusCls === "high" || statusText === "Ended" || statusText === "Stopped") {
    const tracksMsg = statusCls === "high"
      ? "Stream offline — no active tracked objects."
      : statusText === "Ended"
        ? "Stream ended — no active tracked objects."
        : "Start the stream to list active tracked objects.";
    resetLiveTelemetry(root, tracksMsg);
  }
  if (noteEl) {
    noteEl.style.display = noteText ? "block" : "none";
    noteEl.textContent = noteText;
  }
}

let _stopStream = () => {};

export async function stopLiveStream({ silent = false } = {}) {
  _stopStream();
  const wasStreaming = _isStreaming;
  _isStreaming = false;
  if (_pollTimer) {
    clearInterval(_pollTimer);
    _pollTimer = null;
  }
  if (_unloadHandler) {
    window.removeEventListener("pagehide", _unloadHandler);
    _unloadHandler = null;
  }
  if (_activeRoot) {
    const img = _activeRoot.querySelector("#live-stream-img");
    if (img) {
      img.removeAttribute("src");
      img.style.display = "none";
    }
    if (!silent) {
      setIdleUi(_activeRoot, "Stopped", "info");
    }
  }
  if (wasStreaming) {
    try {
      await fetch("/api/live-stop", { method: "POST", keepalive: true });
    } catch { /* server may already be stopped */ }
  }
}

export function renderLive(root) {
  _activeRoot = root;
  let trackerProfile = "balanced";

  root.innerHTML = `
    ${pageHead(
      "Live Stream Monitor",
      "Real-time MJPEG traffic conflict detection with optical-flow odometry, stabilized road-user classes, speeds, distances & near-miss alerts."
    )}

    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        "Stream Configuration",
        "Choose a live camera, RTSP feed, or uploaded video and select a tracking profile."
      )}
      <div class="live-controls">
        <div class="live-field">
          <label for="live-source-mode">Video Source</label>
          <div class="select-wrap">
            <select id="live-source-mode" aria-label="Live video source">
              <option value="uploaded">Uploaded Video Clip</option>
              <option value="webcam">Local Webcam (0)</option>
              <option value="custom">RTSP URL / Custom Path</option>
            </select>
          </div>
        </div>

        <div class="live-field live-field-wide" id="live-uploaded-wrap" style="display:flex">
          <label for="live-uploaded-select">Uploaded Footage</label>
          <div class="select-wrap">
            <select id="live-uploaded-select" aria-label="Select uploaded video"></select>
          </div>
        </div>

        <div class="live-field live-field-wide" id="live-custom-wrap" style="display:none">
          <label for="live-custom-source">Stream URL, Path, or Camera Index</label>
          <input type="text" id="live-custom-source" class="live-input" placeholder="rtsp://camera-ip/stream or data/raw/videos/clip.mp4" />
        </div>

        <div class="live-field">
          <span class="live-field-lbl" id="live-profile-lbl">Detector &amp; Tracker Profile</span>
          <div class="seg" id="live-profile-seg" role="group" aria-labelledby="live-profile-lbl">
            <button type="button" data-profile="fast" aria-pressed="false">Fast</button>
            <button type="button" data-profile="balanced" class="on" aria-pressed="true">Balanced BoT-SORT</button>
            <button type="button" data-profile="accurate" aria-pressed="false">SOTA Multi-Scale</button>
          </div>
        </div>

        <label style="display:flex;align-items:center;gap:7px;font-size:12.5px;color:var(--muted);padding-bottom:7px;cursor:pointer">
          <input type="checkbox" id="live-loop-chk" checked />
          Loop file clip
        </label>

        <div class="live-actions">
          <button type="button" class="btn btn-primary" id="live-start-btn">Start Stream</button>
          <button type="button" class="btn btn-secondary" id="live-stop-btn" disabled>Stop Stream</button>
          <span id="live-state-pill">${pill("info", "Idle")}</span>
        </div>
      </div>
      <div id="live-note" class="live-note" style="display:none" role="status"></div>
      <details class="disclosure-panel" id="live-runtime-disclosure" style="margin-top:12px;margin-bottom:0">
        <summary class="disclosure-summary" style="padding:10px 14px;min-block-size:44px">
          <span class="disclosure-summary-copy">
            <span class="disclosure-title" style="font-size:13.5px">Runtime Accelerator &amp; Active Model Diagnostics</span>
            <span class="disclosure-sub">Detected GPU/CPU tier, precision, ONNX Runtime provider, and active .pt / .joblib risk &amp; detector models.</span>
          </span>
          <span class="disclosure-badge" id="live-runtime-badge">Checking runtime…</span>
        </summary>
        <div class="disclosure-body" id="live-runtime-body" style="padding:12px 14px">
          <p class="caption" style="margin:0">Loading hardware &amp; model registry…</p>
        </div>
      </details>
    </section>

    <div class="grid c32" style="align-items:start">
      <section class="panel pad-lg">
        ${sectionHead("Live Annotated HUD", "Real-time vehicle categories, speeds (km/h), distances (m), camera ego speed & trajectory tails.")}
        <div class="video-frame-wrap live-stage">
          <div id="live-placeholder" class="live-placeholder">
            <svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="2" y="6" width="14" height="12" rx="2"/>
              <path d="m22 8-6 4 6 4V8Z"/>
            </svg>
            <p id="live-placeholder-title" class="live-placeholder-title">Stream ready</p>
            <p id="live-placeholder-sub" class="live-placeholder-sub">Select a source above and press <b>Start Stream</b> to monitor live detections, speeds, and distances.</p>
          </div>
          <img id="live-stream-img" alt="Live annotated traffic conflict video stream" style="width:100%;max-height:520px;display:none;object-fit:contain" />
        </div>
        <div class="live-stage-foot">
          <span id="live-meta-line" class="num" style="font-size:12px;color:var(--muted)">Waiting to start stream</span>
        </div>
      </section>

      <div class="col">
        <section class="panel">
          ${sectionHead("Live Telemetry", "Polled every 700 ms from the active inference worker.")}
          <div class="live-metrics-grid" style="grid-template-columns:repeat(2, minmax(0, 1fr))">
            <div class="tcard">
              <div class="tcard-lbl">Stream FPS</div>
              <div class="tcard-val num" id="live-fps">0.0</div>
            </div>
            <div class="tcard">
              <div class="tcard-lbl">Tracked Users</div>
              <div class="tcard-val num" id="live-vehicles">0</div>
            </div>
            <div class="tcard">
              <div class="tcard-lbl">Host / Ego Speed</div>
              <div class="tcard-val num" id="live-ego-speed">—</div>
            </div>
            <div class="tcard" id="live-alerts-card">
              <div class="tcard-lbl">Active Alerts</div>
              <div class="tcard-val num" id="live-alert-count">0</div>
            </div>
          </div>
        </section>

        <section class="panel">
          ${sectionHead("Tracked Objects", "Live category, ground speed & distance per road user.")}
          <div id="live-tracks-wrap" style="max-height:220px;overflow-y:auto">
            <p class="caption" style="margin:0">Start the stream to list active tracked objects.</p>
          </div>
        </section>

        <section class="panel">
          ${sectionHead("Active Predictive Warnings & Lifecycle", "Stateful developing, warning, and critical hazards with confidence & acknowledge controls.")}
          <div id="live-active-alerts" class="live-alert-pills" style="display:none;margin-bottom:10px"></div>
          <div id="live-recent-list" class="live-recent-list">
            <p class="caption" style="margin:0">Start the stream to populate near-miss rows.</p>
          </div>
          <details class="disclosure-inline" id="live-warnings-disclosure">
            <summary>Persisted warning history <span class="disclosure-badge" id="live-v1-warn-badge">0 stored</span></summary>
            <div class="disclosure-inline-body">
              <div id="live-v1-warnings" class="viol-list"></div>
            </div>
          </details>
        </section>
      </div>
    </div>

    <section class="panel pad-lg" style="margin-top:20px">
      ${sectionHead("Registered Cameras & Independent Multi-Camera Isolation", "Manage independent LAN/RTSP/file camera entities cleanly in SQLite (blocked from private-network SSRF unless registered explicitly).")}
      <div class="live-controls" style="margin-bottom:12px">
        <div class="live-field"><label for="cam-reg-name">Camera Name</label><input id="cam-reg-name" class="live-input" placeholder="e.g. North Junction Cam 1" /></div>
        <div class="live-field live-field-wide"><label for="cam-reg-uri">Stream URI / File Path</label><input id="cam-reg-uri" class="live-input" placeholder="data/raw/videos/traffic_corridor_clip.mp4 or rtsp://192.168.1.50/stream" /></div>
        <button type="button" class="btn btn-secondary" id="cam-reg-btn">Register Camera</button>
      </div>
      <details class="disclosure-inline" id="cam-reg-adv-disclosure" style="margin-bottom:12px">
        <summary>Advanced network options</summary>
        <div class="disclosure-inline-body">
          <label style="display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted)"><input type="checkbox" id="cam-reg-priv" /> Private network camera (server setting also needed)</label>
        </div>
      </details>
      <div id="cam-registry-list"><p class="caption">Loading registered cameras…</p></div>
    </section>
  `;

  const sourceModeSel = root.querySelector("#live-source-mode");
  const uploadedWrap = root.querySelector("#live-uploaded-wrap");
  const uploadedSel = root.querySelector("#live-uploaded-select");
  const customWrap = root.querySelector("#live-custom-wrap");
  const customInput = root.querySelector("#live-custom-source");
  const loopChk = root.querySelector("#live-loop-chk");
  const profileSeg = root.querySelector("#live-profile-seg");
  const startBtn = root.querySelector("#live-start-btn");
  const stopBtn = root.querySelector("#live-stop-btn");
  const stateSlot = root.querySelector("#live-state-pill");
  const noteEl = root.querySelector("#live-note");
  const placeholder = root.querySelector("#live-placeholder");
  const streamImg = root.querySelector("#live-stream-img");
  const metaLine = root.querySelector("#live-meta-line");

  const fpsEl = root.querySelector("#live-fps");
  const vehEl = root.querySelector("#live-vehicles");
  const egoEl = root.querySelector("#live-ego-speed");
  const alertCountEl = root.querySelector("#live-alert-count");
  const alertsCard = root.querySelector("#live-alerts-card");
  const tracksWrapEl = root.querySelector("#live-tracks-wrap");
  const activeAlertsEl = root.querySelector("#live-active-alerts");
  const recentListEl = root.querySelector("#live-recent-list");

  async function loadUploadedClips() {
    if (!uploadedSel) return;
    try {
      const res = await fetch("/api/jobs", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const list = Array.isArray(data.live_videos) ? data.live_videos : [];
      if (!list.length) {
        uploadedSel.innerHTML = `<option value="">No uploaded clips found (upload on Analyze Video first)</option>`;
      } else {
        uploadedSel.innerHTML = list.map((rel) => {
          const base = cleanDisplayName(rel.split("/").pop() || rel);
          return `<option value="${esc(rel)}">${esc(base)}</option>`;
        }).join("");
      }
      upgradeAllControls(uploadedSel.parentElement || uploadedSel);
    } catch {
      uploadedSel.innerHTML = `<option value="">Could not load uploaded clips</option>`;
    }
  }
  loadUploadedClips();

  async function loadLiveRuntimeDiagnostics() {
    const badgeEl = root.querySelector("#live-runtime-badge");
    const bodyEl = root.querySelector("#live-runtime-body");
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
            <label for="live-risk-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Risk Model (.pt / .joblib)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="live-risk-model-sel" class="live-input" aria-label="Live risk model" style="flex:1;min-width:140px">
                ${riskMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="live-act-risk-btn"${riskMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
          <div style="min-width:180px;flex:1">
            <label for="live-det-model-sel" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Detector Model (.pt / .onnx)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="live-det-model-sel" class="live-input" aria-label="Live detector model" style="flex:1;min-width:140px">
                ${detMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">Default</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="live-act-det-btn"${detMods.length ? "" : " disabled"}>Activate</button>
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
            await loadLiveRuntimeDiagnostics();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      };
      bindAct("#live-act-risk-btn", "#live-risk-model-sel");
      bindAct("#live-act-det-btn", "#live-det-model-sel");
    } catch (err) {
      if (badgeEl) badgeEl.textContent = "Unavailable";
      bodyEl.innerHTML = `<p class="caption" style="margin:0">${esc(err.message || "Hardware & model probe unavailable.")}</p>`;
    }
  }
  loadLiveRuntimeDiagnostics();

  const camRegList = root.querySelector("#cam-registry-list");
  let viewedCamera = null;
  let viewTimer = null;

  function closeCameraView(message = "", failed = false) {
    _stopStream();
    viewedCamera = null;
    clearInterval(viewTimer);
    if (root.isConnected) setIdleUi(root, failed ? "Offline" : "Stopped", failed ? "high" : "info", message);
  }

  async function viewCamera(cameraId) {
    await stopLiveStream({ silent: true });          // the one HUD shows either stream, not both
    if (!streamImg) return;
    viewedCamera = cameraId;
    streamImg.onload = null;
    streamImg.onerror = () => closeCameraView(`Could not show camera ${cameraId}. Its state is listed below.`, true);
    if (placeholder) placeholder.style.display = "none";
    streamImg.style.display = "block";
    _stopStream = showStream(streamImg, `/api/v1/cameras/${encodeURIComponent(cameraId)}/stream?loop=1&t=${Date.now()}`);
    if (metaLine) metaLine.textContent = `Camera ${cameraId}`;
    clearInterval(viewTimer);
    viewTimer = setInterval(() => {
      if (!root.isConnected) clearInterval(viewTimer);
      else if (!camRegList?.contains(document.activeElement)) loadCamerasAndWarnings();   // keep focus steady
    }, 5000);
  }
  async function loadCamerasAndWarnings() {
    try {
      const [camR, warnR] = await Promise.all([
        apiRequest("/api/v1/cameras"),
        apiRequest("/api/v1/warnings?limit=15"),
      ]);
      const cams = camR.cameras || [];
      // the MJPEG <img> keeps its last frame when a camera fails, so say what happened
      const shown = cams.find((c) => (c.camera_id || c.id) === viewedCamera);
      if (shown && (shown.state || shown.status) === "failed") {
        closeCameraView(`Camera ${viewedCamera} failed: ${shown.error || "see the server log"}`, true);
      }
      if (camRegList) {
        camRegList.innerHTML = cams.length ? `
          <div class="table-wrap"><table class="data" aria-label="Registered multi-camera sources">
            <thead><tr><th>Camera ID</th><th>Name</th><th>Source</th><th>State</th><th>FPS / Latency</th><th>Actions</th></tr></thead>
            <tbody>
              ${cams.map((c) => {
                const cid = c.camera_id || c.id;
                const st = c.state || c.status || "configured";
                return `<tr>
                  <td class="num">${esc(cid)}</td>
                  <td class="strong">${esc(c.name || cid)}</td>
                  <td>${esc(c.source || c.source_uri || "")}</td>
                  <td>${pill(st === "running" ? "good" : st === "failed" ? "high" : "info", st)}</td>
                  <td class="num">${c.processing_fps != null ? `${c.processing_fps} fps | ${c.frame_age_ms ?? 0}ms age` : "—"}</td>
                  <td>
                    <div style="display:flex;gap:6px;flex-wrap:wrap">
                      <button type="button" class="btn btn-secondary btn-sm cam-start-btn" data-id="${esc(cid)}">Start v1 Feed</button>
                      <button type="button" class="btn btn-secondary btn-sm cam-stop-btn" data-id="${esc(cid)}">Stop</button>
                      <button type="button" class="btn btn-ghost btn-sm cam-del-btn" data-id="${esc(cid)}">Delete</button>
                    </div>
                  </td>
                </tr>`;
              }).join("")}
            </tbody>
          </table></div>` : `<p class="caption">No registered persistent cameras yet.</p>`;

        camRegList.querySelectorAll(".cam-start-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            setButtonBusy(b, true, "Starting…");
            try {
              await apiRequest(`/api/v1/cameras/${encodeURIComponent(b.dataset.id)}/start`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ loop: true }),
              });
              showToast(`Started camera session ${b.dataset.id}`, "good");
              viewCamera(b.dataset.id);
              await loadCamerasAndWarnings();
            } catch (err) {
              showToast(err.message, "error");
              setButtonBusy(b, false);
            }
          });
        });
        camRegList.querySelectorAll(".cam-stop-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            setButtonBusy(b, true, "Stopping…");
            try {
              await apiRequest(`/api/v1/cameras/${encodeURIComponent(b.dataset.id)}/stop`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: "{}",
              });
              showToast(`Stopped camera ${b.dataset.id}`, "info");
              if (viewedCamera === b.dataset.id) closeCameraView("Camera stopped.");
              await loadCamerasAndWarnings();
            } catch (err) {
              showToast(err.message, "error");
              setButtonBusy(b, false);
            }
          });
        });
        camRegList.querySelectorAll(".cam-del-btn").forEach((b) => {
          b.addEventListener("click", () => {
            askInlineConfirm(b, "Confirm Delete", async () => {
              setButtonBusy(b, true, "Deleting…");
              try {
                await apiRequest(`/api/v1/cameras/${encodeURIComponent(b.dataset.id)}`, { method: "DELETE" });
                showToast(`Removed camera ${b.dataset.id}`, "info");
                await loadCamerasAndWarnings();
              } catch (err) {
                showToast(err.message, "error");
                setButtonBusy(b, false);
              }
            });
          });
        });
      }

      const v1Warns = root.querySelector("#live-v1-warnings");
      const warnBadge = root.querySelector("#live-v1-warn-badge");
      const warns = warnR.warnings || [];
      if (warnBadge) warnBadge.textContent = `${warns.length} stored`;
      if (v1Warns) {
        v1Warns.innerHTML = warns.length
          ? warns.slice(0, 5).map((w) => `
              <div class="viol-row">
                <div class="viol-row-top">
                  <span class="strong">${esc(w.event_type)} (#${w.track_a} vs #${w.track_b})</span>
                  <span>${pill(w.state === "critical" ? "high" : "medium", `${w.state} · ${w.risk_score}%`)}</span>
                </div>
                <div class="viol-row-detail">${w.confidence != null ? `Confidence ${(Number(w.confidence) * 100).toFixed(0)}%` : "Confidence not measured"} | ${w.uncertainty_m != null ? `±${Number(w.uncertainty_m).toFixed(2)} m` : "uncertainty not measured"}
                  <button type="button" class="btn btn-secondary btn-sm live-ack-btn" data-id="${esc(w.warning_id)}" style="margin-left:8px">Acknowledge</button>
                </div>
              </div>
            `).join("")
          : `<p class="caption" style="margin:0">No persisted active multi-camera warnings.</p>`;

        v1Warns.querySelectorAll(".live-ack-btn").forEach((b) => {
          b.addEventListener("click", async () => {
            setButtonBusy(b, true, "Acking…");
            try {
              await apiRequest(`/api/v1/warnings/${encodeURIComponent(b.dataset.id)}/ack`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: "{}",
              });
              showToast(`Warning ${b.dataset.id} acknowledged`, "good");
              await loadCamerasAndWarnings();
            } catch (err) {
              showToast(err.message, "error");
              setButtonBusy(b, false);
            }
          });
        });
      }
    } catch (err) {
      if (camRegList) camRegList.innerHTML = `<p class="caption" role="status">Could not load cameras and warnings: ${esc(err.message)}</p>`;
    }
  }
  loadCamerasAndWarnings();

  root.querySelector("#cam-reg-btn")?.addEventListener("click", async (e) => {
    const regBtn = e.currentTarget;
    const nameEl = root.querySelector("#cam-reg-name");
    const uriEl = root.querySelector("#cam-reg-uri");
    const privEl = root.querySelector("#cam-reg-priv");
    const name = nameEl?.value.trim() || "Traffic Camera";
    const uri = uriEl?.value.trim();
    const allowPriv = Boolean(privEl?.checked);
    if (!uri) {
      if (noteEl) {
        noteEl.style.display = "block";
        noteEl.textContent = "Enter a video path inside data/ or RTSP/HTTP stream URI before registering.";
      }
      uriEl?.focus();
      return;
    }
    setButtonBusy(regBtn, true, "Registering…");
    try {
      await apiRequest("/api/v1/cameras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, source_uri: uri, allow_private_network: allowPriv, profile: trackerProfile }),
      });
      if (nameEl) nameEl.value = "";
      if (uriEl) uriEl.value = "";
      if (noteEl) noteEl.style.display = "none";
      showToast(`Registered camera "${name}"`, "good");
      await loadCamerasAndWarnings();
    } catch (err) {
      if (noteEl) {
        noteEl.style.display = "block";
        noteEl.textContent = `Camera registration rejected: ${err.message}`;
      }
      showToast(err.message, "error");
    } finally {
      setButtonBusy(regBtn, false);
    }
  });

  sourceModeSel?.addEventListener("change", () => {
    const val = sourceModeSel.value;
    if (customWrap) customWrap.style.display = val === "custom" ? "flex" : "none";
    if (uploadedWrap) uploadedWrap.style.display = val === "uploaded" ? "flex" : "none";
    if (val === "uploaded") loadUploadedClips();
  });

  profileSeg?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-profile]");
    if (!btn) return;
    trackerProfile = btn.dataset.profile;
    profileSeg.querySelectorAll("button").forEach((b) => {
      const on = b === btn;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
  });

  function resolveSource() {
    const mode = sourceModeSel?.value || "uploaded";
    if (mode === "webcam") return "0";
    if (mode === "custom") return (customInput?.value || "").trim();
    return (uploadedSel?.value || "").trim();
  }

  function renderTelemetry(data) {
    if (!root.isConnected || !data) return;
    const fps = Number(data.fps ?? data.current_fps ?? 0);
    const rawVeh = data.vehicles ?? data.vehicle_count ?? data.tracked_vehicles ?? data.active_vehicles ?? 0;
    const vehCount = Array.isArray(rawVeh) ? rawVeh.length : Number(rawVeh || 0);
    const tracksList = Array.isArray(data.tracks) ? data.tracks : [];
    const egoKmh = data.ego_speed_kmh != null && Number.isFinite(Number(data.ego_speed_kmh))
      ? Number(data.ego_speed_kmh)
      : null;
    const recentRows = Array.isArray(data.recent_conflicts)
      ? data.recent_conflicts
      : Array.isArray(data.recent)
        ? data.recent
        : Array.isArray(data.history)
          ? data.history
          : [];
    const frameNo = data.frame ?? data.frame_count ?? data.frames ?? null;
    const alertCount = typeof data.alerts === "number"
      ? data.alerts
      : Array.isArray(data.active_alerts)
        ? data.active_alerts.length
        : Array.isArray(data.alerts)
          ? data.alerts.length
          : 0;
    const activeAlerts = Array.isArray(data.active_alerts)
      ? data.active_alerts
      : Array.isArray(data.alerts)
        ? data.alerts
        : Array.isArray(data.conflicts)
          ? data.conflicts
          : alertCount > 0
            ? recentRows.filter((c) => frameNo == null || c.frame == null || c.frame === frameNo).slice(0, alertCount)
            : [];

    if (fpsEl) fpsEl.textContent = Number.isFinite(fps) ? fps.toFixed(1) : "0.0";
    if (vehEl) vehEl.textContent = String(vehCount);
    if (egoEl) egoEl.textContent = egoKmh == null ? "—" : `${egoKmh.toFixed(0)} km/h`;
    if (alertCountEl) {
      alertCountEl.textContent = String(alertCount);
      alertCountEl.style.color = alertCount > 0 ? "var(--high)" : "var(--ink)";
    }
    if (alertsCard) {
      alertsCard.style.borderColor = alertCount > 0 ? "var(--high-border)" : "var(--border)";
      alertsCard.style.background = alertCount > 0 ? "var(--high-soft)" : "var(--surface-2)";
    }

    const devLabel = data.device ? ` | Device: ${data.device}` : "";
    const trkName = data.tracker || data.mode || "";
    const trkLabel = trkName ? ` | Model: ${trkName}` : "";
    if (metaLine && _isStreaming) {
      metaLine.textContent = `Source: ${data.source ?? resolveSource()}${trkLabel}${devLabel}${frameNo != null ? ` | Frame ${frameNo}` : ""}`;
    }

    const isRunning = data.running ?? data.active;
    // an MJPEG <img> gets no event when the server ends the stream, so telemetry has to tell us
    if (isRunning === true) _sawRunning = true;
    else if (isRunning === false && _isStreaming && _sawRunning) {
      const failed = Boolean(data.error);
      setIdleUi(root, failed ? "Offline" : "Ended", failed ? "high" : "info",
        failed ? `Stream error: ${data.error}` : "The stream ended.");
      stopLiveStream({ silent: true });
      return;
    }
    if (data.error) {
      if (noteEl) {
        noteEl.style.display = "block";
        noteEl.textContent = `Stream error: ${data.error}`;
      }
      if (stateSlot) stateSlot.innerHTML = pill("high", "Error");
    } else if (_isStreaming && isRunning !== false && stateSlot) {
      stateSlot.innerHTML = pill("good", "Live");
    }

    if (tracksWrapEl) {
      if (!tracksList.length) {
        tracksWrapEl.innerHTML = `<p class="caption" style="margin:0">No active vehicles/VRUs inside calibrated horizon right now.</p>`;
      } else {
        tracksWrapEl.innerHTML = `
          <div class="table-wrap"><table class="data num" aria-label="Tracked live road users" style="font-size:12px">
            <thead>
              <tr><th>ID</th><th>Category</th><th class="num">Speed</th><th class="num">Distance</th><th>Risk</th></tr>
            </thead>
            <tbody>
              ${tracksList.slice(0, 10).map((t) => {
                const lvl = String(t.level || "not_evaluated").toLowerCase();
                const spd = t.speed_kmh != null && Number.isFinite(Number(t.speed_kmh)) ? `${Math.round(Number(t.speed_kmh))} km/h` : "—";
                const dist = Number(t.distance_m || 0) > 0 ? `${Number(t.distance_m).toFixed(1)} m` : "—";
                const clsLabel = String(t.cls || "unknown").replace(/\b\w/g, (ch) => ch.toUpperCase());
                return `<tr>
                  <td class="strong">#${esc(t.id)}</td>
                  <td>${esc(clsLabel)}</td>
                  <td class="num">${esc(spd)}</td>
                  <td class="num">${esc(dist)}</td>
                  <td>${t.risk == null ? pill("info", "not evaluated") : pill(lvl, `${lvl.toUpperCase()} · ${Math.round(Number(t.risk))}%`)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table></div>`;
      }
    }

    if (activeAlertsEl) {
      if (!activeAlerts.length) {
        activeAlertsEl.style.display = "none";
        activeAlertsEl.innerHTML = "";
      } else {
        activeAlertsEl.style.display = "flex";
        activeAlertsEl.innerHTML = activeAlerts.map((a) => {
          const lvl = String(a.level || a.risk_level || "medium").toLowerCase();
          const idA = a.id_a ?? a.track_a ?? "?";
          const idB = a.id_b ?? a.track_b ?? "?";
          const risk = a.risk != null ? Math.round(Number(a.risk)) : (a.risk_score != null ? Math.round(Number(a.risk_score)) : "—");
          const ttcVal = a.ttc != null && Number.isFinite(Number(a.ttc)) ? `${Number(a.ttc).toFixed(1)}s TTC` : "";
          const vru = a.vru_involved ? "VRU " : "";
          return pill(lvl, `${vru}#${idA} vs #${idB} | ${risk}%${ttcVal ? ` | ${ttcVal}` : ""}`);
        }).join("");
      }
    }

    if (recentListEl) {
      if (!recentRows.length) {
        recentListEl.innerHTML = `<p class="caption" style="margin:0">No near-miss conflicts detected yet in this session.</p>`;
      } else {
        recentListEl.innerHTML = recentRows.slice(0, 10).map((c) => {
          const lvl = String(c.level || c.risk_level || "medium").toLowerCase();
          const idA = c.id_a ?? c.track_a ?? "?";
          const idB = c.id_b ?? c.track_b ?? "?";
          const risk = c.risk != null ? Math.round(Number(c.risk)) : (c.risk_score != null ? Math.round(Number(c.risk_score)) : "—");
          const ttcStr = c.ttc != null && Number.isFinite(Number(c.ttc)) ? `${Number(c.ttc).toFixed(2)} s` : "—";
          const distStr = c.distance != null && Number.isFinite(Number(c.distance)) ? `${Number(c.distance).toFixed(1)} m` : "—";
          const dvStr = c.delta_v_kmh != null && Number.isFinite(Number(c.delta_v_kmh)) ? `${Math.round(Number(c.delta_v_kmh))} km/h` : "";
          const timeStr = c.timestamp_s != null ? `${Number(c.timestamp_s).toFixed(1)}s` : (c.time_s != null ? `${Number(c.time_s).toFixed(1)}s` : (c.frame != null ? `F${c.frame}` : "Live"));
          const ctype = c.conflict_type ? ` | ${c.conflict_type}` : "";
          return `
            <div class="live-conflict-row">
              <div class="live-conflict-top">
                <span class="strong">#${esc(idA)} vs #${esc(idB)}${esc(ctype)}</span>
                ${pill(lvl, `${risk}% ${lvl.toUpperCase()}`)}
              </div>
              <div class="live-conflict-meta num">
                <span>${esc(timeStr)}</span>
                <span>TTC ${esc(ttcStr)}</span>
                <span>Gap ${esc(distStr)}</span>
                ${dvStr ? `<span>dV ${esc(dvStr)}</span>` : ""}
                ${c.vru_involved ? `<span class="cls-chip vru" style="padding:1px 7px;font-size:10.5px">VRU</span>` : ""}
              </div>
            </div>`;
        }).join("");
      }
    }
  }

  async function pollTelemetry() {
    if (!root.isConnected || !_isStreaming) {
      if (!root.isConnected) await stopLiveStream({ silent: true });
      return;
    }
    try {
      const res = await fetch("/api/live-telemetry", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (_isStreaming && root.isConnected) renderTelemetry(data);
    } catch {
      if (_isStreaming && root.isConnected && noteEl) {
        noteEl.style.display = "block";
        noteEl.textContent = "Waiting for live telemetry endpoint (/api/live-telemetry)...";
      }
    }
  }

  startBtn?.addEventListener("click", async () => {
    viewedCamera = null;
    clearInterval(viewTimer);
    const src = resolveSource();
    if (!src) {
      if (noteEl) {
        noteEl.style.display = "block";
        noteEl.textContent = "Select a valid clip or enter an RTSP URL / video path first.";
      }
      return;
    }

    await stopLiveStream({ silent: true });
    _isStreaming = true;
    _sawRunning = false;

    if (startBtn) startBtn.disabled = true;
    if (stopBtn) stopBtn.disabled = false;
    if (noteEl) noteEl.style.display = "none";
    if (stateSlot) stateSlot.innerHTML = pill("info", "Connecting");
    if (placeholder) placeholder.style.display = "none";

    const trackerAlgo = trackerProfile === "fast" ? "bytetrack" : "botsort";
    const loopVal = loopChk?.checked ? "1" : "0";
    const url = `/api/live-stream?source=${encodeURIComponent(src)}&mode=${encodeURIComponent(trackerProfile)}&profile=${encodeURIComponent(trackerProfile)}&tracker=${encodeURIComponent(trackerAlgo)}&loop=${loopVal}&t=${Date.now()}`;

    if (streamImg) {
      streamImg.onload = () => {
        if (_isStreaming && root.isConnected && stateSlot) {
          stateSlot.innerHTML = pill("good", "Live");
        }
      };
      streamImg.onerror = async () => {
        if (!_isStreaming || !root.isConnected) return;
        let errDetail = "Live MJPEG stream closed or unreachable. Verify the API server is running and the video source is valid.";
        resetLiveTelemetry(root, "Stream offline — no active tracked objects.");
        setIdleUi(root, "Offline", "high", errDetail);
        try {
          const tel = await fetch("/api/live-telemetry", { cache: "no-store" }).then((r) => r.json());
          if (tel && tel.error) {
            errDetail = `Stream error: ${tel.error}`;
            setIdleUi(root, "Offline", "high", errDetail);
          }
        } catch { /* ignore */ }
        await stopLiveStream({ silent: true });
      };
      streamImg.style.display = "block";
      _stopStream = showStream(streamImg, url);
    }

    if (metaLine) metaLine.textContent = `Source: ${src} | Profile: ${trackerProfile}`;
    pollTelemetry();
    _pollTimer = setInterval(pollTelemetry, 700);

    _unloadHandler = () => {
      if (_isStreaming && navigator.sendBeacon) {
        navigator.sendBeacon("/api/live-stop");
      }
    };
    window.addEventListener("pagehide", _unloadHandler);
  });

  stopBtn?.addEventListener("click", () => {
    stopLiveStream();
  });

  return () => {
    viewedCamera = null;
    clearInterval(viewTimer);
    stopLiveStream({ silent: true });
    if (_activeRoot === root) _activeRoot = null;
  };
}
