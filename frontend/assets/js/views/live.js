// Live Camera / RTSP / Uploaded Clip Monitor — Driver HUD Radar, Anti-Annoyance TTS, Remote GPU Proxy & 3-Click Calibration.
import { showStream } from "../auth.js";
import { pageHead, sectionHead, pill, esc, cleanDisplayName, apiRequest, setButtonBusy, showToast, askInlineConfirm, upgradeAllControls, keyboardPointer } from "./ui.js";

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
  const banner = root.querySelector("#live-speed-banner");
  const actionLbl = root.querySelector("#live-action-label");
  const actionSub = root.querySelector("#live-action-sub");
  const recSpeedEl = root.querySelector("#live-rec-speed");
  if (banner) {
    banner.classList.remove("sev-caution", "sev-urgent", "sev-critical");
  }
  if (actionLbl) actionLbl.textContent = "CLEAR";
  if (actionSub) actionSub.textContent = "No active forward hazard advisories.";
  if (recSpeedEl) recSpeedEl.style.display = "none";
  for (const z of ["left-front", "front", "right-front"]) {
    const card = root.querySelector(`#radar-${z}`);
    const badge = root.querySelector(`#radar-sev-${z}`);
    const dist = root.querySelector(`#radar-dist-${z}`);
    const meta = root.querySelector(`#radar-meta-${z}`);
    if (card) card.classList.remove("sev-caution", "sev-urgent", "sev-critical");
    if (badge) badge.innerHTML = pill("good", "CLEAR");
    if (dist) dist.textContent = "—";
    if (meta) meta.textContent = "No closing hazard";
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

      <details class="disclosure-panel" id="live-remote-disclosure" style="margin-top:10px;margin-bottom:0">
        <summary class="disclosure-summary" style="padding:10px 14px;min-block-size:44px">
          <span class="disclosure-summary-copy">
            <span class="disclosure-title" style="font-size:13.5px">Remote GPU Inference Server (Thin Client Proxy)</span>
            <span class="disclosure-sub">Offload live frames to a friend&apos;s GPU PC or Colab worker via local API proxy with automatic CPU ONNX fallback.</span>
          </span>
          <span class="disclosure-badge" id="remote-status-badge">Local CPU</span>
        </summary>
        <div class="disclosure-body" id="live-remote-body" style="padding:12px 14px">
          <div class="live-controls" style="margin-bottom:10px">
            <label id="remote-enable-lbl" style="display:flex;align-items:center;gap:7px;font-size:12.5px;color:var(--ink-2);cursor:pointer">
              <input type="checkbox" id="remote-enable-chk" />
              Enable Remote GPU Inference
            </label>
            <div class="live-field live-field-wide">
              <label for="remote-url-input">Remote GPU Server URL (proxied locally)</label>
              <input type="text" id="remote-url-input" class="live-input" placeholder="http://192.168.1.50:8100" />
            </div>
            <div class="live-field">
              <label for="remote-transport-sel">Transport</label>
              <div class="select-wrap">
                <select id="remote-transport-sel" aria-label="Remote inference transport">
                  <option value="http">HTTP /api/v1/infer/frame</option>
                  <option value="ws">WebSocket /ws/v1/infer</option>
                </select>
              </div>
            </div>
            <div class="live-field live-field-wide">
              <label for="remote-token-input">Remote API Token (write-only)</label>
              <input type="password" id="remote-token-input" class="live-input" autocomplete="off" placeholder="Write-only token (leave blank to keep stored)" />
            </div>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
            <button type="button" class="btn btn-secondary btn-sm" id="remote-test-btn">Test Connection</button>
            <button type="button" class="btn btn-primary btn-sm" id="remote-save-btn">Save Remote Config</button>
            <span id="remote-token-status" class="caption" style="margin:0">Token not configured</span>
          </div>
          <p id="remote-test-result" class="caption" role="status" style="margin:8px 0 0"></p>
        </div>
      </details>

      <details class="disclosure-panel" id="live-dashcam-calib-disclosure" style="margin-top:10px;margin-bottom:0">
        <summary class="disclosure-summary" style="padding:10px 14px;min-block-size:44px">
          <span class="disclosure-summary-copy">
            <span class="disclosure-title" style="font-size:13.5px">Quick 3-Click Dashcam Calibration Wizard</span>
            <span class="disclosure-sub">Click horizon center, near-left lane edge, and near-right lane edge to fit metric ground homography.</span>
          </span>
          <span class="disclosure-badge" id="dcalib-badge">Auto / Uncalibrated</span>
        </summary>
        <div class="disclosure-body" style="padding:12px 14px">
          <div class="dcalib-grid">
            <div>
              <canvas id="dcalib-canvas" class="dcalib-canvas" width="480" height="270" aria-label="Dashcam 3-click horizon and lane calibration canvas"></canvas>
              <p id="dcalib-step-msg" class="caption" role="status" style="margin:8px 0 0">Step 1/3: Click the horizon vanishing point, then left lane edge, then right lane edge.</p>
            </div>
            <div style="display:flex;flex-direction:column;gap:10px">
              <div class="live-field">
                <label for="dcalib-cam-id">Target Camera ID</label>
                <input type="text" id="dcalib-cam-id" class="live-input" value="live-view" />
              </div>
              <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px">
                <div class="live-field">
                  <label for="dcalib-lane-width">Lane Width (m)</label>
                  <input type="number" id="dcalib-lane-width" class="live-input" value="3.5" min="1.5" max="12" step="0.1" />
                </div>
                <div class="live-field">
                  <label for="dcalib-lookahead">Lookahead (m)</label>
                  <input type="number" id="dcalib-lookahead" class="live-input" value="25" min="6" max="120" step="1" />
                </div>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                <button type="button" class="btn btn-secondary btn-sm" id="dcalib-preset-btn">Use Standard Dashcam Preset</button>
                <button type="button" class="btn btn-ghost btn-sm" id="dcalib-reset-btn">Reset Clicks</button>
                <button type="button" class="btn btn-primary btn-sm" id="dcalib-apply-btn">Apply Calibration</button>
              </div>
              <p id="dcalib-result" class="caption" role="status" style="margin:0"></p>
            </div>
          </div>
        </div>
      </details>
    </section>

    <section class="panel pad-lg" style="margin-bottom:20px" id="live-driver-hud">
      ${sectionHead(
        "Driver Guidance & 3-Sector Directional Radar",
        "Forward-facing Left-Front, Front, and Right-Front hazard sectors with anti-annoyance TTS speech scheduling."
      )}
      <div class="driver-hud">
        <div class="speed-banner" id="live-speed-banner" role="status" aria-live="polite">
          <div class="speed-banner-main">
            <div class="speed-banner-action" id="live-action-label">CLEAR</div>
            <div class="speed-banner-sub" id="live-action-sub">No active forward hazard advisories.</div>
          </div>
          <div class="speed-banner-badges">
            <span class="pill info num" id="live-rec-speed" style="display:none">— km/h</span>
            <span id="live-backend-badge">${pill("info", "Local CPU")}</span>
          </div>
        </div>

        <div class="radar-grid" id="live-radar-sectors" aria-label="Directional hazard radar">
          <div class="radar-sector" id="radar-left-front" data-zone="left-front">
            <div class="radar-sector-head"><span>Left-Front</span><span id="radar-sev-left-front">${pill("good", "CLEAR")}</span></div>
            <div class="radar-sector-dist num" id="radar-dist-left-front">—</div>
            <div class="radar-sector-meta num" id="radar-meta-left-front">No closing hazard</div>
          </div>
          <div class="radar-sector" id="radar-front" data-zone="front">
            <div class="radar-sector-head"><span>Front</span><span id="radar-sev-front">${pill("good", "CLEAR")}</span></div>
            <div class="radar-sector-dist num" id="radar-dist-front">—</div>
            <div class="radar-sector-meta num" id="radar-meta-front">No closing hazard</div>
          </div>
          <div class="radar-sector" id="radar-right-front" data-zone="right-front">
            <div class="radar-sector-head"><span>Right-Front</span><span id="radar-sev-right-front">${pill("good", "CLEAR")}</span></div>
            <div class="radar-sector-dist num" id="radar-dist-right-front">—</div>
            <div class="radar-sector-meta num" id="radar-meta-right-front">No closing hazard</div>
          </div>
        </div>
      </div>

      <div id="live-tts-panel" style="border-top:1px solid var(--border);padding-top:12px">
        <div class="tts-controls-grid">
          <label style="display:flex;align-items:center;gap:7px;font-size:12.5px;color:var(--ink-2);cursor:pointer;min-block-size:40px">
            <input type="checkbox" id="tts-enable-chk" checked />
            Spoken TTS Alerts
          </label>
          <div class="live-field">
            <label for="tts-preset-sel">TTS Sensitivity</label>
            <div class="select-wrap">
              <select id="tts-preset-sel" aria-label="TTS sensitivity preset">
                <option value="Conservative">Conservative</option>
                <option value="Balanced" selected>Balanced</option>
                <option value="Alert-Only">Alert-Only</option>
              </select>
            </div>
          </div>
          <div class="live-field">
            <label for="tts-cooldown-range">Cooldown: <span id="tts-cooldown-val" class="num">10</span> s</label>
            <input type="range" id="tts-cooldown-range" min="3" max="20" step="1" value="10" aria-label="TTS alert cooldown seconds" />
          </div>
          <div style="display:flex;gap:8px;align-items:center">
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-btn">Test Voice</button>
            <span id="tts-voice-status" class="caption" style="margin:0">Gesture primes audio</span>
          </div>
        </div>
        <div class="tts-counters num">
          <span>Spoken: <strong id="tts-spoken-count">0</strong></span>
          <span>Suppressed (anti-nag): <strong id="tts-suppressed-count">0</strong></span>
          <span>Preempted: <strong id="tts-preempted-count">0</strong></span>
        </div>
      </div>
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

  // Browser TTS state with strict user-gesture priming & empty getVoices() headless guard
  const ttsEnableChk = root.querySelector("#tts-enable-chk");
  const ttsPresetSel = root.querySelector("#tts-preset-sel");
  const ttsCooldownRange = root.querySelector("#tts-cooldown-range");
  const ttsCooldownVal = root.querySelector("#tts-cooldown-val");
  const ttsTestBtn = root.querySelector("#tts-test-btn");
  const ttsVoiceStatus = root.querySelector("#tts-voice-status");
  const ttsSpokenEl = root.querySelector("#tts-spoken-count");
  const ttsSuppressedEl = root.querySelector("#tts-suppressed-count");
  const ttsPreemptedEl = root.querySelector("#tts-preempted-count");
  const _spokenEventIds = new Set();
  let _ttsPrimed = false;
  let _voicesBound = false;

  function getSpeechSynthesis() {
    if (typeof window === "undefined" || !("speechSynthesis" in window) || !window.speechSynthesis) {
      return null;
    }
    return window.speechSynthesis;
  }

  function primeBrowserSpeech() {
    _ttsPrimed = true;
    const synth = getSpeechSynthesis();
    if (!synth) {
      if (ttsVoiceStatus) ttsVoiceStatus.textContent = "Speech API unavailable";
      return null;
    }
    try {
      const voices = typeof synth.getVoices === "function" ? synth.getVoices() : [];
      if (!voices.length && !_voicesBound && typeof synth.addEventListener === "function") {
        _voicesBound = true;
        synth.addEventListener("voiceschanged", () => {
          try {
            const loaded = typeof synth.getVoices === "function" ? synth.getVoices() : [];
            if (ttsVoiceStatus && root.isConnected && loaded.length) {
              ttsVoiceStatus.textContent = `${loaded.length} voice(s) ready`;
            }
          } catch { /* ignore headless voiceschanged errors */ }
        });
      }
      if (ttsVoiceStatus) {
        ttsVoiceStatus.textContent = voices.length ? `${voices.length} voice(s) ready` : "Default voice (headless safe)";
      }
    } catch {
      if (ttsVoiceStatus) ttsVoiceStatus.textContent = "Speech guarded";
    }
    return synth;
  }

  function speakBrowserUtterance(text, { preempt = false, force = false } = {}) {
    if (!text) return;
    if (!force && (!ttsEnableChk?.checked || !_ttsPrimed)) return;
    const synth = getSpeechSynthesis();
    if (!synth || typeof SpeechSynthesisUtterance === "undefined") return;
    try {
      if (preempt && typeof synth.cancel === "function") {
        synth.cancel();
      }
      const utt = new SpeechSynthesisUtterance(String(text));
      const voices = typeof synth.getVoices === "function" ? synth.getVoices() : [];
      if (voices.length) {
        const en = voices.find((v) => String(v.lang || "").toLowerCase().startsWith("en"));
        if (en) utt.voice = en;
      }
      utt.rate = 1.05;
      if (typeof synth.speak === "function") {
        synth.speak(utt);
      }
    } catch { /* never throw in headless browsers */ }
  }

  async function syncTtsSettingsToServer() {
    try {
      await apiRequest("/api/v1/live/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          enabled: Boolean(ttsEnableChk?.checked ?? true),
          preset: String(ttsPresetSel?.value || "Balanced"),
          cooldown_override_s: Number(ttsCooldownRange?.value || 10),
        }),
      });
    } catch { /* offline / mocked tests ignore */ }
  }

  ttsEnableChk?.addEventListener("change", () => {
    primeBrowserSpeech();
    if (!ttsEnableChk.checked) {
      const synth = getSpeechSynthesis();
      try { synth?.cancel?.(); } catch { /* ignore */ }
    }
    syncTtsSettingsToServer();
  });

  ttsPresetSel?.addEventListener("change", () => {
    primeBrowserSpeech();
    syncTtsSettingsToServer();
  });

  ttsCooldownRange?.addEventListener("input", () => {
    if (ttsCooldownVal) ttsCooldownVal.textContent = String(ttsCooldownRange.value);
  });

  ttsCooldownRange?.addEventListener("change", () => {
    syncTtsSettingsToServer();
  });

  ttsTestBtn?.addEventListener("click", () => {
    primeBrowserSpeech();
    speakBrowserUtterance("Traffic conflict voice guidance ready.", { preempt: true, force: true });
    if (ttsVoiceStatus) ttsVoiceStatus.textContent = "Test utterance queued";
  });

  // Remote GPU Inference Config UI (write-only token via /api/v1/remote/*)
  const remoteEnableChk = root.querySelector("#remote-enable-chk");
  const remoteUrlInput = root.querySelector("#remote-url-input");
  const remoteTransportSel = root.querySelector("#remote-transport-sel");
  const remoteTokenInput = root.querySelector("#remote-token-input");
  const remoteTokenStatus = root.querySelector("#remote-token-status");
  const remoteStatusBadge = root.querySelector("#remote-status-badge");
  const remoteTestBtn = root.querySelector("#remote-test-btn");
  const remoteSaveBtn = root.querySelector("#remote-save-btn");
  const remoteTestResult = root.querySelector("#remote-test-result");

  function applyRemoteStateUi(cfg) {
    if (!root.isConnected || !cfg) return;
    if (remoteEnableChk) remoteEnableChk.checked = Boolean(cfg.enabled);
    if (remoteUrlInput && cfg.url != null && !remoteUrlInput.value) {
      remoteUrlInput.value = String(cfg.url);
    }
    if (remoteTransportSel && cfg.transport) {
      remoteTransportSel.value = String(cfg.transport);
      upgradeAllControls(remoteTransportSel.parentElement || remoteTransportSel);
    }
    if (remoteTokenStatus) {
      remoteTokenStatus.textContent = cfg.token_configured
        ? `Token stored (${cfg.token_masked || "****"})`
        : "No token stored";
    }
    if (remoteStatusBadge) {
      if (!cfg.enabled) remoteStatusBadge.textContent = "Local CPU";
      else if (cfg.circuit_state === "open") remoteStatusBadge.textContent = "Fallback Local (Circuit Open)";
      else if (cfg.last_rtt_ms != null) remoteStatusBadge.textContent = `Remote GPU · ${cfg.last_rtt_ms} ms`;
      else remoteStatusBadge.textContent = "Remote GPU Enabled";
    }
  }

  async function loadRemoteConfig() {
    try {
      const cfg = await apiRequest("/api/v1/remote/config");
      applyRemoteStateUi(cfg);
    } catch { /* offline / static mode */ }
  }
  loadRemoteConfig();

  remoteTestBtn?.addEventListener("click", async () => {
    const url = (remoteUrlInput?.value || "").trim();
    const tok = (remoteTokenInput?.value || "").trim();
    const transport = remoteTransportSel?.value || "http";
    if (!url) {
      if (remoteTestResult) remoteTestResult.textContent = "Enter a remote GPU server URL first.";
      return;
    }
    setButtonBusy(remoteTestBtn, true, "Testing…");
    try {
      const res = await apiRequest("/api/v1/remote/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, api_token: tok || undefined, transport }),
      });
      if (remoteTestResult) {
        const gpu = res.capabilities?.gpu_name || res.capabilities?.gpu_tier || "Remote worker";
        remoteTestResult.textContent = `Connected to ${gpu} (${res.rtt_ms} ms RTT).`;
      }
      if (remoteStatusBadge) remoteStatusBadge.textContent = `Remote Ready · ${res.rtt_ms} ms`;
      showToast(`Remote GPU reachable (${res.rtt_ms} ms)`, "good");
    } catch (err) {
      if (remoteTestResult) remoteTestResult.textContent = `Probe failed: ${err.message}`;
      showToast(err.message, "error");
    } finally {
      setButtonBusy(remoteTestBtn, false);
    }
  });

  remoteSaveBtn?.addEventListener("click", async () => {
    const enabled = Boolean(remoteEnableChk?.checked);
    const url = (remoteUrlInput?.value || "").trim();
    const tok = (remoteTokenInput?.value || "").trim();
    const transport = remoteTransportSel?.value || "http";
    setButtonBusy(remoteSaveBtn, true, "Saving…");
    try {
      const res = await apiRequest("/api/v1/remote/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled, url, api_token: tok || undefined, transport }),
      });
      if (remoteTokenInput) remoteTokenInput.value = "";
      applyRemoteStateUi(res);
      if (remoteTestResult) remoteTestResult.textContent = enabled ? "Remote GPU inference configured." : "Switched to local CPU inference.";
      showToast(enabled ? "Remote GPU inference enabled" : "Local CPU inference active", "good");
    } catch (err) {
      if (remoteTestResult) remoteTestResult.textContent = `Save failed: ${err.message}`;
      showToast(err.message, "error");
    } finally {
      setButtonBusy(remoteSaveBtn, false);
    }
  });

  // Quick 3-click Dashcam Calibration Wizard
  const dcalibCanvas = root.querySelector("#dcalib-canvas");
  const dcalibStepMsg = root.querySelector("#dcalib-step-msg");
  const dcalibCamId = root.querySelector("#dcalib-cam-id");
  const dcalibLaneW = root.querySelector("#dcalib-lane-width");
  const dcalibLookahead = root.querySelector("#dcalib-lookahead");
  const dcalibPresetBtn = root.querySelector("#dcalib-preset-btn");
  const dcalibResetBtn = root.querySelector("#dcalib-reset-btn");
  const dcalibApplyBtn = root.querySelector("#dcalib-apply-btn");
  const dcalibResult = root.querySelector("#dcalib-result");
  const dcalibBadge = root.querySelector("#dcalib-badge");
  let dcalibClicks = [];

  function drawDcalibCanvas() {
    if (!dcalibCanvas || typeof dcalibCanvas.getContext !== "function") return;
    const ctx = dcalibCanvas.getContext("2d");
    if (!ctx) return;
    const w = dcalibCanvas.width || 480;
    const h = dcalibCanvas.height || 270;
    ctx.fillStyle = "#1a1816";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.42);
    ctx.lineTo(w, h * 0.42);
    ctx.stroke();

    if (streamImg && streamImg.naturalWidth > 0 && streamImg.style.display !== "none") {
      try { ctx.drawImage(streamImg, 0, 0, w, h); } catch { /* ignore tainted draw */ }
    }

    const labels = ["1: Horizon", "2: Left Lane", "3: Right Lane"];
    const colors = ["#f59e0b", "#22c55e", "#38bdf8"];
    dcalibClicks.forEach((pt, idx) => {
      ctx.fillStyle = colors[idx] || "#fff";
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "11px sans-serif";
      ctx.fillText(labels[idx] || String(idx + 1), pt[0] + 8, pt[1] + 4);
    });
    if (dcalibClicks.length >= 3) {
      const [vp, lPt, rPt] = dcalibClicks;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lPt[0], lPt[1]);
      ctx.lineTo(vp[0], vp[1]);
      ctx.lineTo(rPt[0], rPt[1]);
      ctx.closePath();
      ctx.stroke();
    }
  }

  if (dcalibCanvas && typeof dcalibCanvas.getContext === "function") {
    keyboardPointer(dcalibCanvas);
    drawDcalibCanvas();
    dcalibCanvas.addEventListener("click", (e) => {
      if (dcalibClicks.length >= 3) dcalibClicks = [];
      const rect = dcalibCanvas.getBoundingClientRect();
      const scaleX = (dcalibCanvas.width || 480) / Math.max(rect.width || 480, 1);
      const scaleY = (dcalibCanvas.height || 270) / Math.max(rect.height || 270, 1);
      const x = Math.round((e.clientX - rect.left) * scaleX);
      const y = Math.round((e.clientY - rect.top) * scaleY);
      dcalibClicks.push([x, y]);
      drawDcalibCanvas();
      if (dcalibStepMsg) {
        if (dcalibClicks.length === 1) dcalibStepMsg.textContent = "Step 2/3: Click the near-left lane boundary.";
        else if (dcalibClicks.length === 2) dcalibStepMsg.textContent = "Step 3/3: Click the near-right lane boundary.";
        else dcalibStepMsg.textContent = "3 points captured. Click Apply Calibration to fit ground homography.";
      }
    });
  }

  dcalibPresetBtn?.addEventListener("click", () => {
    dcalibClicks = [[240, 112], [120, 240], [360, 240]];
    drawDcalibCanvas();
    if (dcalibStepMsg) dcalibStepMsg.textContent = "Standard dashcam trapezoid loaded. Click Apply Calibration.";
  });

  dcalibResetBtn?.addEventListener("click", () => {
    dcalibClicks = [];
    drawDcalibCanvas();
    if (dcalibStepMsg) dcalibStepMsg.textContent = "Step 1/3: Click the horizon vanishing point, then left lane edge, then right lane edge.";
    if (dcalibResult) dcalibResult.textContent = "";
  });

  dcalibApplyBtn?.addEventListener("click", async () => {
    if (dcalibClicks.length < 3) {
      dcalibClicks = [[240, 112], [120, 240], [360, 240]];
      drawDcalibCanvas();
    }
    const cid = (dcalibCamId?.value || "live-view").trim() || "live-view";
    setButtonBusy(dcalibApplyBtn, true, "Calibrating…");
    try {
      const res = await apiRequest(`/api/v1/cameras/${encodeURIComponent(cid)}/calibrate-dashcam`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clicks: dcalibClicks,
          lane_width_m: Number(dcalibLaneW?.value || 3.5),
          lookahead_m: Number(dcalibLookahead?.value || 25),
          img_w: dcalibCanvas?.width || 480,
          img_h: dcalibCanvas?.height || 270,
        }),
      });
      if (dcalibBadge) dcalibBadge.textContent = `Calibrated (${res.reprojection_error_m} m err)`;
      if (dcalibResult) dcalibResult.textContent = `Homography fitted for ${cid} (err=${res.reprojection_error_m} m).`;
      showToast(`Dashcam calibrated for ${cid}`, "good");
    } catch (err) {
      if (dcalibResult) dcalibResult.textContent = `Calibration rejected: ${err.message}`;
      showToast(err.message, "error");
    } finally {
      setButtonBusy(dcalibApplyBtn, false);
    }
  });

  // Populate AGPL-3.0 Section 13 notice metadata from local API
  (async () => {
    try {
      const lic = await apiRequest("/api/v1/system/license");
      const metaBox = typeof document !== "undefined" ? document.getElementById("agpl-notice-meta") : null;
      if (metaBox && lic) {
        metaBox.innerHTML = `
          <span>License: <code>${esc(lic.spdx_id || "AGPL-3.0-or-later")}</code></span>
          <span>Scope: <code>${esc(lic.usage_scope || "agpl_commercial_clean")}</code></span>
          <span>Source: <code>${esc(lic.corresponding_source?.license_file || "LICENSE")}</code></span>`;
      }
    } catch { /* offline / mocked tests ignore */ }
  })();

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

    // Update Driver HUD: Speed Action Banner + 3-Sector Directional Radar + TTS counters/utterances
    const guidance = data.guidance && typeof data.guidance === "object" ? data.guidance : null;
    const bannerEl = root.querySelector("#live-speed-banner");
    const actionLbl = root.querySelector("#live-action-label");
    const actionSub = root.querySelector("#live-action-sub");
    const recSpeedEl = root.querySelector("#live-rec-speed");
    const backendBadgeEl = root.querySelector("#live-backend-badge");

    const sev = String(guidance?.highest_severity || "clear").toLowerCase();
    const act = String(guidance?.action || "none").toLowerCase();
    const actionTitles = {
      brake_now: "BRAKE NOW",
      slow_down: "SLOW DOWN",
      ease_off: "EASE OFF",
      monitor: "CAUTION",
      none: "CLEAR",
    };
    if (bannerEl) {
      bannerEl.classList.remove("sev-caution", "sev-urgent", "sev-critical");
      if (sev === "caution" || sev === "urgent" || sev === "critical") {
        bannerEl.classList.add(`sev-${sev}`);
      }
    }
    if (actionLbl) actionLbl.textContent = actionTitles[act] || sev.toUpperCase();
    if (actionSub) actionSub.textContent = String(guidance?.instruction || "Clear ahead");
    if (recSpeedEl) {
      if (guidance?.recommended_speed_kmh != null && Number.isFinite(Number(guidance.recommended_speed_kmh))) {
        recSpeedEl.style.display = "inline-flex";
        recSpeedEl.textContent = `${Math.round(Number(guidance.recommended_speed_kmh))} km/h`;
      } else {
        recSpeedEl.style.display = "none";
      }
    }
    if (backendBadgeEl) {
      const bk = String(data.inference_backend || "local_cpu");
      const rtt = data.remote_rtt_ms != null ? ` · ${Number(data.remote_rtt_ms).toFixed(0)} ms` : "";
      if (bk === "remote_gpu" || bk === "remote") {
        backendBadgeEl.innerHTML = pill("good", `Remote GPU${rtt}`);
      } else if (bk === "fallback_local") {
        backendBadgeEl.innerHTML = pill("medium", "Fallback Local");
      } else {
        backendBadgeEl.innerHTML = pill("info", "Local CPU");
      }
    }

    const zones = guidance?.zones && typeof guidance.zones === "object" ? guidance.zones : {};
    for (const z of ["left-front", "front", "right-front"]) {
      const info = zones[z] || {};
      const zSev = String(info.severity || "clear").toLowerCase();
      const card = root.querySelector(`#radar-${z}`);
      const sevSlot = root.querySelector(`#radar-sev-${z}`);
      const distSlot = root.querySelector(`#radar-dist-${z}`);
      const metaSlot = root.querySelector(`#radar-meta-${z}`);
      if (card) {
        card.classList.remove("sev-caution", "sev-urgent", "sev-critical");
        if (zSev === "caution" || zSev === "urgent" || zSev === "critical") {
          card.classList.add(`sev-${zSev}`);
        }
      }
      if (sevSlot) {
        const pLvl = zSev === "critical" || zSev === "urgent" ? "high" : zSev === "caution" ? "medium" : "good";
        sevSlot.innerHTML = pill(pLvl, zSev.toUpperCase());
      }
      if (distSlot) {
        distSlot.textContent = info.closest_m != null && Number.isFinite(Number(info.closest_m))
          ? `${Number(info.closest_m).toFixed(1)} m`
          : "—";
      }
      if (metaSlot) {
        if (info.cls) {
          const cs = info.closing_speed_mps != null && Number.isFinite(Number(info.closing_speed_mps))
            ? ` · ${Number(info.closing_speed_mps) >= 0 ? "+" : ""}${Number(info.closing_speed_mps).toFixed(1)} m/s`
            : "";
          metaSlot.textContent = `${String(info.cls)} (${info.count || 1})${cs}`;
        } else {
          metaSlot.textContent = "No closing hazard";
        }
      }
    }

    const ttsStats = data.tts_stats && typeof data.tts_stats === "object" ? data.tts_stats : null;
    if (ttsStats) {
      if (ttsSpokenEl) ttsSpokenEl.textContent = String(ttsStats.spoken_count ?? 0);
      if (ttsSuppressedEl) ttsSuppressedEl.textContent = String(ttsStats.suppressed_count ?? 0);
      if (ttsPreemptedEl) ttsPreemptedEl.textContent = String(ttsStats.preempted_count ?? 0);
    }

    const ttsEvents = Array.isArray(data.tts_events) ? data.tts_events : [];
    for (const ev of ttsEvents) {
      if (!ev || !ev.event_id || _spokenEventIds.has(ev.event_id)) continue;
      _spokenEventIds.add(ev.event_id);
      if (_spokenEventIds.size > 100) {
        const first = _spokenEventIds.values().next().value;
        _spokenEventIds.delete(first);
      }
      speakBrowserUtterance(ev.text, { preempt: Boolean(ev.preempts_active) });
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
