// Video Upload, Pipeline Runner, and AI Conflict Risk Report View
import { pageHead, callout, pill, esc, meter } from "./ui.js";

export function renderUpload(root) {
  root.innerHTML = `
    ${pageHead("Video Analysis & Report", "Upload any traffic video to detect vehicles, calculate collision probability, and generate a full safety audit.")}

    <!-- Upload Panel -->
    <div class="panel pad-lg" style="margin-bottom:20px">
      <div class="sec-head">
        <p class="sec-title">Submit traffic footage</p>
        <p class="sec-find">Upload any dashcam, junction, or roadway recording to detect conflicts and generate a safety report</p>
      </div>

      <!-- Full-Width Drag & Drop Zone -->
      <div id="drop-zone" style="border:2px dashed var(--border-strong);border-radius:12px;padding:44px 20px;text-align:center;background:var(--surface-2);cursor:pointer;transition:border-color 0.2s">
        <svg viewBox="0 0 24 24" width="46" height="46" fill="none" stroke="var(--line)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="margin:0 auto 12px">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="17 8 12 3 7 8"/>
          <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
        <p style="margin:0 0 6px;font-size:16px;font-weight:700;color:var(--ink)">Drag and drop any traffic video here</p>
        <p style="margin:0 0 16px;font-size:13px;color:var(--muted)">Supports MP4, WEBM, AVI, MOV recordings up to 500 MB</p>
        <input type="file" id="video-input" accept="video/*" style="display:none">
        <button type="button" class="btn btn-primary" id="browse-btn" style="padding:9px 22px;font-size:13.5px">Select video file</button>
      </div>
    </div>

    <!-- Live Progress Status (Hidden by default) -->
    <div id="progress-card" class="panel pad-lg" style="display:none;margin-bottom:20px;border-left:4px solid var(--line)">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <div style="display:flex;align-items:center;gap:10px">
          <div class="spinner" style="width:18px;height:18px;border:2px solid rgba(244,207,37,0.3);border-top-color:var(--line);border-radius:50%;animation:spin 0.8s linear infinite"></div>
          <span id="progress-step" style="font-weight:600;font-size:14px;color:var(--ink)">Analyzing video...</span>
        </div>
        <span id="progress-pct" class="num" style="font-weight:700;color:var(--line)">0%</span>
      </div>
      <div style="width:100%;height:8px;background:var(--surface-3);border-radius:4px;overflow:hidden">
        <div id="progress-bar" style="width:0%;height:100%;background:var(--line);transition:width 0.4s ease"></div>
      </div>
    </div>

    <!-- Analysis Report Container -->
    <div id="report-container"></div>
  `;

  // Inject spinner animation style if missing
  if (!document.getElementById("spinner-style")) {
    const s = document.createElement("style");
    s.id = "spinner-style";
    s.textContent = `@keyframes spin { to { transform: rotate(360deg); } }`;
    document.head.appendChild(s);
  }

  const dropZone = root.querySelector("#drop-zone");
  const fileInput = root.querySelector("#video-input");
  const browseBtn = root.querySelector("#browse-btn");
  const progressCard = root.querySelector("#progress-card");
  const progressStep = root.querySelector("#progress-step");
  const progressPct = root.querySelector("#progress-pct");
  const progressBar = root.querySelector("#progress-bar");
  const reportContainer = root.querySelector("#report-container");

  browseBtn.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("click", (e) => {
    if (e.target !== browseBtn) fileInput.click();
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "var(--line)";
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.style.borderColor = "var(--border-strong)";
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "var(--border-strong)";
    if (e.dataTransfer.files.length) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      handleFileUpload(fileInput.files[0]);
    }
  });

  function showProgress(step, pct) {
    progressCard.style.display = "block";
    progressStep.textContent = step;
    progressPct.textContent = `${pct}%`;
    progressBar.style.width = `${pct}%`;
    reportContainer.innerHTML = "";
  }

  function showError(msg) {
    progressCard.style.display = "none";
    reportContainer.innerHTML = callout(`<span class="danger">Error:</span> ${esc(msg)}`);
  }

  async function handleFileUpload(file) {
    showProgress(`Uploading ${file.name}...`, 15);
    const formData = new FormData();
    formData.append("video", file);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!data.success) throw new Error(data.error || "Upload failed");

      showProgress("Video uploaded. Starting AI analysis pipeline...", 25);
      const startRes = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: data.job_id, filename: data.filename }),
      });
      const startData = await startRes.json();
      pollStatus(startData.job_id);
    } catch (err) {
      showError("Upload failed: " + err.message);
    }
  }

  function pollStatus(jobId) {
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`/api/status?job_id=${encodeURIComponent(jobId)}`);
        const st = await res.json();

        if (st.status === "processing") {
          showProgress(st.step, st.progress);
        } else if (st.status === "completed") {
          clearInterval(timer);
          showProgress("Fetching detailed safety report...", 100);
          fetchReport(jobId);
        } else if (st.status === "failed") {
          clearInterval(timer);
          showError(st.error || "Analysis pipeline failed");
        }
      } catch (err) {
        clearInterval(timer);
        showError("Lost connection to analysis server: " + err.message);
      }
    }, 1000);
  }

  async function fetchReport(jobId) {
    try {
      const res = await fetch(`/api/report?job_id=${encodeURIComponent(jobId)}`);
      const rep = await res.json();
      progressCard.style.display = "none";
      renderReportHtml(rep);
    } catch (err) {
      showError("Could not retrieve report: " + err.message);
    }
  }

  function renderReportHtml(rep) {
    const isHigh = rep.accident_probability >= 60;
    const isMed = rep.accident_probability >= 30;
    const tone = isHigh ? "danger" : isMed ? "warning" : "good";
    const levelCls = isHigh ? "high" : isMed ? "medium" : "low";
    // KPIs over ALL events (events are sorted by risk, not by TTC); 0 s is a real value (contact), not "missing"
    const ttcs = (rep.events || []).map((e) => e.min_ttc).filter((v) => v !== null && v !== undefined);
    const minTtc = ttcs.length ? Math.min(...ttcs) : null;
    const closings = (rep.events || []).map((e) => e.closing_speed_kmh).filter((v) => v !== null && v !== undefined);
    const maxClosing = closings.length ? Math.max(...closings) : null;

    const eventsRows = (rep.events || []).map((e) => {
      const aName = e.track_a_label || (e.track_a === 0 ? "Host (Learner)" : `#${e.track_a}`);
      const bName = e.track_b_label || (e.track_b === 0 ? "Host (Learner)" : `#${e.track_b}`);
      return `
      <tr>
        <td style="width:140px">${meter(e.risk_score, e.risk_level.toLowerCase())}</td>
        <td>${pill(e.risk_level.toLowerCase(), e.risk_level)}</td>
        <td class="strong">${esc(aName)} vs ${esc(bName)}</td>
        <td class="strong">${esc(e.conflict_type)}</td>
        <td class="num">${e.time_s} s</td>
        <td class="num danger">${e.min_ttc !== null && e.min_ttc !== undefined ? e.min_ttc + " s" : "—"}</td>
        <td class="num">${e.distance_m} m</td>
        <td class="num">${e.closing_speed_kmh} km/h</td>
        <td style="font-size:12.5px">${esc(e.reason)}</td>
      </tr>
    `}).join("");

    reportContainer.innerHTML = `
      <!-- Executive Summary Card -->
      <div class="panel pad-lg" style="margin-bottom:20px;border-top:4px solid var(--${isHigh ? "high" : isMed ? "medium" : "good"})">
        <!-- Print-only Formal Header -->
        <div class="print-header" style="display:none">
          <div style="display:flex;justify-content:space-between;align-items:flex-end;border-bottom:2px solid #111;padding-bottom:12px;margin-bottom:16px">
            <div>
              <h1 style="font-size:18pt;margin:0;color:#000;font-weight:800;letter-spacing:-0.5px">MUNICIPAL & TRANSPORTATION SAFETY AUDIT</h1>
              <p style="font-size:10pt;margin:3px 0 0;color:#444">Automated AI Conflict Analysis & Surrogate Safety Assessment System</p>
            </div>
            <div style="text-align:right">
              <p style="font-size:9pt;margin:0;color:#444">Inspection ID: <b>${esc(rep.job_id)}</b></p>
              <p style="font-size:8.5pt;margin:2px 0 0;color:#666">Generated: ${new Date().toLocaleString()}</p>
            </div>
          </div>
        </div>

        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:16px">
          <div>
            <span style="font-size:12px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:1px">Safety Assessment Report</span>
            <h2 style="margin:4px 0 2px;font-size:24px;color:var(--ink)">Footage: ${esc(rep.video_filename)}</h2>
            <p style="margin:0;font-size:13px;color:var(--muted)">Analyzed ${rep.vehicles_analyzed} vehicles across ${rep.video_duration_s} seconds of traffic.
              ${rep.camera === "moving"
                ? ` Moving camera: host vehicle ${rep.ego_speed_kmh != null ? "≈ " + rep.ego_speed_kmh + " km/h" : "speed unknown"}${rep.ego_motion === "visual_odometry" ? " (road-surface odometry)" : rep.ego_motion === "parked_reference" ? " (from parked vehicles)" : ""}.`
                : " Fixed camera."}</p>
          </div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <div>${pill(levelCls, rep.overall_rating)}</div>
            <button type="button" class="btn btn-primary" id="print-report-btn" style="padding:6px 14px;font-size:12.5px;display:flex;align-items:center;gap:6px">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
              Print / Save PDF
            </button>
            <button type="button" class="btn btn-secondary" id="export-md-btn" style="padding:6px 12px;font-size:12.5px">
              Export Markdown
            </button>
            <button type="button" class="btn btn-secondary" id="export-json-btn" style="padding:6px 12px;font-size:12.5px">
              Export JSON
            </button>
          </div>
        </div>

        ${(rep.warnings || []).length ? `
          <div role="note" style="margin-bottom:16px;padding:10px 14px;border-radius:8px;background:var(--surface-2);border:1px solid var(--medium);font-size:12.5px;color:var(--ink)">
            <b>Analysis caveats</b>
            <ul style="margin:4px 0 0;padding-left:18px">${rep.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
          </div>` : ""}

        <!-- KPI Metrics -->
        <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(180px, 1fr));gap:12px;margin-bottom:20px">
          <div style="background:var(--surface-2);padding:14px;border-radius:8px">
            <div style="font-size:12px;color:var(--muted)">Accident Probability</div>
            <div style="font-size:30px;font-weight:800;color:var(--${isHigh ? "high" : isMed ? "medium" : "good"})">
              ${rep.accident_probability}%
            </div>
            <div style="font-size:11px;color:var(--muted)">Empirical calibrated risk</div>
          </div>
          <div style="background:var(--surface-2);padding:14px;border-radius:8px">
            <div style="font-size:12px;color:var(--muted)">Critical Incidents</div>
            <div style="font-size:30px;font-weight:800;color:var(--ink)">${rep.total_conflicts}</div>
            <div style="font-size:11px;color:var(--muted)">Near-miss events flagged</div>
          </div>
          <div style="background:var(--surface-2);padding:14px;border-radius:8px">
            <div style="font-size:12px;color:var(--muted)">Closest TTC</div>
            <div style="font-size:30px;font-weight:800;color:${minTtc !== null && minTtc < 1.5 ? "var(--high)" : "var(--ink)"}">
              ${minTtc !== null ? minTtc + "s" : "—"}
            </div>
            <div style="font-size:11px;color:var(--muted)">Danger below 1.5 s</div>
          </div>
          <div style="background:var(--surface-2);padding:14px;border-radius:8px">
            <div style="font-size:12px;color:var(--muted)">Max Closing Speed</div>
            <div style="font-size:30px;font-weight:800;color:var(--ink)">
              ${maxClosing !== null ? maxClosing + " km/h" : "—"}
            </div>
            <div style="font-size:11px;color:var(--muted)">Relative velocity vector</div>
          </div>
        </div>

        <!-- Video Player & Primary Causal Factors -->
        <div class="grid c2" style="align-items:start;margin-bottom:20px">
          
          <!-- Annotated Video Embed -->
          <div>
            <div class="sec-head">
              <p class="sec-title">AI Annotated Video</p>
              <p class="sec-find">Multi-vehicle tracking: green (safe), orange (medium), red (high risk)</p>
            </div>
            <div style="background:#000;border-radius:8px;overflow:hidden;box-shadow:0 4px 12px rgba(0,0,0,0.4)">
              <video id="annotated-player" src="${rep.annotated_video_url}?t=${Date.now()}" controls autoplay loop muted playsinline preload="auto" style="width:100%;max-height:460px;display:block">
                <source src="${rep.annotated_video_url}?t=${Date.now()}" type="video/mp4">
                Your browser does not support HTML5 video playback.
              </video>
            </div>
            <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center">
              <a href="${rep.annotated_video_url}" download="annotated_conflict_${rep.job_id}.mp4" class="btn btn-ghost" style="font-size:12px;display:inline-flex;align-items:center;gap:6px;padding:5px 12px">
                ⬇️ Download Annotated MP4
              </a>
              <span style="font-size:11.5px;color:var(--muted)">H.264 / ${rep.fps ? Math.round(rep.fps) : "—"} FPS with Live HUD</span>
            </div>
          </div>

          <!-- SHAP Explanations -->
          <div>
            <div class="sec-head">
              <p class="sec-title">Why was this flagged?</p>
              <p class="sec-find">Feature attribution explaining the primary danger causes</p>
            </div>
            <div style="display:flex;flex-direction:column;gap:10px">
              ${(rep.primary_factors || []).length ? "" : `
                <div style="background:var(--surface-2);padding:12px 16px;border-radius:8px;font-size:13px;color:var(--muted)">
                  No conflict event was flagged, so there is nothing to attribute.
                </div>`}
              ${(rep.primary_factors || []).map((f) => `
                <div style="background:var(--surface-2);padding:12px 16px;border-radius:8px;display:flex;justify-content:space-between;align-items:center;border-left:3px solid var(--line)">
                  <span style="font-size:13.5px;font-weight:600;color:var(--ink)">${esc(f.factor)}</span>
                  <span style="font-size:12.5px;color:var(--line);font-weight:700">${esc(f.impact)}</span>
                </div>
              `).join("")}
            </div>
            <div style="margin-top:14px;padding:12px;background:var(--surface-2);border-radius:8px;font-size:12.5px;color:var(--muted)">
              💡 <b>Counterfactual (riskiest event, model estimate):</b>
              ${(rep.interventions || []).length
                ? `<ul style="margin:6px 0 0;padding-left:18px">${rep.interventions.map((c) => `
                    <li>${esc(c.intervention)} (${esc(c.vehicle)}): risk ${c.risk_before}% → ${c.risk_after}%
                      (${c.reduction_pct}% reduction)</li>`).join("")}</ul>`
                : " no conflict event was flagged, so no intervention was simulated."}
            </div>
          </div>

        </div>

        <!-- Detailed Events Table -->
        ${rep.events.length ? `
          <div class="sec-head">
            <p class="sec-title">Detected Conflict Events</p>
            <p class="sec-find">Chronological breakdown of dangerous interactions</p>
          </div>
          <div class="table-wrap"><table class="data">
            <thead>
              <tr>
                <th>Risk Score</th>
                <th>Level</th>
                <th>Interacting Vehicles</th>
                <th>Type</th>
                <th class="num">Time</th>
                <th class="num">Min TTC</th>
                <th class="num">Distance</th>
                <th class="num">Closing Speed</th>
                <th>AI Reason Summary</th>
              </tr>
            </thead>
            <tbody>${eventsRows}</tbody>
          </table></div>
        ` : ""}

      </div>
    `;

    // Ensure video player loads immediately
    const vid = reportContainer.querySelector("#annotated-player");
    if (vid) {
      vid.load();
      vid.play().catch(() => {
        // Autoplay policy prevented playback until user clicks play
      });
    }

    // Wire up export & print actions
    const printBtn = reportContainer.querySelector("#print-report-btn");
    const exportMdBtn = reportContainer.querySelector("#export-md-btn");
    const exportJsonBtn = reportContainer.querySelector("#export-json-btn");

    if (printBtn) {
      printBtn.addEventListener("click", () => {
        window.print();
      });
    }

    if (exportMdBtn) {
      exportMdBtn.addEventListener("click", () => {
        window.open(`/api/export-report?job_id=${encodeURIComponent(rep.job_id)}&format=markdown`, "_blank");
      });
    }

    if (exportJsonBtn) {
      exportJsonBtn.addEventListener("click", () => {
        window.open(`/api/export-report?job_id=${encodeURIComponent(rep.job_id)}&format=json`, "_blank");
      });
    }
  }
}
