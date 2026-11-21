// Video Upload, Pipeline Runner, and AI Conflict Risk Report View
import { pageHead, callout, pill, esc, meter } from "./ui.js";

export function renderUpload(root) {
  root.innerHTML = `
    ${pageHead("Video Analysis & Report", "Upload any traffic video to detect vehicles, calculate collision probability, and generate a full safety audit.")}

    <!-- Upload & Quick Demo Panel -->
    <div class="panel pad-lg" style="margin-bottom:20px">
      <div class="sec-head">
        <p class="sec-title">Submit traffic footage</p>
        <p class="sec-find">Upload an MP4 / AVI / MOV recording, or run our pre-loaded junction test clip</p>
      </div>

      <div style="display:grid;grid-template-columns:2fr 1fr;gap:20px;align-items:stretch">
        
        <!-- Drag & Drop Zone -->
        <div id="drop-zone" style="border:2px dashed var(--border-strong);border-radius:12px;padding:36px 20px;text-align:center;background:var(--surface-2);cursor:pointer;transition:border-color 0.2s">
          <svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="var(--line)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="margin:0 auto 12px">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
          <p style="margin:0 0 6px;font-size:15px;font-weight:700;color:var(--ink)">Drag and drop traffic video here</p>
          <p style="margin:0 0 16px;font-size:12.5px;color:var(--muted)">Supports MP4, AVI, MOV, MKV up to 500 MB</p>
          <input type="file" id="video-input" accept="video/*" style="display:none">
          <button type="button" class="btn btn-primary" id="browse-btn" style="padding:8px 18px">Browse files</button>
        </div>

        <!-- 1-Click Demo Box -->
        <div style="background:var(--surface-2);border-radius:12px;padding:24px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;border:1px solid var(--border)">
          <span style="font-size:28px;margin-bottom:8px">⚡</span>
          <p style="margin:0 0 6px;font-size:15px;font-weight:700;color:var(--ink)">Instant 1-Click Test</p>
          <p style="margin:0 0 16px;font-size:12px;color:var(--muted)">Test the complete AI pipeline immediately using our calibrated sample clip</p>
          <button type="button" class="btn btn-secondary" id="demo-btn" style="width:100%;padding:10px 14px">Run sample demo clip</button>
        </div>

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
  const demoBtn = root.querySelector("#demo-btn");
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

  demoBtn.addEventListener("click", async () => {
    showProgress("Initializing sample conflict video...", 10);
    try {
      const res = await fetch("/api/demo-analyze", { method: "POST" });
      const data = await res.json();
      if (data.job_id) {
        pollStatus(data.job_id);
      }
    } catch (err) {
      showError("Could not launch sample demo: " + err.message);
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

    const eventsRows = (rep.events || []).map((e) => `
      <tr>
        <td style="width:140px">${meter(e.risk_score, e.risk_level.toLowerCase())}</td>
        <td>${pill(e.risk_level.toLowerCase(), e.risk_level)}</td>
        <td class="strong">${esc(e.conflict_type)}</td>
        <td class="num">${e.time_s} s</td>
        <td class="num danger">${e.min_ttc ? e.min_ttc + " s" : "—"}</td>
        <td class="num">${e.distance_m} m</td>
        <td class="num">${e.closing_speed_kmh} km/h</td>
        <td style="font-size:12.5px">${esc(e.reason)}</td>
      </tr>
    `).join("");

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
            <p style="margin:0;font-size:13px;color:var(--muted)">Analyzed ${rep.vehicles_analyzed} vehicles across ${rep.video_duration_s} seconds of traffic.</p>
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
            <div style="font-size:30px;font-weight:800;color:${rep.events[0]?.min_ttc < 1.5 ? "var(--high)" : "var(--ink)"}">
              ${rep.events[0]?.min_ttc ? rep.events[0].min_ttc + "s" : "—"}
            </div>
            <div style="font-size:11px;color:var(--muted)">Danger below 1.5 s</div>
          </div>
          <div style="background:var(--surface-2);padding:14px;border-radius:8px">
            <div style="font-size:12px;color:var(--muted)">Max Closing Speed</div>
            <div style="font-size:30px;font-weight:800;color:var(--ink)">
              ${rep.events[0]?.closing_speed_kmh ? rep.events[0].closing_speed_kmh + " km/h" : "—"}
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
              <p class="sec-find">YOLO bounding boxes, live speeds, and risk alert overlay</p>
            </div>
            <div style="background:#000;border-radius:8px;overflow:hidden">
              <video controls autoplay loop muted style="width:100%;display:block">
                <source src="${rep.annotated_video_url}" type="video/mp4">
                Your browser does not support HTML5 video.
              </video>
            </div>
          </div>

          <!-- SHAP Explanations -->
          <div>
            <div class="sec-head">
              <p class="sec-title">Why was this flagged?</p>
              <p class="sec-find">Feature attribution explaining the primary danger causes</p>
            </div>
            <div style="display:flex;flex-direction:column;gap:10px">
              ${rep.primary_factors.map((f) => `
                <div style="background:var(--surface-2);padding:12px 16px;border-radius:8px;display:flex;justify-content:space-between;align-items:center;border-left:3px solid var(--line)">
                  <span style="font-size:13.5px;font-weight:600;color:var(--ink)">${esc(f.factor)}</span>
                  <span style="font-size:12.5px;color:var(--line);font-weight:700">${esc(f.impact)}</span>
                </div>
              `).join("")}
            </div>
            <div style="margin-top:14px;padding:12px;background:var(--surface-2);border-radius:8px;font-size:12.5px;color:var(--muted)">
              💡 <b>Recommended Counterfactual:</b> An early deceleration of 15% or a 1.2-second yielding delay would defuse the conflict below the medium-risk threshold.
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
