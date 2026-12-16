// Model evidence view — how well the risk score works on held-out simulations,
// plus active Real Video Audit calibration, uncertainty, and SHAP driver evidence when loaded into Studio.
import { evidence, isRealVideoMode, dataSource, calibrationDiagnostics, notEvaluatedReason } from "../data.js";
import { render, barList } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, pill, esc, enhanceTable, cleanDisplayName, apiRequest, setButtonBusy, showToast, disclosurePanel, bindDisclosureCharts } from "./ui.js";

const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const short = (m) =>
  String(m || "").replace("Baseline: ", "").replace("ML risk score (trained on SUMO label)", "ML risk score").replace(/ \(thr [\d.]+\)/, "");

function renderRealVideoEvidenceSection(realEv, diag, ds) {
  if (!realEv && !diag) return "";
  const d = diag || realEv?.calibration_diagnostics || {};
  const egoPct = d.ego_motion_confidence != null ? `${Math.round(d.ego_motion_confidence * 100)}%` : "—";
  const depthPct = d.depth_confidence != null ? `${Math.round(d.depth_confidence * 100)}%` : "—";
  const uncM = d.baseline_uncertainty_m != null ? `±${Number(d.baseline_uncertainty_m).toFixed(2)} m` : "Not measured";
  const name = cleanDisplayName(realEv?.video_filename || ds?.video_filename || ds?.job_id || "Real Video");
  const factors = realEv?.primary_factors || [];
  const rating = realEv?.overall_rating || ds?.overall_rating || "Not reported";
  const score = realEv?.surrogate_conflict_score ?? realEv?.peak_risk ?? ds?.surrogate_conflict_score ?? ds?.accident_probability;

  const facHtml = factors.length
    ? `<div class="shap-bar-list" style="margin-top:12px">
        ${factors.map((f) => {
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
        }).join("")}
      </div>`
    : `<p class="caption" style="margin-top:8px">${esc(notEvaluatedReason() || "No conflict events exceeded the alert threshold in this footage.")}</p>`;

  return `
    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        `Active Real Video Audit Evidence — ${name}`,
        "Calibration and uncertainty values appear only when reported by the analysis; missing measurements remain unknown.",
        pill("info", d.calibration_status || "Calibration not reported")
      )}
      <div class="diag-grid" style="margin-bottom:14px">
        <div class="diag-card">
          <div class="diag-lbl">Detector &amp; Tracker</div>
          <div class="diag-val">${esc(realEv?.detector || ds?.detector || "Not reported")}</div>
          <div class="diag-sub">Device: ${esc((realEv?.device || ds?.device || "Not reported").toUpperCase())} | ${realEv?.fps ?? ds?.fps ?? "FPS not reported"}${realEv?.fps != null || ds?.fps != null ? " FPS" : ""}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Calibration Status</div>
          <div class="diag-val">${esc(d.calibration_status || "Calibration not reported")}</div>
          <div class="diag-sub">${esc(d.ground_plane_validity || "Not measured / not reported")}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Ego-Motion Confidence</div>
          <div class="diag-val num">${esc(egoPct)}</div>
          <div class="diag-sub">${esc(d.camera_stability || "Stability not reported")}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Depth &amp; Localization Bound</div>
          <div class="diag-val num">${esc(depthPct)} (${esc(uncM)})</div>
          <div class="diag-sub">${d.valid_tracks ?? realEv?.vehicles_analyzed ?? 0} valid road-user tracks</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Audit Verdict (Surrogate Conflict Score)</div>
          <div class="diag-val num">${esc(rating)} (${score != null ? `${score}%` : "score not reported"})</div>
          <div class="diag-sub">${notEvaluatedReason() ? esc(notEvaluatedReason()) : `${realEv?.total_conflicts ?? ds?.total_conflicts ?? 0} conflict events flagged — surrogate score calibrated against synthetic conflict labels, not crashes`}</div>
        </div>
      </div>
      ${facHtml}
    </section>`;
}

export function renderEvidence(root) {
  const ev = evidence();
  const realVideo = isRealVideoMode();
  const ds = dataSource();
  const diag = calibrationDiagnostics();
  const realAudit = ev?.real_video_audit;

  const sub = realVideo
      ? `Video diagnostics for ${esc(cleanDisplayName(ds.video_filename || ds.job_id))}. Benchmark panels below are separate synthetic SUMO results, not results from this video.`
      : "Synthetic SUMO benchmark only: held-out simulator-generated scenarios judged by SUMO's conflict log.";

  const realSectionHtml = realVideo ? renderRealVideoEvidenceSection(realAudit, diag, ds) : "";

  if (!ev || !ev.event_level?.length) {
    root.innerHTML =
      pageHead("Model Evidence", sub) +
      realSectionHtml +
      `<div class="empty"><p style="font-weight:600;color:var(--ink)">No held-out simulation benchmark tables loaded.</p>
       <p>Run <code>python scripts/evaluate.py</code>, then <code>python scripts/export_dashboard_data.py</code>.</p></div>`;
    return;
  }

  const rows = ev.event_level;
  const ml = rows.find((r) => r.method.startsWith("ML risk score (trained on SUMO")) || rows[0];
  const base = rows.find((r) => r.method.startsWith("Baseline: TTC now < 1.5")) || rows[rows.length - 1];

  const kpiItems = [
    { label: "Conflicts caught", value: `<span class="num">${pct(ml.event_recall)}</span>`, note: `of ${ml.sumo_conflicts} SUMO conflicts (TTC rule: ${pct(base.event_recall)})` },
    { label: "Warned 1 s or more early", value: `<span class="num">${pct(ml.caught_1s_early)}</span>`, note: `TTC rule: ${pct(base.caught_1s_early)}` },
    { label: "Alerts that were real", value: `<span class="num">${pct(ml.event_precision)}</span>`, note: `TTC rule: ${pct(base.event_precision)}` },
    { label: "False alarms per minute", value: `<span class="num">${ml.false_alarms_per_min.toFixed(1)}</span>`, note: `TTC rule: ${base.false_alarms_per_min.toFixed(1)}` },
  ];

  const names = rows.map((r) => short(r.method));
  const caught = chartPanel({
    title: "Conflicts caught",
    find: "Share of SUMO-confirmed conflicts that got an alert in the 5 s before they happened.",
    height: 280,
    option: barList(names, rows.map((r) => Math.round(r.event_recall * 100)), { suffix: "%" }),
  });
  const alarms = chartPanel({
    title: "False alarms per minute",
    find: "Alerts with no SUMO conflict behind them. Lower is better.",
    height: 280,
    option: barList(names, rows.map((r) => r.false_alarms_per_min), { dp: 1 }),
  });

  const cal = chartPanel({
    title: "Score bands vs SUMO conflict rate",
    find: "Real conflict rate inside each predicted risk band, on unseen scenes.",
    height: 230,
    option: barList(ev.calibration.map((c) => String(c.band).replace("(-0.001", "[0").replace("100.01", "100").replace(/\.0\b/g, "")),
      ev.calibration.map((c) => Math.round(c.conflict_rate * 1000) / 10), { suffix: "%", dp: 0 }),
    caption: "Observed SUMO conflict rate in held-out simulated moments for each score band. This is not a real-world crash probability.",
  });
  // these three tables are not covered by the run's recorded hashes
  const historical = String(ev.auxiliary_results_provenance || "").startsWith("unverified")
    ? " Historical result: not bound to the hashes under Evaluation provenance."
    : "";
  const abl = (ev.ablation || []).filter((a) => a.variant.startsWith("without"));
  const ablPanel = abl.length ? chartPanel({
    title: "What the model relies on",
    find: "Accuracy lost (PR-AUC points ×100) when a group of inputs is removed and the model retrained.",
    height: 230,
    option: barList(abl.map((a) => a.variant.replace("without ", "")), abl.map((a) => Math.max(0, -a.pr_auc_change * 100)), { dp: 1 }),
    caption: "Road context (junction zone, traffic density) matters; braking and the simulation-only lane-change flag add nothing here." + historical,
  }) : null;

  const models = (ev.models || []).map((m) => `<tr>
      <td class="strong">${esc(m.model)}</td><td class="num">${m.pr_auc.toFixed(2)}</td><td class="num">${m.f1.toFixed(2)}</td>
      <td class="num">${pct(m.event_recall)}</td><td class="num">${m.false_alarms_per_min.toFixed(1)}</td></tr>`).join("");
  const modelTable = models ? `<section class="panel pad-lg">
      ${sectionHead("Model comparison", "Same inputs, same training scenes, same held-out test." + historical)}
      <div class="table-wrap"><table class="data" aria-label="Model benchmark comparison"><thead><tr><th>Model</th><th class="num">PR-AUC</th><th class="num">F1</th>
      <th class="num">Conflicts caught</th><th class="num">False alarms / min</th></tr></thead><tbody>${models}</tbody></table></div>
    </section>` : "";

  const shap = ev.shap?.length ? chartPanel({
    title: "What drives the score overall",
    find: `${ev.shap[0].name} matters most, then ${ev.shap[1].name.toLowerCase()} and ${ev.shap[2].name.toLowerCase()}.`,
    height: 330,
    option: barList(ev.shap.map((s) => s.name), ev.shap.map((s) => s.mean_abs_shap), { dp: 2 }),
    caption: "Mean absolute SHAP value per input over test moments — how much each moves the score." + historical,
  }) : null;

  const limits = callout(
    realVideo
      ? `<span class="lede">Separate evidence sources:</span> The video diagnostics above belong to this clip. The tables and charts below show synthetic held-out SUMO evaluation only; they do not measure this video's performance or real crash probability.`
      : `<span class="lede">Synthetic benchmark only:</span> These held-out SUMO results do not measure real-world crash probability or current video performance (${esc(ev.model_meta?.backend || "hist_gbm")}, ${esc(ev.model_meta?.features ?? 18)} features).`
  );
  const provenance = ev.evaluation_run || {};
  const provenanceMatched = provenance.model_artifact_match === "matched"
    && provenance.dataset_manifest_match === "matched"
    && provenance.export_integrity?.pairing_status === "matched";
  const provenanceNote = provenanceMatched
    ? `Checked when this data was exported, not against the files loaded now. Evaluation used model ${String(provenance.model_sha256 || "").slice(0, 12)}… and dataset manifest ${String(provenance.dataset_manifest_sha256 || "").slice(0, 12)}…; ${provenance.evaluation_split || "held-out test"} scenes: ${Number(provenance.test_scenes?.length || 0)}.`
    : "Model and dataset hashes are not both matched. These result files do not prove which exact model binary and dataset snapshot produced the displayed metrics.";
  const provenancePanel = `<section class="panel pad-lg" style="margin-top:20px">${sectionHead("Evaluation provenance", provenanceNote, pill(provenanceMatched ? "good" : "info", provenanceMatched ? "MATCHED AT EXPORT" : "UNVERIFIED"))}</section>`;

  const compPerScenario = ev.comprehensive?.per_scenario || {};
  const topoRows = Object.entries(compPerScenario).map(([sc, sd]) => `
    <tr>
      <td class="strong">${esc(sc)}</td>
      <td class="num">${sd.pr_auc != null ? Number(sd.pr_auc).toFixed(3) : "—"}</td>
      <td class="num">${sd.recall != null ? `${(Number(sd.recall) * 100).toFixed(1)}%` : "—"}</td>
      <td class="num">${sd.f1 != null ? Number(sd.f1).toFixed(3) : "—"}</td>
      <td>${pill(sd.provenance === "real_world_trajectory" ? "good" : "info", sd.provenance || "synthetic_sumo")}</td>
    </tr>
  `).join("");
  const topoTable = topoRows ? `<section class="panel pad-lg" style="margin-top:20px">
      ${sectionHead("Per-Topology Evaluation Breakdown", "Disaggregated PR-AUC, recall & F1 so strong highway metrics do not hide sparse rural/VRU weaknesses.")}
      <div class="table-wrap"><table class="data" aria-label="Per-topology model evaluation breakdown"><thead><tr><th>Topology / Scenario</th><th class="num">PR-AUC</th><th class="num">Recall</th><th class="num">F1</th><th>Provenance</th></tr></thead><tbody>${topoRows}</tbody></table></div>
    </section>` : "";

  const diagCharts = [caught, alarms, cal, ablPanel, shap].filter(Boolean);
  const chartsDisclosure = disclosurePanel({
    id: "evidence-charts-disclosure",
    title: "Held-Out Diagnostic Charts (Calibration, Ablation, Global SHAP)",
    subtitle: "Event recall, false-alarm rate, predicted risk calibration bands, feature ablation & global TreeSHAP.",
    badge: `${diagCharts.length} diagnostic chart${diagCharts.length === 1 ? "" : "s"}`,
    open: false,
    bodyHtml:
      `<div class="grid c2">${caught.html}${alarms.html}</div>` +
      `<div class="grid c2">${cal.html}${ablPanel ? ablPanel.html : ""}</div>` +
      (shap ? shap.html : ""),
  });

  const provenanceDisclosure = disclosurePanel({
    id: "evidence-provenance-disclosure",
    title: "Per-Topology Breakdown & Evaluation Provenance",
    subtitle: "Disaggregated per-scenario PR-AUC/recall/F1, SHA-256 export provenance & synthetic scope limits.",
    badge: provenanceMatched ? "MATCHED AT EXPORT" : "UNVERIFIED",
    open: false,
    bodyHtml: topoTable + provenancePanel + limits,
  });

  const computePanel = `
    <section class="panel pad-lg" id="compute-registry-panel" style="margin-top:20px">
      ${sectionHead("Active Model Registry & Compute Profiles", "SQLite model activation plus expandable local hardware probe & Google Colab GPU bundle generator.")}
      <div id="compute-hw-slot"><p class="caption">Loading hardware &amp; model registry…</p></div>
    </section>
  `;

  root.innerHTML =
    pageHead("Models, Evidence & Compute", sub) +
    realSectionHtml +
    kpis(kpiItems, 0) +
    modelTable +
    computePanel +
    chartsDisclosure +
    provenanceDisclosure;

  bindDisclosureCharts(root, diagCharts, render);
  root.querySelectorAll("table.data").forEach((t) => enhanceTable(t));

  async function loadComputeAndRegistry() {
    const slot = root.querySelector("#compute-hw-slot");
    if (!slot) return;
    try {
      const [hwR, modR, licR] = await Promise.all([
        apiRequest("/api/v1/system/hardware"),
        apiRequest("/api/v1/models"),
        apiRequest("/api/v1/system/license").catch(() => null),
      ]);
      const metaBox = typeof document !== "undefined" ? document.getElementById("agpl-notice-meta") : null;
      if (metaBox && licR) {
        metaBox.innerHTML = `
          <span>License: <code>${esc(licR.spdx_id || "AGPL-3.0-or-later")}</code></span>
          <span>Scope: <code>${esc(licR.usage_scope || "agpl_commercial_clean")}</code></span>
          <span>Source: <code>${esc(licR.corresponding_source?.license_file || "LICENSE")}</code></span>`;
      }
      const hw = hwR.hardware || {};
      const acc = hw.accelerator || {};
      const accelName = String(acc.accelerator || (hw.cuda_available ? "cuda" : hw.mps_available ? "mps" : "cpu")).toUpperCase();
      const gpuTier = String(hw.gpu_tier || acc.tier || (hw.cuda_available ? "cuda" : "cpu")).toUpperCase();
      const vramVal = hw.vram_gb ?? acc.vram_gb;
      const vramLabel = vramVal != null && Number(vramVal) > 0 ? `${vramVal} GB VRAM` : "No dedicated VRAM";
      const precision = String(hw.precision || acc.precision || "float32");
      const ortProvider = String(hw.preferred_ort_provider || acc.onnxruntime?.preferred_provider || "CPUExecutionProvider");
      const prof = hwR.active_profile || {};
      const mods = modR.models || [];
      const riskMods = mods.filter((m) => m.model_type === "risk");
      const detMods = mods.filter((m) => m.model_type === "detector");
      const hwBadge = hw.cuda_available
        ? `${hw.gpu_name || "CUDA GPU"} · ${gpuTier} · ${precision}`
        : hw.mps_available
          ? `Apple MPS · ${precision}`
          : `CPU · ${ortProvider}`;
      const hwGridHtml = `
        <div class="diag-grid" style="margin-bottom:14px">
          <div class="diag-card"><div class="diag-lbl">Runtime Accelerator</div><div class="diag-val">${esc(accelName)} (${esc(gpuTier)})</div><div class="diag-sub">${esc(vramLabel)} | Precision: ${esc(precision)}</div></div>
          <div class="diag-card"><div class="diag-lbl">ONNX Runtime Provider</div><div class="diag-val">${esc(ortProvider)}</div><div class="diag-sub">${esc((hw.onnxruntime_providers || []).join(", ") || "CPU fallback")}</div></div>
          <div class="diag-card"><div class="diag-lbl">CPU / Threads</div><div class="diag-val">${esc(hw.cpu_logical ?? "—")} logical</div><div class="diag-sub">${esc(hw.processor || "CPU")}</div></div>
          <div class="diag-card"><div class="diag-lbl">System Memory</div><div class="diag-val num">${esc(hw.ram_total_gb ?? "—")} GB</div><div class="diag-sub">${esc(hw.ram_available_gb ?? "—")} GB free | Disk ${esc(hw.disk_free_gb ?? "—")} GB</div></div>
          <div class="diag-card"><div class="diag-lbl">CUDA / MPS Device</div><div class="diag-val">${hw.cuda_available ? esc(hw.gpu_name || "CUDA") : hw.mps_available ? "Apple Silicon MPS" : "None (CPU-Only)"}</div><div class="diag-sub">${hw.cuda_available ? esc(`${vramLabel} (${hw.device || "cuda:0"})`) : "Lightweight/Balanced recommended"}</div></div>
          <div class="diag-card"><div class="diag-lbl">Active Profile</div><div class="diag-val">${esc(prof.name || "Balanced")}</div><div class="diag-sub">imgsz=${esc(prof.imgsz ?? "—")} | stride=${esc(prof.frame_stride ?? "—")}</div></div>
          <div class="diag-card"><div class="diag-lbl">Colab Offload</div><div class="diag-val">Optional</div><div class="diag-sub"><button type="button" class="btn btn-secondary btn-sm" id="colab-bundle-btn">Prepare Colab Job Spec</button></div></div>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:end;margin-bottom:10px">
          <div style="min-width:180px;flex:1">
            <label for="ev-risk-select" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Risk Model (.pt / .joblib)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="ev-risk-select" class="live-input" aria-label="Select risk model" style="flex:1;min-width:140px">
                ${riskMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">None registered</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="ev-risk-act-btn"${riskMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
          <div style="min-width:180px;flex:1">
            <label for="ev-det-select" style="display:block;font-size:12px;color:var(--muted);margin-bottom:4px">Detector Model (.pt / .onnx)</label>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <select id="ev-det-select" class="live-input" aria-label="Select detector model" style="flex:1;min-width:140px">
                ${detMods.map((m) => `<option value="${esc(m.model_id)}"${m.is_active ? " selected" : ""}>${esc(m.model_id)} (${esc(m.backend)})</option>`).join("") || `<option value="">None registered</option>`}
              </select>
              <button type="button" class="btn btn-secondary btn-sm" id="ev-det-act-btn"${detMods.length ? "" : " disabled"}>Activate</button>
            </div>
          </div>
        </div>
        <div id="colab-bundle-msg" class="caption" role="status" style="margin-bottom:4px"></div>`;

      slot.innerHTML = `
        <div class="table-wrap" style="margin-bottom:16px"><table class="data" aria-label="Registered machine learning and detector models">
          <thead><tr><th>Model ID</th><th>Type</th><th>Format</th><th>Version</th><th>Backend</th><th>Provenance</th><th>Status</th><th>SHA-256</th><th>Action</th></tr></thead>
          <tbody>
            ${mods.map((m) => {
              const pStr = String(m.path || "");
              const ext = pStr.includes(".") ? `.${pStr.split(".").pop().toLowerCase()}` : String(m.backend || "—");
              return `
              <tr>
                <td class="strong">${esc(m.model_id)}</td>
                <td>${esc(m.model_type)}</td>
                <td class="num">${esc(ext)}</td>
                <td class="num">${esc(m.version)}</td>
                <td>${esc(m.backend)}</td>
                <td>${esc(m.provenance)}</td>
                <td>${pill(m.is_active ? "good" : "info", m.is_active ? "ACTIVE" : "Registered")}</td>
                <td class="num">${esc(String(m.sha256 || "").slice(0, 12))}</td>
                <td>${m.is_active ? "—" : `<button type="button" class="btn btn-secondary btn-sm model-act-btn" data-id="${esc(m.model_id)}">Activate</button>`}</td>
              </tr>`;
            }).join("") || `<tr><td colspan="9">No registered models.</td></tr>`}
          </tbody>
        </table></div>
        ${disclosurePanel({
          id: "colab-offload-disclosure",
          title: "Hardware Probe, Model Selector & Colab GPU Offload",
          subtitle: "Inspect accelerator tier, precision, ONNX Runtime provider, switch .pt/.joblib models, or prepare a Colab job manifest.",
          badge: esc(hwBadge),
          open: false,
          cls: "colab-offload-panel",
          bodyHtml: hwGridHtml,
        })}
      `;

      const cbBtn = slot.querySelector("#colab-bundle-btn");
      cbBtn?.addEventListener("click", async () => {
        const msg = slot.querySelector("#colab-bundle-msg");
        setButtonBusy(cbBtn, true, "Preparing…");
        try {
          const res = await apiRequest("/api/v1/compute/colab-bundle", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ job_type: "retrain_and_export", backend: "auto", dataset: "hybrid" }),
          });
          if (msg) msg.textContent = `Prepared reproducible Colab job manifest at ${res.manifest_path}`;
          showToast(`Prepared Colab manifest (${res.job?.job_id || "spec"})`, "good");
        } catch (err) {
          if (msg) msg.textContent = `Error: ${err.message}`;
          showToast(err.message, "error");
        } finally {
          setButtonBusy(cbBtn, false);
        }
      });

      slot.querySelectorAll(".model-act-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          setButtonBusy(btn, true, "Activating…");
          try {
            await apiRequest("/api/v1/models/activate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model_id: btn.dataset.id }),
            });
            showToast(`Activated model ${btn.dataset.id}`, "good");
            await loadComputeAndRegistry();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      });

      const bindSelectAct = (btnSel, selEl) => {
        const btn = slot.querySelector(btnSel);
        const sel = slot.querySelector(selEl);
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
            await loadComputeAndRegistry();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      };
      bindSelectAct("#ev-risk-act-btn", "#ev-risk-select");
      bindSelectAct("#ev-det-act-btn", "#ev-det-select");
    } catch (err) {
      slot.innerHTML = `<div class="empty" style="padding:18px;text-align:left">
        <p style="margin:0 0 4px;font-weight:600;color:var(--ink)">Hardware &amp; Registry Probe Unavailable</p>
        <p style="margin:0;color:var(--muted);font-size:13px">${esc(err.message || "Start api_server.py to inspect hardware capabilities & SQLite model registry.")}</p>
      </div>`;
    }
  }
  loadComputeAndRegistry();
}
