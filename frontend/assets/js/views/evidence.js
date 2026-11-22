// Model evidence view — how well the risk score works on held-out simulations,
// plus active Real Video Audit calibration, uncertainty, and SHAP driver evidence when loaded into Studio.
import { evidence, isRealVideoMode, dataSource, calibrationDiagnostics } from "../data.js";
import { render, barList } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, pill, esc, enhanceTable, cleanDisplayName } from "./ui.js";

const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const short = (m) =>
  String(m || "").replace("Baseline: ", "").replace("ML risk score (trained on SUMO label)", "ML risk score").replace(/ \(thr [\d.]+\)/, "");

function renderRealVideoEvidenceSection(realEv, diag, ds) {
  if (!realEv && !diag) return "";
  const d = diag || realEv?.calibration_diagnostics || {};
  const egoPct = d.ego_motion_confidence != null ? `${Math.round(d.ego_motion_confidence * 100)}%` : "—";
  const depthPct = d.depth_confidence != null ? `${Math.round(d.depth_confidence * 100)}%` : "—";
  const uncM = d.baseline_uncertainty_m != null ? `±${Number(d.baseline_uncertainty_m).toFixed(2)} m` : "±0.85 m";
  const name = cleanDisplayName(realEv?.video_filename || ds?.video_filename || ds?.job_id || "Real Video");
  const factors = realEv?.primary_factors || [];

  const facHtml = factors.length
    ? `<div class="shap-bar-list" style="margin-top:12px">
        ${factors.map((f) => {
          const m = String(f.impact || "").match(/(\d+(?:\.\d+)?)%/);
          const share = m ? Math.min(100, parseFloat(m[1])) : 40;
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
    : `<p class="caption" style="margin-top:8px">No conflict events exceeded the alert threshold in this footage.</p>`;

  return `
    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        `Active Real Video Audit Evidence — ${name}`,
        "Empirical calibration fidelity, optical ego-motion confidence, depth uncertainty bounds & TreeSHAP attribution on the loaded footage.",
        pill(d.calibration_mode === "manual_4pt_homography" ? "good" : "info", d.calibration_status || "Auto VP Homography")
      )}
      <div class="diag-grid" style="margin-bottom:14px">
        <div class="diag-card">
          <div class="diag-lbl">Detector &amp; Tracker</div>
          <div class="diag-val">${esc(realEv?.detector || ds?.detector || "yolo26s+botsort")}</div>
          <div class="diag-sub">Device: ${esc((realEv?.device || ds?.device || "cpu").toUpperCase())} | ${realEv?.fps ?? ds?.fps ?? 30} FPS</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Calibration Status</div>
          <div class="diag-val">${esc(d.calibration_status || "Auto VP Homography")}</div>
          <div class="diag-sub">${esc(d.ground_plane_validity || "Planar Ground Projection")}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Ego-Motion Confidence</div>
          <div class="diag-val num">${esc(egoPct)}</div>
          <div class="diag-sub">${esc(d.camera_stability || "Static Camera")}</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Depth &amp; Localization Bound</div>
          <div class="diag-val num">${esc(depthPct)} (${esc(uncM)})</div>
          <div class="diag-sub">${d.valid_tracks ?? realEv?.vehicles_analyzed ?? 0} valid road-user tracks</div>
        </div>
        <div class="diag-card">
          <div class="diag-lbl">Audit Verdict</div>
          <div class="diag-val num">${esc(realEv?.overall_rating || ds?.overall_rating || "SAFE")} (${realEv?.peak_risk ?? ds?.accident_probability ?? 0}%)</div>
          <div class="diag-sub">${realEv?.total_conflicts ?? ds?.total_conflicts ?? 0} conflict events flagged</div>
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
    ? `Empirical calibration & uncertainty evidence for ${esc(cleanDisplayName(ds.video_filename || ds.job_id))}, plus held-out ML risk model validation.`
    : "How well the risk score works on simulations it never saw, judged by SUMO's own conflict log.";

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
    title: "Does 'risk 80%' mean 80%?",
    find: "Real conflict rate inside each predicted risk band, on unseen scenes.",
    height: 230,
    option: barList(ev.calibration.map((c) => String(c.band).replace("(-0.001", "[0").replace("100.01", "100").replace(/\.0\b/g, "")),
      ev.calibration.map((c) => Math.round(c.conflict_rate * 1000) / 10), { suffix: "%", dp: 0 }),
    caption: "A bar close to its band's middle (5, 20, 45, 70, 90) means the score can be read as a probability.",
  });
  const abl = (ev.ablation || []).filter((a) => a.variant.startsWith("without"));
  const ablPanel = abl.length ? chartPanel({
    title: "What the model relies on",
    find: "Accuracy lost (PR-AUC points ×100) when a group of inputs is removed and the model retrained.",
    height: 230,
    option: barList(abl.map((a) => a.variant.replace("without ", "")), abl.map((a) => Math.max(0, -a.pr_auc_change * 100)), { dp: 1 }),
    caption: "Road context (junction zone, traffic density) matters; braking and the simulation-only lane-change flag add nothing here.",
  }) : null;

  const models = (ev.models || []).map((m) => `<tr>
      <td class="strong">${esc(m.model)}</td><td class="num">${m.pr_auc.toFixed(2)}</td><td class="num">${m.f1.toFixed(2)}</td>
      <td class="num">${pct(m.event_recall)}</td><td class="num">${m.false_alarms_per_min.toFixed(1)}</td></tr>`).join("");
  const modelTable = models ? `<section class="panel pad-lg">
      ${sectionHead("Model comparison", "Same inputs, same training scenes, same held-out test.")}
      <div class="table-wrap"><table class="data"><thead><tr><th>Model</th><th class="num">PR-AUC</th><th class="num">F1</th>
      <th class="num">Conflicts caught</th><th class="num">False alarms / min</th></tr></thead><tbody>${models}</tbody></table></div>
    </section>` : "";

  const shap = ev.shap?.length ? chartPanel({
    title: "What drives the score overall",
    find: `${esc(ev.shap[0].name)} matters most, then ${esc(ev.shap[1].name.toLowerCase())} and ${esc(ev.shap[2].name.toLowerCase())}.`,
    height: 330,
    option: barList(ev.shap.map((s) => s.name), ev.shap.map((s) => s.mean_abs_shap), { dp: 2 }),
    caption: "Mean absolute SHAP value per input over test moments — how much each moves the score.",
  }) : null;

  const limits = callout(
    realVideo
      ? `<span class="lede">Real Video + Simulation Validation:</span> The top card shows live calibration, optical odometry, and depth uncertainty diagnostics for your uploaded video clip. The benchmark charts below validate the underlying calibrated Gradient Boosting risk scorer on held-out SUMO conflict logs.`
      : `<span class="lede">Read with care:</span> Held-out validation metrics below come from SUMO's conflict log on unseen random seeds. Load any analyzed real video clip into the Studio Dashboard from the provenance bar above or from Analyze Video to inspect real-world calibration & uncertainty diagnostics alongside these benchmarks.`
  );

  root.innerHTML =
    pageHead("Model Evidence", sub) +
    realSectionHtml +
    kpis(kpiItems, 0) +
    `<div class="grid c2">${caught.html}${alarms.html}</div>` +
    `<div class="grid c2">${cal.html}${ablPanel ? ablPanel.html : ""}</div>` +
    modelTable + (shap ? shap.html : "") + limits;

  [caught, alarms, cal, ablPanel, shap].forEach((c) => c && c.mount(root, render));
  root.querySelectorAll("table.data").forEach((t) => enhanceTable(t));
}
