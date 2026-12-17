// What-if analysis view — would a small change have defused the conflict?
import { whatifOf, scene, config, isRealVideoMode, overviewOf, notEvaluatedReason, dataSource, state } from "../data.js";
import { render, dumbbell, barList } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, callout, esc, pill, meter, searchInput, enhanceTable, disclosurePanel, apiRequest, setButtonBusy, showToast, upgradeAllControls } from "./ui.js";

function _renderSignalInterventionResult(interv, sigAnalysis) {
  if (!interv && !sigAnalysis) {
    return `<p class="caption" style="margin:6px 0 0">Run an optional signal timing or ROI-measured phase offset check to estimate risk reduction.</p>`;
  }
  const src = String(interv?.signal_source || sigAnalysis?.source_mode || "manual_phase_config");
  const isRoi = Boolean(sigAnalysis?.measured_from_roi) || src === "visual_roi_heuristic";
  const badgeText = isRoi ? "Measured from Supplied ROI (Visual Heuristic)" : `Signal Source: ${src}`;
  const groups = Object.entries(sigAnalysis?.signal_groups || {}).map(([sg, info]) => {
    const d = info.durations_s || {};
    return `${esc(sg)}: ${esc(info.observations ?? 0)} samples (R ${esc(d.red ?? 0)}s / Y ${esc(d.yellow ?? 0)}s / G ${esc(d.green ?? 0)}s)`;
  }).join(" | ");
  return `
    <div class="viol-row" style="margin-top:8px;cursor:default">
      <div class="viol-row-top">
        <span class="strong">${esc(interv?.intervention || "Signal Phase Offset")}</span>
        ${pill("info", badgeText)}
      </div>
      <div class="viol-row-detail">
        Events tested: <b>${esc(interv?.events_tested ?? 0)}</b> · Mean risk cut: <b>${esc(interv?.mean_risk_reduction_pts ?? 0)} pts</b>
        · Fidelity: ${esc(interv?.simulation_fidelity || "signal_phase_offset_proxy")}
        ${groups ? `<br><span>Timeline: ${groups}</span>` : ""}
        ${interv?.assumptions ? `<br><span style="color:var(--muted)">${esc(interv.assumptions)}</span>` : ""}
      </div>
    </div>`;
}

function _buildSignalDisclosure(rawReport) {
  const existingInterv = rawReport?.signal_intervention || null;
  const existingSig = rawReport?.signal_analysis || null;
  const srcLabel = existingSig?.measured_from_roi || existingInterv?.signal_source === "visual_roi_heuristic"
    ? "Measured from Supplied ROI"
    : (existingInterv?.signal_source || "Optional");
  return disclosurePanel({
    id: "whatif-signal-disclosure",
    title: "Signal Timing & ROI Intervention (Advanced)",
    subtitle: "Test an All-Red / Leading Pedestrian Interval (LPI) clearance delay using manual phase assumptions or a supplied signal-head ROI.",
    badge: esc(srcLabel),
    open: false,
    bodyHtml: `
      <div class="live-controls" style="gap:10px;margin-bottom:8px">
        <div class="live-field" style="min-width:140px">
          <label for="wf-sig-source">Signal Source</label>
          <div class="select-wrap">
            <select id="wf-sig-source">
              <option value="manual_phase_config">Manual Phase Config</option>
              <option value="visual_roi_heuristic">Supplied Signal ROI (Visual Heuristic)</option>
            </select>
          </div>
        </div>
        <div class="live-field" style="min-width:100px">
          <label for="wf-sig-delay">Delay Offset (s)</label>
          <input id="wf-sig-delay" class="live-input num" type="number" min="0.5" max="15" step="0.5" value="2.5" />
        </div>
        <div class="live-field" style="min-width:140px">
          <label for="wf-sig-roi-box">Optional ROI [x1,y1,x2,y2]</label>
          <input id="wf-sig-roi-box" class="live-input" type="text" placeholder="e.g. 40,20,80,120" />
        </div>
        <div class="live-field" style="min-width:105px">
          <label for="wf-sig-roi-orient">ROI Orientation</label>
          <div class="select-wrap">
            <select id="wf-sig-roi-orient">
              <option value="vertical">Vertical</option>
              <option value="horizontal">Horizontal</option>
            </select>
          </div>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" id="wf-sig-eval-btn">Evaluate Signal Intervention</button>
      </div>
      <div id="wf-sig-result">${_renderSignalInterventionResult(existingInterv, existingSig)}</div>`,
  });
}

function _bindSignalDisclosure(root, jobId) {
  upgradeAllControls(root);
  const btn = root.querySelector("#wf-sig-eval-btn");
  const outEl = root.querySelector("#wf-sig-result");
  const badgeEl = root.querySelector("#whatif-signal-disclosure .disclosure-badge");
  btn?.addEventListener("click", async () => {
    if (!jobId) {
      showToast("Analyze a real video job first to evaluate signal interventions.", "warn");
      return;
    }
    const srcSel = root.querySelector("#wf-sig-source")?.value || "manual_phase_config";
    const delayS = Number(root.querySelector("#wf-sig-delay")?.value || 2.5);
    const roiText = String(root.querySelector("#wf-sig-roi-box")?.value || "").trim();
    const orient = root.querySelector("#wf-sig-roi-orient")?.value || "vertical";
    let signalRois = null;
    if (roiText) {
      const nums = roiText.split(",").map((s) => Number(s.trim())).filter(Number.isFinite);
      if (nums.length !== 4 || nums[2] <= nums[0] + 8 || nums[3] <= nums[1] + 8) {
        showToast("ROI must be 4 pixel numbers: x1,y1,x2,y2 with x2 > x1 + 8 and y2 > y1 + 8.", "warn");
        return;
      }
      signalRois = [{ signal_group: "SG1", bbox: nums, orientation: orient }];
    }
    setButtonBusy(btn, true, "Evaluating…");
    try {
      const resp = await apiRequest("/api/v1/signals/intervention", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          delay_s: Number.isFinite(delayS) && delayS > 0 ? delayS : 2.5,
          signal_source: signalRois ? "visual_roi_heuristic" : srcSel,
          signal_rois: signalRois,
        }),
      });
      if (outEl) outEl.innerHTML = _renderSignalInterventionResult(resp.signal_intervention, resp.signal_analysis);
      if (badgeEl) {
        const isRoi = Boolean(resp.signal_analysis?.measured_from_roi) || resp.signal_intervention?.signal_source === "visual_roi_heuristic";
        badgeEl.textContent = isRoi ? "Measured from Supplied ROI" : String(resp.signal_intervention?.signal_source || srcSel);
      }
      showToast("Signal intervention evaluation updated.", "good");
    } catch (err) {
      if (outEl) outEl.innerHTML = `<p class="caption" style="color:var(--high)">${esc(err.message)}</p>`;
      showToast(err.message, "error");
    } finally {
      setButtonBusy(btn, false);
    }
  });
}

export function renderWhatif(root) {
  const w = whatifOf();
  const sc = scene();
  const ov = overviewOf();
  const label = sc ? sc.label : "";
  const cuts = config().level_cuts || { medium: 30, high: 60 };
  const sub = `${esc(label)} — replayed 20% slower or yielded 1 s later to measure conflict mitigation`;
  const activeJobId = isRealVideoMode() ? (dataSource().job_id || sc?.job_id || "") : "";
  const rawReport = state.activeVideoReport || null;

  if (!sc) {
    root.innerHTML =
      pageHead("What-If Mitigations", "Evaluate counterfactual speed reductions and yield delays on real flagged conflicts.") +
      `<div class="empty" role="status" style="padding:36px 24px">
        <p style="font-weight:700;color:var(--ink);margin:0 0 8px">No analyzed real video loaded yet</p>
        <p style="margin:0 0 18px;color:var(--muted)">Upload or select an analyzed real video to inspect counterfactual interventions.</p>
        <a class="btn btn-primary btn-sm" href="#/upload">Analyze a Real Video</a>
      </div>`;
    return;
  }

  if (!w || w.empty || !w.n) {
    if (isRealVideoMode() && (!ov || !ov.n)) {
      root.innerHTML =
        pageHead("What-If Mitigations", sub) +
        callout(notEvaluatedReason()
          ? `<b>This clip was not evaluated.</b> ${esc(notEvaluatedReason())}`
          : "<b>No counterfactuals (0 conflicts flagged):</b> no assessed moment reached the conflict risk alert threshold.") +
        (activeJobId ? _buildSignalDisclosure(rawReport) : "");
      if (activeJobId) _bindSignalDisclosure(root, activeJobId);
      return;
    }
    root.innerHTML = pageHead("What-If Mitigations", sub) +
      `<div class="empty" role="status"><p style="font-weight:600;color:var(--ink);margin:0 0 6px">No what-if counterfactuals recorded for this video.</p>
       <p style="margin:0 0 14px">No conflict event in this clip required counterfactual mitigation rows.</p>
       <a class="btn btn-secondary btn-sm" href="#/playground">Explore in Risk Calculator</a></div>` +
      (activeJobId ? _buildSignalDisclosure(rawReport) : "");
    if (activeJobId) _bindSignalDisclosure(root, activeJobId);
    return;
  }

  const kpiItems = [
    { label: "Events defused", value: `<span class="num">${w.defused} of ${w.n}</span>`, note: `risk brought under ${cuts.medium}%` },
    { label: "Average risk cut", value: `<span class="num">${w.avg_cut}%</span>`, note: "relative reduction (best change)" },
    { label: "Risk before → after", value: `<span class="num">${w.avg_before}% → ${w.avg_after}%</span>`, note: "average of tested events" },
    { label: "Most effective change", value: esc(w.best_change.name), note: `best for ${w.best_change.count} of ${w.n} events` },
  ];

  const dumb = chartPanel({
    title: "Risk before and after the best change",
    find: "Grey dot is the original risk, emerald dot is the risk after intervention. A longer line means a bigger win.",
    height: Math.max(280, 26 * w.dumbbell.length + 80),
    option: dumbbell(w.dumbbell, { refX: cuts.medium, refText: "medium risk" }),
  });
  const by = chartPanel({
    title: "Average risk cut by change",
    find: w.by_change.length ? `${w.by_change[0].name} cuts risk the most on average.` : "",
    height: 170,
    option: barList(w.by_change.map((b) => b.name), w.by_change.map((b) => b.cut), { suffix: "%" }),
    caption: "Relative percentage reduction in peak risk score, averaged over every event tested.",
  });

  const level = (v) => (v >= cuts.high ? "high" : v >= cuts.medium ? "medium" : "low");
  const rows = w.rows.map((r) => `<tr>
      <td class="num">${esc(r.when)}</td>
      <td class="strong">${esc(r.type)}</td>
      <td>${esc(r.vehicle)}</td>
      <td>${esc(r.change)}</td>
      <td class="num">${r.before == null ? "—" : r.before + "%"}</td>
      <td style="width:150px" data-sort="${r.after == null ? -1 : r.after}">${r.after == null ? "—" : meter(r.after, level(r.after))}</td>
      <td class="num">${r.reduction == null ? "—" : "-" + r.reduction + "%"}${r.secondary_risk_created ? ` ${pill("high", r.max_secondary_risk != null ? `new risk ${r.max_secondary_risk}%` : "new risk")}` : ""}</td>
    </tr>`).join("");

  const table = `<section class="panel pad-lg" id="whatif-all-sec">
      ${sectionHead(
        "All tested events",
        "The best change found for each event — search or click a column to sort.",
        `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <a class="btn btn-secondary btn-sm" href="#/playground">Explore in Risk Calculator</a>
          ${searchInput("Filter tested events…")}
        </div>`
      )}
      <div class="table-wrap"><table class="data" id="whatif-all-table" aria-label="Counterfactual intervention comparison per conflict event">
        <thead><tr>
          <th class="num">At</th><th>Type</th><th>Vehicle changed</th><th>Change</th>
          <th class="num">Risk before</th><th>Risk after</th><th class="num">Risk cut</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </section>`;

  let minCut = "";
  const mc = w.min_cut;
  if (mc && mc.n) {
    const mrows = mc.rows.map((r) => `<tr>
        <td class="num">${esc(r.when)}</td><td class="strong">${esc(r.type)}</td><td>${esc(r.vehicle)}</td>
        <td class="num">${r.cut == null ? "no slowdown up to 50% is enough" : "-" + r.cut + "%"}</td>
        <td class="num">${r.before == null ? "—" : r.before + "%"}</td>
        <td class="num">${r.after == null ? "—" : r.after + "%"}</td></tr>`).join("");
    minCut = disclosurePanel({
      id: "whatif-min-disclosure",
      title: "Minimum Slowdown Sweep (5% Steps up to 50%)",
      subtitle: `${mc.fixable} of ${mc.n} events can be brought under ${cuts.medium}% risk by slowing one vehicle` +
        (mc.median != null ? ` — median cut needed is ${mc.median}%.` : "."),
      badge: `${mc.fixable} / ${mc.n} fixable`,
      open: false,
      bodyHtml: `
        <div class="table-wrap"><table class="data" id="whatif-min-table" aria-label="Minimum speed slowdown required per conflict">
          <thead><tr><th class="num">At</th><th>Type</th><th>Vehicle slowed</th><th class="num">Speed cut needed</th>
          <th class="num">Risk before</th><th class="num">Risk after</th></tr></thead><tbody>${mrows}</tbody></table></div>
        <p class="caption">Slowdown starts 2 s before the conflict, in 5% steps up to 50%. Timing changes (delay) help conflicts between
        vehicles on crossing or opposing paths, but not a car closing in on a stopped queue; slowing helps both.</p>`,
    });
  }

  const sigDisclosure = _buildSignalDisclosure(rawReport);

  root.innerHTML =
    pageHead("What-If Mitigations", sub) + kpis(kpiItems, 0) +
    `<div class="grid c32">${dumb.html}${by.html}</div>` + table + minCut + sigDisclosure;

  dumb.mount(root, render);
  by.mount(root, render);
  const allTbl = root.querySelector("#whatif-all-table");
  const minTbl = root.querySelector("#whatif-min-table");
  if (minTbl) enhanceTable(minTbl);
  if (allTbl) enhanceTable(allTbl, { search: root.querySelector('#whatif-all-sec input[type="search"]') });
  _bindSignalDisclosure(root, activeJobId);
}
