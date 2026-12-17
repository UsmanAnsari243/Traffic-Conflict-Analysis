// Overview view — high-level risk posture, calibration & uncertainty diagnostics,
// temporal/typology breakdown, and top conflicts.
import { overviewOf, scene, config, fmtInt, fmtTtc, capitalize, isRealVideoMode, dataSource, calibrationDiagnostics, notEvaluatedReason } from "../data.js";
import { render, stackedRisk, barList, histogram, chartColors as C } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, pill, meter, esc, searchInput, enhanceTable, disclosurePanel, bindDisclosureCharts } from "./ui.js";

function renderCalibrationDiagnosticsCard(diag, ds) {
  if (!diag) return "";
  const egoPct = diag.ego_motion_confidence != null ? `${Math.round(diag.ego_motion_confidence * 100)}%` : "—";
  const depthPct = diag.depth_confidence != null ? `${Math.round(diag.depth_confidence * 100)}%` : "—";
  const uncM = diag.baseline_uncertainty_m != null ? `±${Number(diag.baseline_uncertainty_m).toFixed(2)} m` : "Not measured";
  const validTracks = diag.valid_tracks ?? ds?.vehicles_analyzed ?? 0;
  const mountMeta = diag.camera_mount_type ? ` | Mount: ${diag.camera_mount_type}` : "";
  const limitText = Array.isArray(diag.calibration_limitations)
    ? diag.calibration_limitations.join("; ")
    : (diag.calibration_limitations ? String(diag.calibration_limitations) : "");
  const diagFind = (diag.uncertainty_summary || "Homography projection fidelity, optical ego-motion stability, and metric localization bounds.") +
    (limitText ? ` (${limitText})` : "");

  const bodyHtml = `
    <p class="sec-find" style="margin-bottom:14px">${esc(diagFind)}</p>
    <div class="diag-grid">
      <div class="diag-card">
        <div class="diag-lbl">Calibration Status</div>
        <div class="diag-val">${esc(diag.calibration_status || "Calibration not reported")}</div>
        <div class="diag-sub">Mode: <code>${esc(diag.calibration_mode || "unknown")}</code>${esc(mountMeta)}</div>
      </div>
      <div class="diag-card">
        <div class="diag-lbl">Ego-Motion Confidence</div>
        <div class="diag-val num">${esc(egoPct)}</div>
        <div class="diag-sub">${esc(diag.ego_speed_kmh != null ? `Host speed ~${diag.ego_speed_kmh} km/h` : `Odometry: ${diag.ego_motion || "static"}`)}</div>
      </div>
      <div class="diag-card">
        <div class="diag-lbl">Depth Estimation Confidence</div>
        <div class="diag-val num">${esc(depthPct)}</div>
        <div class="diag-sub">Baseline localization ${esc(uncM)}</div>
      </div>
      <div class="diag-card">
        <div class="diag-lbl">Camera Stability</div>
        <div class="diag-val">${esc(diag.camera_stability || "Stability not reported")}</div>
        <div class="diag-sub">${diag.vfr_detected == null ? "Frame timing not reported" : diag.vfr_detected ? "VFR timestamp compensation active" : "No VFR timing flagged"}</div>
      </div>
      <div class="diag-card" ${limitText ? `title="${esc(limitText)}"` : ""}>
        <div class="diag-lbl">Ground-Plane Validity</div>
        <div class="diag-val">${esc(diag.ground_plane_validity || "Not measured / not reported")}</div>
        <div class="diag-sub">${validTracks} valid road-user trajectory tracks${limitText ? ` — ${esc(limitText)}` : ""}</div>
      </div>
    </div>`;

  return disclosurePanel({
    id: "calib-diag-panel",
    title: "Calibration, Uncertainty & Measurement Confidence Diagnostics",
    subtitle: "Homography projection fidelity, optical ego-motion stability, and metric localization bounds.",
    badge: `${esc(diag.calibration_status || "Calibration not reported")} · ${esc(uncM)}`,
    open: false,
    cls: "calib-diag-panel",
    bodyHtml,
  });
}

export function renderOverview(root) {
  const ov = overviewOf();
  const sc = scene();
  const cfg = config();
  const danger = cfg.ttc_danger ?? 1.5;
  const cuts = cfg.level_cuts ?? { medium: 30, high: 60 };
  const label = sc ? sc.label : "";
  const realVideo = isRealVideoMode();
  const ds = dataSource();
  const diag = ov?.calibration_diagnostics || calibrationDiagnostics();

  if (!ov) {
    root.innerHTML =
      pageHead("Overview", "Real-video traffic conflict audit, kinematic risk posture & surrogate safety diagnostics.") +
      `<div class="empty" role="status" style="padding:36px 24px">
        <p style="font-weight:700;font-size:16px;color:var(--ink);margin:0 0 8px">No analyzed real video loaded yet</p>
        <p style="margin:0 0 18px;color:var(--muted)">Upload a traffic clip or connect a camera stream to inspect real trajectories, TTC/DRAC/MTTC metrics, TreeSHAP causes, and counterfactual interventions.</p>
        <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap">
          <a class="btn btn-primary btn-sm" href="#/upload">Analyze a Real Video</a>
          <a class="btn btn-secondary btn-sm" href="#/live">Open Live Stream</a>
        </div>
      </div>`;
    return;
  }

  const diagHtml = realVideo ? renderCalibrationDiagnosticsCard(diag, ds) : "";

  if (!ov.n) {
    const durNote = ov.duration_s ? `${ov.duration_s} s clip` : `${fmtInt(ov.minutes)} min`;
    const safePeakScore = ov.surrogate_conflict_score ?? ov.peak_risk;
    const unassessed = notEvaluatedReason();
    const partialNote = ds.assessment?.status === "partial" ? ` ${ds.assessment.reason}` : "";
    const safeKpis = [
      { label: "Overall Safety Rating", value: `<span class="num">${esc(ov.overall_rating || "NOT RATED")}</span>`, note: unassessed || "0 near-miss conflicts flagged" },
      { label: "Road Users Tracked", value: `<span class="num">${fmtInt(ov.vehicles)}</span>`, note: `Analyzed across ${durNote}` },
      { label: "Peak Conflict Risk", value: `<span class="num">${safePeakScore == null ? "—" : `${safePeakScore}%`}</span>`, note: "surrogate conflict score; not a crash probability" },
      { label: "Baseline Uncertainty", value: `<span class="num">${diag?.baseline_uncertainty_m != null ? `±${diag.baseline_uncertainty_m} m` : "Not measured"}</span>`, note: diag?.calibration_status || "Calibration not reported" },
    ];
    root.innerHTML =
      pageHead("Overview", unassessed ? `${esc(label)} — not evaluated` : `${esc(label)} — 0 conflicts detected (${fmtInt(ov.vehicles)} vehicles tracked)`) +
      kpis(safeKpis, 0) +
      diagHtml +
      callout(unassessed
        ? `<b>This clip was not evaluated.</b> ${esc(unassessed)} No safety rating or risk score is given.`
        : `No conflict was flagged: no assessed moment reached the surrogate alert threshold. This does not establish that the footage is conflict-free.${esc(partialNote)} <a href="#/hotspots" class="btn btn-secondary btn-sm" style="margin-left:8px;vertical-align:middle">Inspect Spatial Hotspots</a>`);
    return;
  }

  const n = ov.n;
  const timeDesc = realVideo && ov.duration_s
    ? `${ov.duration_s} s footage (${fmtInt(ov.vehicles)} road users)`
    : `${fmtInt(ov.minutes)} min (${fmtInt(ov.vehicles)} vehicles)`;
  const partial = ds.assessment?.status === "partial" ? `. Partial assessment: ${esc(ds.assessment.reason)}` : "";
  const sub = `${esc(label)} — <span class="num">${fmtInt(n)}</span> conflict event${n === 1 ? "" : "s"} in ${timeDesc}${partial}`;

  const per1k = ((n * 1000) / Math.max(ov.vehicles || 0, 1)).toFixed(1);
  const kpiItems = [
    { label: "High-risk events", value: `<span class="num">${fmtInt(ov.n_high)}</span>`, note: `of ${fmtInt(n)} conflicts`, tone: "danger" },
    { label: "Conflicts / min", value: `<span class="num">${ov.conflicts_per_min}</span>`, note: `scene frequency | ${per1k} per 1k veh` },
    { label: "Event Window Min TTC", value: `<span class="num">${fmtTtc(ov.closest_ttc)}</span>`, note: "closest call in window", tone: ov.closest_ttc != null && ov.closest_ttc < danger ? "danger" : "" },
    { label: "Median Peak Risk", value: `<span class="num">${ov.median_risk}%</span>`, note: "surrogate conflict score; not a crash probability" },
    { label: "Dominant type", value: esc(ov.top_type.name), note: `${pctOf(ov.top_type.count, n)} share` },
  ];

  const busyMax = Math.max(...ov.when.minutes.map((_, i) => ov.when.high[i] + ov.when.medium[i]), 0);
  const whenPanel = chartPanel({
    title: "Temporal Conflict Timeline",
    find: `Peak intensity: minute ${ov.when.busiest}:00–${ov.when.busiest + 1}:00 (${busyMax} events).`,
    height: 280,
    option: stackedRisk(
      ov.when.minutes.map(String),
      [
        { name: "High risk", data: ov.when.high, color: C.high },
        { name: "Medium risk", data: ov.when.medium, color: C.medium, top: true },
      ],
      { yName: "events" }
    ),
  });

  const typePanel = chartPanel({
    title: "Conflict Typology",
    find: `${ov.top_type.name} accounts for ${pctOf(ov.top_type.count, n)} of incidents.`,
    height: 280,
    option: barList(ov.types.map((t) => t.name), ov.types.map((t) => t.count)),
  });

  const riskRefs = Object.entries(cuts)
    .filter(([, cut]) => cut > (ov.risk_hist[0]?.x0 ?? 0))
    .map(([level, cut]) => ({ x: cut, text: `${level} >=${cut}%` }));
  const riskPanel = chartPanel({
    title: "Peak Risk Score Distribution",
    find: `Median event peak score is ${ov.median_risk}%.`,
    height: 250,
    option: histogram(ov.risk_hist, { xName: "peak risk score (%)", suffix: "%", refs: riskRefs }),
  });

  const ttcPanel = chartPanel({
    title: "Event Window Minimum Time-to-Collision",
    find: `${fmtInt(ov.n_danger)} events (${pctOf(ov.n_danger, n)}) dropped under ${danger} s.`,
    height: 250,
    option: histogram(ov.ttc_hist, { xName: "Event Window Min TTC (s), 6 = >=6 s", refs: [{ x: danger, text: `danger <${danger}s`, color: C.high }] }),
  });

  const rows = ov.top_events
    .map((e, idx) => {
      const winTtc = e.ttc != null ? `${Number(e.ttc).toFixed(2)} s` : "—";
      const instTtcVal = e.instantaneous_ttc ?? e.ttc_obb ?? e.ttc;
      const instTtc = instTtcVal != null ? `${Number(instTtcVal).toFixed(2)} s` : "—";
      const confStr = realVideo
        ? `${e.confidence != null ? `${Math.round(Number(e.confidence) * 100)}%` : "Confidence not reported"} (${e.uncertainty_m != null ? `±${Number(e.uncertainty_m).toFixed(2)} m` : "uncertainty not measured"})`
        : "Ground truth (simulation)";
      const rawModelVal = e.risk_model_peak ?? e.raw_model_score ?? null;
      const showModelPeak = Boolean(e.kinematic_override) && rawModelVal != null;
      const modelPeakNote = showModelPeak
        ? `<div class="num" style="font-size:11px;color:var(--muted);margin-top:3px">Raw ML ${Math.round(Number(rawModelVal))}% (override)</div>`
        : "";
      return `<tr class="row-click" data-rank="${idx}" title="Inspect event #${idx + 1} in Event Explorer">
        <td style="width:155px" data-sort="${e.risk}">${meter(e.risk, e.level)}${modelPeakNote}</td>
        <td>${pill(e.level, capitalize(e.level))}</td>
        <td class="strong">${esc(e.type)}</td>
        <td class="num">${esc(e.when)}</td>
        <td class="num${e.ttc != null && e.ttc < danger ? " danger" : ""}" data-sort="${e.ttc == null ? 999 : e.ttc}">${winTtc}</td>
        <td class="num" data-sort="${instTtcVal == null ? 999 : instTtcVal}">${instTtc}</td>
        <td class="num" style="font-size:12px">${esc(confStr)}</td>
        <td>${esc(e.reason)}</td>
      </tr>`;
    })
    .join("");

  const table = `<section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        "Riskiest Conflict Events",
        "Distinguishes Event Window Min TTC vs Instantaneous Frame TTC and per-event Measurement Confidence / Uncertainty (±m). Click or press Enter on any row to inspect in Event Explorer.",
        searchInput("Filter events…")
      )}
      <div class="table-wrap"><table class="data" aria-label="Riskiest conflict events">
        <thead><tr>
          <th>Peak Risk</th><th>Level</th><th>Type</th>
          <th class="num">Time</th><th class="num" title="Minimum TTC reached across the entire conflict window">Event Window Min TTC</th>
          <th class="num" title="Instantaneous frame TTC at peak risk moment">Instantaneous Frame TTC</th>
          <th class="num" title="Measurement confidence and metric localization uncertainty">Confidence / Uncertainty</th>
          <th>Primary Driver Summary</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </section>`;

  const distDisclosure = disclosurePanel({
    id: "overview-distributions-panel",
    title: "Risk & TTC Distributions",
    subtitle: "Peak risk score histogram and event window minimum Time-to-Collision distribution.",
    badge: `Median ${ov.median_risk == null ? "—" : `${ov.median_risk}%`} · Min TTC ${fmtTtc(ov.closest_ttc)}`,
    open: false,
    bodyHtml: `<div class="grid c2" style="margin-bottom:0">${riskPanel.html}${ttcPanel.html}</div>`,
  });

  root.innerHTML =
    pageHead("Overview", sub) +
    kpis(kpiItems, 0) +
    `<div class="grid c21">${whenPanel.html}${typePanel.html}</div>` +
    table +
    diagHtml +
    distDisclosure;

  whenPanel.mount(root, render);
  typePanel.mount(root, render);
  bindDisclosureCharts(root, [riskPanel, ttcPanel], render);

  const tbl = root.querySelector("table.data");
  enhanceTable(tbl, { search: root.querySelector('input[type="search"]') });
  tbl?.querySelectorAll("tbody tr[data-rank]").forEach((tr) => {
    tr.addEventListener("click", () => {
      location.hash = `#/events?rank=${tr.dataset.rank}`;
    });
  });
}

function pctOf(part, whole) {
  return whole ? `${Math.round((part / whole) * 100)}%` : "—";
}
