// Model evidence view — how well the risk score works on held-out simulations, judged by SUMO's own conflict log.
import { evidence } from "../data.js";
import { render, barList } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, esc, enhanceTable } from "./ui.js";

const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const short = (m) =>
  m.replace("Baseline: ", "").replace("ML risk score (trained on SUMO label)", "ML risk score").replace(/ \(thr [\d.]+\)/, "");

export function renderEvidence(root) {
  const ev = evidence();
  const sub = "How well the risk score works on simulations it never saw, judged by SUMO's own conflict log.";
  if (!ev || !ev.event_level?.length) {
    root.innerHTML = pageHead("Model evidence", sub) +
      `<div class="empty"><p style="font-weight:600;color:var(--ink)">No evaluation results yet.</p>
       <p>Run <code>python scripts/evaluate.py</code>, then <code>python scripts/export_dashboard_data.py</code>.</p></div>`;
    return;
  }

  const rows = ev.event_level;
  const ml = rows.find((r) => r.method.startsWith("ML risk score (trained on SUMO"));
  const base = rows.find((r) => r.method.startsWith("Baseline: TTC now < 1.5"));
  const lede = callout(
    `<span class="lede">In short:</span> on ${ml.sumo_conflicts} conflicts that SUMO itself flagged in unseen scenes, the risk score catches
     <b>${pct(ml.event_recall)}</b> with <b>${ml.false_alarms_per_min.toFixed(1)}</b> false alarms a minute; a plain time-to-collision rule
     (under 1.5&nbsp;s) catches ${pct(base.event_recall)} with ${base.false_alarms_per_min.toFixed(1)}.`
  );

  const kpiItems = [
    { label: "Conflicts caught", value: `<span class="num">${pct(ml.event_recall)}</span>`, note: `TTC rule: ${pct(base.event_recall)}` },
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
    option: barList(ev.calibration.map((c) => String(c.band).replace("(-0.001", "[0").replace(/\.0/g, "").replace("100.01", "100")),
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
    `<span class="lede">Read with care:</span> everything here is simulation. SUMO's conflicts are near misses by its own
     time-to-collision and PET measures, not real crashes, and the test is four scenes from one random seed.
     Risk is the chance of a near miss within 2 s, not the chance of an accident. Real video has not been evaluated yet.`
  );

  root.innerHTML =
    pageHead("Model evidence", sub) + lede + kpis(kpiItems, 0) +
    `<div class="grid c2">${caught.html}${alarms.html}</div>` +
    `<div class="grid c2">${cal.html}${ablPanel ? ablPanel.html : ""}</div>` +
    modelTable + (shap ? shap.html : "") + limits;

  [caught, alarms, cal, ablPanel, shap].forEach((c) => c && c.mount(root, render));
  root.querySelectorAll("table.data").forEach((t) => enhanceTable(t));
}
