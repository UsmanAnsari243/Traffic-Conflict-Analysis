// What-if analysis view — would a small change have defused the conflict?
import { whatifOf, scene, config, isRealVideoMode, overviewOf } from "../data.js";
import { render, dumbbell, barList } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, callout, esc, meter, enhanceTable } from "./ui.js";

export function renderWhatif(root) {
  const w = whatifOf();
  const sc = scene();
  const ov = overviewOf();
  const label = sc ? sc.label : "";
  const cuts = config().level_cuts || { medium: 30, high: 60 };
  const sub = `${esc(label)} — replayed 20% slower or yielded 1 s later to measure conflict mitigation`;

  if (!w || w.empty || !w.n) {
    if (isRealVideoMode() && (!ov || !ov.n)) {
      root.innerHTML =
        pageHead("What-If Mitigations", sub) +
        callout("<b>No Counterfactual Interventions Required (0 Conflicts Flagged):</b> Every road user in this real video audit remained below the conflict risk alert threshold.");
      return;
    }
    root.innerHTML = pageHead("What-If Mitigations", sub) +
      `<div class="empty"><p style="font-weight:600;color:var(--ink);margin:0 0 6px">No what-if counterfactuals recorded for this scene.</p>
       <p style="margin:0">${isRealVideoMode() ? "No conflict event in this video clip had counterfactual mitigation rows." : "Run the full analysis to create counterfactuals, then re-run <code>python scripts/export_dashboard_data.py</code>."}</p></div>`;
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
      <td class="num">${r.reduction == null ? "—" : "-" + r.reduction + "%"}</td>
    </tr>`).join("");

  const table = `<section class="panel pad-lg">
      ${sectionHead("All tested events", "The best change found for each event — click a column to sort.")}
      <div class="table-wrap"><table class="data">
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
    minCut = `<section class="panel pad-lg">
      ${sectionHead("Smallest slowdown that defuses each event",
        `${mc.fixable} of ${mc.n} events can be brought under ${cuts.medium}% risk by slowing one vehicle` +
        (mc.median != null ? ` — the median cut needed is <b>${mc.median}%</b>.` : "."))}
      <div class="table-wrap"><table class="data">
        <thead><tr><th class="num">At</th><th>Type</th><th>Vehicle slowed</th><th class="num">Speed cut needed</th>
        <th class="num">Risk before</th><th class="num">Risk after</th></tr></thead><tbody>${mrows}</tbody></table></div>
      <p class="caption">Slowdown starts 2 s before the conflict, in 5% steps up to 50%. Timing changes (delay) help conflicts between
      vehicles on crossing or opposing paths, but not a car closing in on a stopped queue; slowing helps both.</p>
    </section>`;
  }

  root.innerHTML =
    pageHead("What-If Mitigations", sub) + kpis(kpiItems, 0) +
    `<div class="grid c32">${dumb.html}${by.html}</div>` + minCut + table;

  dumb.mount(root, render);
  by.mount(root, render);
  enhanceTable(root.querySelector("table.data"));
}
