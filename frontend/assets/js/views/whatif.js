// What-if analysis view — would a small change have defused the conflict?
import { whatifOf, scene, config, isRealVideoMode, overviewOf, notEvaluatedReason } from "../data.js";
import { render, dumbbell, barList } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, callout, esc, pill, meter, searchInput, enhanceTable, disclosurePanel } from "./ui.js";

export function renderWhatif(root) {
  const w = whatifOf();
  const sc = scene();
  const ov = overviewOf();
  const label = sc ? sc.label : "";
  const cuts = config().level_cuts || { medium: 30, high: 60 };
  const sub = `${esc(label)} — replayed 20% slower or yielded 1 s later to measure conflict mitigation`;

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
          : "<b>No counterfactuals (0 conflicts flagged):</b> no assessed moment reached the conflict risk alert threshold.");
      return;
    }
    root.innerHTML = pageHead("What-If Mitigations", sub) +
      `<div class="empty" role="status"><p style="font-weight:600;color:var(--ink);margin:0 0 6px">No what-if counterfactuals recorded for this video.</p>
       <p style="margin:0 0 14px">No conflict event in this clip required counterfactual mitigation rows.</p>
       <a class="btn btn-secondary btn-sm" href="#/playground">Explore in Risk Calculator</a></div>`;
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

  root.innerHTML =
    pageHead("What-If Mitigations", sub) + kpis(kpiItems, 0) +
    `<div class="grid c32">${dumb.html}${by.html}</div>` + table + minCut;

  dumb.mount(root, render);
  by.mount(root, render);
  const allTbl = root.querySelector("#whatif-all-table");
  const minTbl = root.querySelector("#whatif-min-table");
  if (minTbl) enhanceTable(minTbl);
  if (allTbl) enhanceTable(allTbl, { search: root.querySelector('#whatif-all-sec input[type="search"]') });
}
