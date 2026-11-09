// Overview view — how many conflicts in a scene, how risky, when and what kind.
import { overviewOf, scene, config, fmtInt, fmtTtc, capitalize } from "../data.js";
import { render, stackedRisk, barList, histogram, chartColors as C } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, pill, meter, esc, searchInput, enhanceTable } from "./ui.js";

export function renderOverview(root) {
  const ov = overviewOf();
  const sc = scene();
  const cfg = config();
  const danger = cfg.ttc_danger ?? 1.5;
  const cuts = cfg.level_cuts ?? { medium: 60, high: 80 };
  const label = sc ? sc.label : "";

  if (!ov) {
    root.innerHTML = pageHead("Overview", esc(label)) +
      `<div class="empty">No results for this scene yet.</div>`;
    return;
  }

  if (!ov.n) {
    root.innerHTML =
      pageHead("Overview", `${esc(label)} · no conflicts detected`) +
      callout("Every vehicle kept a safe distance in this scene — no conflicts were flagged.");
    return;
  }

  const n = ov.n;
  const sub = `${esc(label)} · <span class="num">${fmtInt(n)}</span> conflict events in ${fmtInt(ov.minutes)} minutes of traffic (${fmtInt(ov.vehicles)} vehicles)`;

  const lede = callout(
    `<span class="lede">In short:</span> the system found <b>${fmtInt(n)}</b> moments where two vehicles were on course to collide.
     <span class="danger">${fmtInt(ov.n_high)} of them (${pctOf(ov.n_high, n)}) are high risk</span>, and <span class="danger">${fmtInt(ov.n_danger)}
     came within ${danger} seconds of impact</span>. The most common situation is <b>${ov.top_type.name.toLowerCase()}</b>
     traffic (${fmtInt(ov.top_type.count)} events).`
  );

  const kpiItems = [
    { label: "High-risk events", value: `<span class="num">${fmtInt(ov.n_high)}</span>`, note: `of ${fmtInt(n)} conflicts`, tone: "danger" },
    { label: "Conflicts per minute", value: `<span class="num">${ov.conflicts_per_min}</span>`, note: "across the whole scene" },
    { label: "Closest call", value: `<span class="num">${fmtTtc(ov.closest_ttc)}</span>`, note: "shortest time to collision", tone: ov.closest_ttc != null && ov.closest_ttc < danger ? "danger" : "" },
    { label: "Typical risk score", value: `<span class="num">${ov.median_risk}%</span>`, note: "median of all events" },
    { label: "Most common type", value: esc(ov.top_type.name), note: `${pctOf(ov.top_type.count, n)} of events` },
  ];

  // when / what kind
  const busyMax = Math.max(...ov.when.minutes.map((_, i) => ov.when.high[i] + ov.when.medium[i]), 0);
  const whenPanel = chartPanel({
    title: "When conflicts happen",
    find: `Busiest minute: ${ov.when.busiest}:00–${ov.when.busiest + 1}:00 with ${busyMax} events.`,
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
    title: "What kind of conflict",
    find: `${ov.top_type.name} accounts for ${pctOf(ov.top_type.count, n)}.`,
    height: 280,
    option: barList(ov.types.map((t) => t.name), ov.types.map((t) => t.count)),
  });

  // how risky / how close
  const riskRefs = Object.entries(cuts)
    .filter(([, cut]) => cut > (ov.risk_hist[0]?.x0 ?? 0))
    .map(([level, cut]) => ({ x: cut, text: `${level} from here` }));
  const riskPanel = chartPanel({
    title: "How risky are the events",
    find: `Half the events score above ${ov.median_risk}%.`,
    height: 250,
    option: histogram(ov.risk_hist, { xName: "risk score (%)", suffix: "%", refs: riskRefs }),
  });

  const ttcPanel = chartPanel({
    title: "How close did vehicles get",
    find: `${fmtInt(ov.n_danger)} events (${pctOf(ov.n_danger, n)}) dropped below ${danger} s to impact.`,
    height: 250,
    option: histogram(ov.ttc_hist, { xName: "time to collision (s), 6 = 6 or more", refs: [{ x: danger, text: "danger zone ←", color: C.high }] }),
  });

  // riskiest events
  const rows = ov.top_events
    .map(
      (e) => `<tr>
        <td style="width:150px" data-sort="${e.risk}">${meter(e.risk, e.level)}</td>
        <td>${pill(e.level, capitalize(e.level))}</td>
        <td class="strong">${esc(e.type)}</td>
        <td class="num">${esc(e.when)}</td>
        <td class="num${e.ttc != null && e.ttc < danger ? " danger" : ""}" data-sort="${e.ttc == null ? -1 : e.ttc}">${e.ttc == null ? "—" : e.ttc.toFixed(1) + " s"}</td>
        <td>${esc(e.reason)}</td>
      </tr>`
    )
    .join("");
  const table = `<section class="panel pad-lg">
      <div class="sec-head">
        <div>
          <p class="sec-title">Riskiest events</p>
          <p class="sec-find">The ten highest-scoring conflicts — click a column to sort, or search.</p>
        </div>
        ${searchInput("Filter events…")}
      </div>
      <div class="table-wrap"><table class="data">
        <thead><tr>
          <th>Risk</th><th>Level</th><th>Type</th>
          <th class="num">At</th><th class="num">Time to collision</th><th>Why it was flagged</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      <div class="panel-foot">
        <a class="btn btn-primary" href="#/compare">Compare scenarios <span class="arrow">&rarr;</span></a>
      </div>
    </section>`;

  root.innerHTML =
    pageHead("Overview", sub, { scene: true }) +
    lede +
    kpis(kpiItems, 0) +
    `<div class="grid c21">${whenPanel.html}${typePanel.html}</div>` +
    `<div class="grid c2">${riskPanel.html}${ttcPanel.html}</div>` +
    table;

  whenPanel.mount(root, render);
  typePanel.mount(root, render);
  riskPanel.mount(root, render);
  ttcPanel.mount(root, render);

  enhanceTable(root.querySelector("table.data"), { search: root.querySelector('input[type="search"]') });
}

function pctOf(part, whole) {
  return whole ? `${Math.round((part / whole) * 100)}%` : "—";
}
