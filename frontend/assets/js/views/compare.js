// Compare scenarios view — controlled SUMO simulations side by side (+ active Real Video Audit when loaded into Studio).
import { compare, fmtInt, scenes, setScene, isRealVideoMode, dataSource, resetToSimulationBaseline } from "../data.js";
import { render, stackedRisk, barList, chartColors as C } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, callout, esc, enhanceTable, cleanDisplayName } from "./ui.js";

export function renderCompare(root) {
  const cmp = compare();
  const realVideo = isRealVideoMode();
  const ds = dataSource();

  if (!cmp || !cmp.per_scenario?.length) {
    root.innerHTML =
      pageHead("Scenario Compare", "Four controlled traffic simulations, from calm traffic to near misses.") +
      `<div class="empty"><p style="font-weight:600;color:var(--ink)">No comparison results yet.</p>
       <p>Run e.g. <code>python scripts/run_simulation.py --scenario near_miss --seed 7</code> for each scenario, then re-export.</p></div>`;
    return;
  }

  const per = cmp.per_scenario;
  const names = per.map((p) => p.name);

  // KPIs
  const kpiItems = per.map((p) => ({
    label: p.name,
    value: `<span class="num">${fmtInt(p.high)}</span>`,
    note: `high-risk of ${fmtInt(p.events)} events` + (p.sumo == null ? (p.scenario === "real_video" ? " — Real Video Audit" : "") : ` — SUMO log: ${fmtInt(p.sumo)}`),
  }));

  const realBanner = realVideo
    ? callout(`<b>Real Video Audit Benchmark Comparison:</b> Comparing <b>${esc(cleanDisplayName(ds.video_filename || ds.job_id))}</b> (${fmtInt(ds.total_conflicts)} total conflicts, ${ds.accident_probability ?? 0}% peak risk) against the 4 SUMO simulation benchmark regimes.`)
    : "";

  // charts
  const stacked = chartPanel({
    title: "Conflicts per run by risk level",
    find: `${worst(per)} produces the most high-risk events (${fmtInt(Math.max(...per.map((p) => p.high)))} per run).`,
    height: 310,
    option: stackedRisk(names, [
      { name: "High risk", data: per.map((p) => p.high), color: C.high },
      { name: "Medium risk", data: per.map((p) => p.medium), color: C.medium, top: true },
    ], { yName: "events per run", left: 20 }),
  });

  const share = chartPanel({
    title: "Share of events that are high risk",
    find: cmp.share.length ? `Highest in ${cmp.share[0].name.toLowerCase()}.` : "",
    height: 310,
    option: barList(cmp.share.map((s) => s.name), cmp.share.map((s) => s.share), { suffix: "%" }),
  });

  // runs table
  const rows = cmp.runs
    .map(
      (r) => `<tr>
        <td class="strong">${esc(r.scenario)}</td>
        <td>${esc(r.scene)}</td>
        <td class="num">${fmtInt(r.events)}</td>
        <td class="num">${fmtInt(r.high)}</td>
        <td class="num">${fmtInt(r.medium)}</td>
        <td class="num">${r.median_risk == null ? "—" : Math.round(r.median_risk) + "%"}</td>
        <td class="num">${r.sumo == null ? "—" : fmtInt(r.sumo)}</td>
      </tr>`
    )
    .join("");
  const nRuns = cmp.runs.length;
  const nScen = new Set(cmp.runs.map((r) => r.scenario)).size;
  const table = `<section class="panel pad-lg">
      ${sectionHead("Every run", `${nRuns} runs across ${nScen} scenarios. Click any scenario card above to inspect it in Overview.`)}
      <div class="table-wrap"><table class="data">
        <thead><tr>
          <th>Scenario</th><th>Run</th>
          <th class="num">Conflicts</th><th class="num">High risk</th>
          <th class="num">Medium risk</th><th class="num">Median risk score</th><th class="num" title="Conflicts flagged by SUMO's own safety log, independent of this model">SUMO-confirmed</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </section>`;

  root.innerHTML =
    pageHead(
      "Scenario Compare",
      realVideo
        ? `Benchmarking active Real Video Audit (${esc(cleanDisplayName(ds.video_filename || ds.job_id))}) against controlled SUMO traffic regimes.`
        : "Four controlled traffic simulations, from calm traffic to near misses, plus the same junction after a safety fix."
    ) +
    realBanner +
    kpis(kpiItems, cmp.lead ?? 0) +
    `<div class="grid c32">${stacked.html}${share.html}</div>` +
    table;

  stacked.mount(root, render);
  share.mount(root, render);

  enhanceTable(root.querySelector("table.data"));

  // make each scenario KPI card open that scenario's scene in Overview
  const cards = root.querySelectorAll(".kpis .kpi");
  per.forEach((p, i) => {
    const card = cards[i];
    if (!card) return;
    card.classList.add("clickable");
    card.setAttribute("role", "button");
    card.tabIndex = 0;
    card.title = `Open ${p.name} in Overview`;
    const go = () => {
      const sc = scenes().find((s) => s.scenario === p.scenario && s.events > 0) ||
        scenes().find((s) => s.scenario === p.scenario);
      if (sc) {
        setScene(sc.id);
        location.hash = "#/overview";
      } else if (realVideo && p.scenario !== "real_video") {
        resetToSimulationBaseline();
        const baseSc = scenes().find((s) => s.scenario === p.scenario && s.events > 0) ||
          scenes().find((s) => s.scenario === p.scenario);
        if (baseSc) setScene(baseSc.id);
        location.hash = "#/overview";
      }
    };
    card.addEventListener("click", go);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
    });
  });
}

function worst(per) {
  return per.reduce((a, b) => (b.high > a.high ? b : a), per[0]).name;
}
