// Event explorer view — pick a conflict event, see vehicle paths, speed, and why it was flagged.
import { scene, config, fmtTtc, capitalize, eventsOf } from "../data.js";
import { render, chartColors as C } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, sectionHead, pill, esc, searchInput, enhanceTable } from "./ui.js";

// ---- data helpers ----
const FACTOR_NAMES = {
  ttc_capped: "Short time to collision", closing_speed: "High closing speed",
  distance: "Small gap", max_decel: "Hard braking", lateral_closing: "Sideways cut-in",
  rel_speed: "Large speed difference", heading_diff: "Conflicting directions",
  speed_max: "High speed", abs_lat: "Lateral offset", density: "Dense traffic",
  in_zone: "Inside the junction",
};

function fmtTime(s) {
  if (s == null || !isFinite(s)) return "—";
  const m = Math.floor(s / 60);
  const sec = Math.round(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

// ---- main render ----
export function renderEvents(root) {
  const sc = scene();
  const cfg = config();
  const danger = cfg.ttc_danger ?? 1.5;
  const label = sc ? sc.label : "";
  const evData = eventsOf();
  const events = evData?.events || [];
  const traj = evData?.traj || [];

  if (!events.length) {
    root.innerHTML =
      pageHead("Event explorer", `${esc(label)}`) +
      `<div class="empty"><p style="font-weight:600;color:var(--ink)">No conflicts were detected in this scene.</p></div>`;
    return;
  }

  // Sort by risk descending
  const sorted = [...events].sort((a, b) => b.risk_peak - a.risk_peak);

  // Build event selector
  const options = sorted
    .map(
      (e, i) =>
        `<option value="${i}">${e.type_name} between #${e.track_id_a} & #${e.track_id_b} at ${fmtTime(e.t_peak)} (${Math.round(e.risk_peak)}%)</option>`
    )
    .join("");

  const selectorHtml = `
    <div class="panel pad-lg" style="margin-bottom:20px">
      <div class="sec-head">
        <p class="sec-title">Select a conflict event</p>
        <p class="sec-find">Riskiest first — ${sorted.length} events total</p>
      </div>
      <div class="select-wrap" style="max-width:600px">
        <select id="event-pick" aria-label="Conflict event" style="width:100%;padding:10px 12px;background:var(--bg-card);color:var(--ink);border:1px solid var(--line);border-radius:6px;font-size:14px;font-family:inherit">
          ${options}
        </select>
      </div>
    </div>`;

  root.innerHTML = pageHead("Event explorer", `${esc(label)} · pick a conflict to see what happened and why it was flagged`) + selectorHtml + `<div id="event-detail"></div>`;

  const select = root.querySelector("#event-pick");
  const detail = root.querySelector("#event-detail");

  function showEvent(idx) {
    const e = sorted[idx];
    const a = e.track_id_a, b = e.track_id_b;

    // KPIs
    const kpiItems = [
      { label: "Risk score", value: `<span class="num">${Math.round(e.risk_peak)}%</span>`, note: `${e.risk_level} risk`, tone: e.risk_level === "high" ? "danger" : "" },
      { label: "Time to collision", value: `<span class="num">${fmtTtc(e.min_ttc)}</span>`, note: `danger below ${danger} s`, tone: e.min_ttc != null && e.min_ttc < danger ? "danger" : "" },
      { label: "Gap at peak", value: `<span class="num">${e.distance != null ? e.distance.toFixed(1) + " m" : "—"}</span>`, note: "distance between vehicles" },
      { label: "Closing speed", value: `<span class="num">${e.closing_speed != null ? (Math.abs(e.closing_speed) * 3.6).toFixed(0) + " km/h" : "—"}</span>`, note: e.closing_speed != null ? `${Math.abs(e.closing_speed).toFixed(1)} m/s` : "" },
      { label: "Duration", value: `<span class="num">${Math.max(e.t_end - e.t_start, 0.1).toFixed(1)} s</span>`, note: `${e.t_start.toFixed(1)}–${e.t_end.toFixed(1)} s` },
    ];

    const info = callout(
      `${pill(e.risk_level, capitalize(e.risk_level) + " risk")}&nbsp; <b>${e.type_name} conflict between vehicle #${a} and vehicle #${b}</b> at ${fmtTime(e.t_peak)}.<br>${esc(e.reason)}.`
    );

    // Factor chart
    const factors = e.factors || {};
    const factorKeys = Object.keys(factors).sort((x, y) => factors[y] - factors[x]);
    const factorPanel = factorKeys.length
      ? chartPanel({
          title: "Why the model flagged it",
          find: `${FACTOR_NAMES[e.primary_factor] || e.primary_factor} mattered most.`,
          height: Math.max(180, factorKeys.length * 28 + 60),
          option: {
            grid: { left: 4, right: 52, top: 6, bottom: 2, containLabel: true },
            tooltip: { trigger: "axis" },
            xAxis: { type: "value", show: false },
            yAxis: {
              type: "category",
              data: [...factorKeys].reverse().map((k) => FACTOR_NAMES[k] || k),
              axisLine: { show: false }, axisTick: { show: false },
              axisLabel: { color: "#f1eee3", fontSize: 13, fontFamily: "Overpass, system-ui, sans-serif" },
            },
            series: [{
              type: "bar", data: [...factorKeys].reverse().map((k) => factors[k]),
              barMaxWidth: 20,
              itemStyle: { color: C.accentStrong, borderRadius: [0, 2, 2, 0] },
              label: { show: true, position: "right", distance: 8, color: "#f1eee3", fontSize: 12.5, fontWeight: 600, formatter: (p) => `+${(+p.value).toFixed(2)}` },
            }],
          },
          caption: "Bar length is how much each factor pushed the risk score up (SHAP contribution).",
        })
      : null;

    // Path chart (scatter + lines for the two vehicles)
    const windowTraj = traj.filter((p) => p.t >= e.t_start - 3 && p.t <= e.t_end + 3);
    const pairTraj = windowTraj.filter((p) => p.track_id == a || p.track_id == b);
    const otherTraj = windowTraj.filter((p) => p.track_id != a && p.track_id != b);
    const trajA = pairTraj.filter((p) => p.track_id == a).sort((x, y) => x.t - y.t);
    const trajB = pairTraj.filter((p) => p.track_id == b).sort((x, y) => x.t - y.t);

    let pathPanel = null;
    if (pairTraj.length > 0) {
      const allX = pairTraj.map((p) => p.x);
      const allY = pairTraj.map((p) => p.y);
      const pad = 15;
      const xMin = Math.min(...allX, e.x_a ?? Infinity, e.x_b ?? Infinity) - pad;
      const xMax = Math.max(...allX, e.x_a ?? -Infinity, e.x_b ?? -Infinity) + pad;
      const yMin = Math.min(...allY, e.y_a ?? Infinity, e.y_b ?? Infinity) - pad;
      const yMax = Math.max(...allY, e.y_a ?? -Infinity, e.y_b ?? -Infinity) + pad;

      pathPanel = chartPanel({
        title: "Paths of the two vehicles",
        find: "Grey is other traffic. Crosses mark where each vehicle was at peak risk.",
        height: 380,
        option: {
          grid: { left: 8, right: 8, top: 10, bottom: 30, containLabel: true },
          tooltip: { trigger: "item" },
          legend: { show: true, top: 0, right: 0, textStyle: { color: "#c2beaf", fontSize: 12 } },
          xAxis: { type: "value", name: "x (m)", min: xMin, max: xMax, nameLocation: "middle", nameGap: 24, nameTextStyle: { color: "#a39f93", fontSize: 12 }, axisLine: { lineStyle: { color: "rgba(241,238,227,0.30)" } }, axisTick: { show: false }, axisLabel: { color: "#a39f93", fontSize: 12 }, splitLine: { show: false } },
          yAxis: { type: "value", name: "y (m)", min: yMin, max: yMax, nameTextStyle: { color: "#a39f93", fontSize: 12 }, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: "#a39f93", fontSize: 12 }, splitLine: { lineStyle: { color: "rgba(241,238,227,0.09)" } } },
          series: [
            // other traffic
            { name: "Other traffic", type: "scatter", data: otherTraj.map((p) => [p.x, p.y]), symbolSize: 3, itemStyle: { color: "rgba(241,238,227,0.30)" }, silent: true, z: 1 },
            // vehicle A path
            { name: `Vehicle #${a}`, type: "line", data: trajA.map((p) => [p.x, p.y]), showSymbol: false, lineStyle: { color: C.accentStrong, width: 2.5 }, itemStyle: { color: C.accentStrong }, z: 2 },
            // vehicle B path
            { name: `Vehicle #${b}`, type: "line", data: trajB.map((p) => [p.x, p.y]), showSymbol: false, lineStyle: { color: C.medium, width: 2.5 }, itemStyle: { color: C.medium }, z: 2 },
            // peak markers
            ...(e.x_a != null ? [{ type: "scatter", data: [[e.x_a, e.y_a]], symbol: "diamond", symbolSize: 14, itemStyle: { color: C.accentStrong, borderColor: "#fff", borderWidth: 2 }, z: 3, silent: true }] : []),
            ...(e.x_b != null ? [{ type: "scatter", data: [[e.x_b, e.y_b]], symbol: "diamond", symbolSize: 14, itemStyle: { color: C.medium, borderColor: "#fff", borderWidth: 2 }, z: 3, silent: true }] : []),
          ],
        },
      });
    }

    // Speed chart
    let speedPanel = null;
    if (pairTraj.length > 0) {
      speedPanel = chartPanel({
        title: "Speed of each vehicle",
        find: "Shaded band is the conflict window. A falling line means braking.",
        height: 240,
        option: {
          grid: { left: 8, right: 14, top: 30, bottom: 30, containLabel: true },
          legend: { show: true, top: 0, right: 0, textStyle: { color: "#c2beaf", fontSize: 12 } },
          tooltip: { trigger: "axis" },
          xAxis: { type: "value", name: "time (s)", nameLocation: "middle", nameGap: 24, nameTextStyle: { color: "#a39f93", fontSize: 12 }, axisLine: { lineStyle: { color: "rgba(241,238,227,0.30)" } }, axisTick: { show: false }, axisLabel: { color: "#a39f93", fontSize: 12 }, splitLine: { show: false } },
          yAxis: { type: "value", name: "speed (km/h)", nameTextStyle: { color: "#a39f93", fontSize: 12 }, min: 0, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: "#a39f93", fontSize: 12 }, splitLine: { lineStyle: { color: "rgba(241,238,227,0.09)" } } },
          series: [
            { name: `Vehicle #${a}`, type: "line", data: trajA.map((p) => [p.t, p.speed * 3.6]), showSymbol: false, lineStyle: { color: C.accentStrong, width: 2 }, itemStyle: { color: C.accentStrong }, z: 2 },
            { name: `Vehicle #${b}`, type: "line", data: trajB.map((p) => [p.t, p.speed * 3.6]), showSymbol: false, lineStyle: { color: C.medium, width: 2 }, itemStyle: { color: C.medium }, z: 2 },
          ],
          // conflict window shading
          ...(e.t_start != null ? { graphic: [{ type: "rect", shape: { x: 0, y: 0, width: 0, height: 0 }, invisible: true }] } : {}),
        },
      });
    }

    // Build layout
    const leftCol = pathPanel ? pathPanel.html : "";
    const rightCol = factorPanel ? factorPanel.html : `<section class="panel pad-lg"><p class="sec-title">Factor breakdown</p><p class="caption">No factor breakdown stored for this event.</p></section>`;

    detail.innerHTML =
      info +
      kpis(kpiItems, 0) +
      `<div class="grid c32">${leftCol}${rightCol}</div>` +
      (speedPanel ? speedPanel.html : "");

    // Mount charts
    if (pathPanel) pathPanel.mount(detail, render);
    if (factorPanel) factorPanel.mount(detail, render);
    if (speedPanel) speedPanel.mount(detail, render);
  }

  select.addEventListener("change", () => showEvent(+select.value));
  showEvent(0);
}
