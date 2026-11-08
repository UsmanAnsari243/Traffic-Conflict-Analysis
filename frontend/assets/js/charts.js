// ECharts option builders themed to the analyst design system.
// echarts is loaded globally from the CDN <script> in index.html.

const C = {
  accent: "#5a2f62",        // deep aubergine data (gradients darken further)
  accentStrong: "#3a1d40",
  accentSoft: "rgba(90,47,98,0.14)",
  high: "#e0502f",          // ember red
  medium: "#f2a51f",        // marigold
  good: "#3f8a6c",
  ink: "#26132b",           // aubergine-black text
  ink2: "#57475b",
  muted: "#6c5f70",
  grid: "rgba(38,19,43,0.08)",
  line: "rgba(38,19,43,0.14)",
  road: "#c8c1cb",
  surface: "#f7f5f8",       // bar separators on frosted cards
};

const FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif";

// darken a hex colour toward black by fraction f
function darken(hex, f = 0.4) {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.round(((n >> 16) & 255) * (1 - f));
  const g = Math.round(((n >> 8) & 255) * (1 - f));
  const b = Math.round((n & 255) * (1 - f));
  return `rgb(${r},${g},${b})`;
}
// vertical gradient (top colour -> darker bottom) for upright bars
const vgrad = (c, f = 0.42) =>
  new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: c }, { offset: 1, color: darken(c, f) }]);
// horizontal gradient (darker left -> colour right) for horizontal bars
const hgrad = (c, f = 0.42) =>
  new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: darken(c, f) }, { offset: 1, color: c }]);

const tooltipBase = {
  backgroundColor: "rgba(255,255,255,0.96)",
  borderColor: C.line,
  borderWidth: 1,
  padding: [8, 11],
  textStyle: { color: C.ink, fontSize: 13, fontFamily: FONT },
  extraCssText: "box-shadow:0 10px 28px rgba(38,19,43,.14);border-radius:8px;backdrop-filter:blur(8px);",
};

const axisLabel = { color: C.muted, fontSize: 12, fontFamily: FONT };
const nameStyle = { color: C.muted, fontSize: 12, fontFamily: FONT };

// ---- lifecycle: create or reuse a chart bound to an element ----
const registry = new WeakMap();

export function render(el, option, height = 280) {
  el.style.height = `${height}px`;
  let chart = registry.get(el);
  if (!chart || chart.isDisposed?.()) {
    chart = echarts.init(el, null, { renderer: "canvas" });
    registry.set(el, chart);
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => chart.resize());
      ro.observe(el);
    }
  }
  chart.setOption(option, true);
  return chart;
}

export function disposeAll(root) {
  root.querySelectorAll(".chart").forEach((el) => {
    const c = registry.get(el);
    if (c && !c.isDisposed?.()) c.dispose();
    registry.delete(el);
  });
}

// ===================== builders =====================

// Vertical stacked bars: high + medium risk by category.
export function stackedRisk(categories, series, { yName = "" } = {}) {
  return {
    grid: { left: 6, right: 14, top: 34, bottom: 6, containLabel: true },
    legend: {
      show: true, top: 0, right: 0, itemWidth: 10, itemHeight: 10, itemGap: 16,
      icon: "roundRect", textStyle: { color: C.ink2, fontSize: 12.5, fontFamily: FONT },
    },
    tooltip: {
      ...tooltipBase, trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: "rgba(16,21,27,0.04)" } },
    },
    xAxis: {
      type: "category", data: categories,
      axisLine: { lineStyle: { color: C.road } },
      axisTick: { show: false },
      axisLabel: { ...axisLabel, interval: 0, hideOverlap: true },
    },
    yAxis: {
      type: "value", name: yName, nameTextStyle: nameStyle, nameGap: 12,
      splitLine: { lineStyle: { color: C.grid } },
      axisLabel, axisLine: { show: false }, axisTick: { show: false },
    },
    series: series.map((s) => ({
      name: s.name, type: "bar", stack: "risk", data: s.data,
      barMaxWidth: 46,
      itemStyle: { color: vgrad(s.color), borderColor: C.surface, borderWidth: 1, borderRadius: s.top ? [3, 3, 0, 0] : 0 },
      emphasis: { focus: "series" },
    })),
  };
}

// Horizontal sorted bars with the value printed at the bar end.
export function barList(labels, values, { suffix = "", color = C.accent, dp = 0 } = {}) {
  const max = Math.max(...values, 1);
  return {
    grid: { left: 4, right: 52, top: 6, bottom: 2, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: "rgba(16,21,27,0.04)" } },
      valueFormatter: (v) => `${(+v).toFixed(dp)}${suffix}`,
    },
    xAxis: { type: "value", max: max * 1.16, show: false },
    yAxis: {
      type: "category", data: [...labels].reverse(),
      inverse: false,
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: C.ink, fontSize: 13, fontFamily: FONT, margin: 12 },
    },
    series: [{
      type: "bar", data: [...values].reverse(),
      barMaxWidth: 20, barCategoryGap: "32%",
      itemStyle: { color: hgrad(color), borderRadius: [0, 4, 4, 0] },
      label: {
        show: true, position: "right", distance: 8,
        color: C.ink, fontSize: 12.5, fontWeight: 600, fontFamily: FONT,
        formatter: (p) => `${(+p.value).toFixed(dp)}${suffix}`,
      },
      emphasis: { itemStyle: { color: C.accentStrong || color } },
    }],
  };
}

// Bar histogram from {x0,x1,c} buckets, with optional reference lines.
export function histogram(buckets, { xName = "", suffix = "", color = C.accent, refs = [] } = {}) {
  const cats = buckets.map((b) => (b.x0 + b.x1) / 2);
  const markLines = refs.map((r) => ({
    xAxis: r.x,
    label: {
      formatter: r.text, color: C.ink2, fontSize: 11.5, fontFamily: FONT,
      position: "insideEndTop", backgroundColor: "rgba(255,255,255,0.88)", padding: [2, 4],
    },
    lineStyle: { color: C.muted, type: "dashed", width: 1 },
  }));
  return {
    grid: { left: 4, right: 14, top: 14, bottom: 4, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: "rgba(16,21,27,0.04)" } },
      formatter: (ps) => {
        const b = buckets[ps[0].dataIndex];
        return `${b.x0}${suffix}–${b.x1}${suffix}: <b>${b.c}</b> events`;
      },
    },
    xAxis: {
      type: "value", name: xName, nameLocation: "middle", nameGap: 30, nameTextStyle: nameStyle,
      min: buckets[0]?.x0 ?? 0, max: Math.round(buckets[buckets.length - 1]?.x1 ?? 1),
      axisLine: { lineStyle: { color: C.road } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, formatter: (v) => `${v}${suffix}` },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value", name: "events", nameTextStyle: nameStyle, nameGap: 12,
      splitLine: { lineStyle: { color: C.grid } }, axisLabel, axisLine: { show: false }, axisTick: { show: false },
    },
    series: [{
      type: "bar", data: buckets.map((b, i) => [cats[i], b.c]),
      barWidth: "92%",
      itemStyle: { color: vgrad(color), borderColor: C.surface, borderWidth: 1 },
      markLine: refs.length ? { symbol: "none", silent: true, data: markLines } : undefined,
    }],
  };
}

// Dumbbell: original vs after-change risk per event (horizontal).
export function dumbbell(rows, { refX = 60, refText = "medium risk" } = {}) {
  const labels = rows.map((r) => r.label);
  const before = rows.map((r, i) => [r.before, i]);
  const after = rows.map((r, i) => [r.after, i]);
  const links = rows.map((r, i) => ({ coords: [[r.after, i], [r.before, i]] }));
  return {
    grid: { left: 4, right: 20, top: 30, bottom: 30, containLabel: true },
    legend: {
      show: true, top: 0, left: 0, itemWidth: 10, itemHeight: 10, itemGap: 16,
      icon: "circle", textStyle: { color: C.ink2, fontSize: 12.5, fontFamily: FONT },
    },
    tooltip: {
      ...tooltipBase, trigger: "item",
      formatter: (p) => {
        const r = rows[p.dataIndex];
        if (!r) return "";
        return `${r.label}<br/>Original <b>${r.before}%</b> → after <b>${r.after}%</b><br/><span style="color:#878f99">${r.change}</span>`;
      },
    },
    xAxis: {
      type: "value", min: 0, max: 103, name: "risk score (%)", nameLocation: "middle",
      nameGap: 28, nameTextStyle: nameStyle,
      axisLine: { lineStyle: { color: C.road } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, formatter: "{value}%" }, splitLine: { lineStyle: { color: C.grid } },
    },
    yAxis: {
      type: "category", data: labels, inverse: true,
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: C.ink2, fontSize: 12, fontFamily: FONT },
    },
    series: [
      {
        type: "lines", coordinateSystem: "cartesian2d", data: links,
        lineStyle: { color: C.road, width: 2.5 }, silent: true, z: 1,
      },
      {
        name: "Original", type: "scatter", data: before, symbolSize: 11,
        itemStyle: { color: C.muted }, z: 2,
      },
      {
        name: "After change", type: "scatter", data: after, symbolSize: 11,
        itemStyle: { color: C.accent, borderColor: "#fff", borderWidth: 1.5 }, z: 3,
        markLine: {
          symbol: "none", silent: true,
          data: [{ xAxis: refX, label: { formatter: refText, color: C.ink2, fontSize: 11.5, fontFamily: FONT, position: "insideEndTop" }, lineStyle: { color: C.muted, type: "dashed", width: 1 } }],
        },
      },
    ],
  };
}

// Conflict density map: faint road scatter + grid cells coloured/sized by count.
export function hotspotMap(road, grid) {
  const maxc = Math.max(...grid.map((g) => g[2]), 1);
  return {
    grid: { left: 8, right: 8, top: 10, bottom: 30, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "item",
      formatter: (p) => (p.seriesName === "Conflicts"
        ? `x ${p.data[0]} m, y ${p.data[1]} m<br/><b>${p.data[2]}</b> events` : ""),
    },
    xAxis: {
      type: "value", scale: true, name: "x (m)", nameLocation: "middle", nameGap: 24, nameTextStyle: nameStyle,
      axisLine: { lineStyle: { color: C.road } }, axisTick: { show: false }, axisLabel, splitLine: { show: false },
    },
    yAxis: {
      type: "value", scale: true, name: "y (m)", nameTextStyle: nameStyle,
      axisLine: { show: false }, axisTick: { show: false }, axisLabel, splitLine: { lineStyle: { color: C.grid } },
    },
    visualMap: {
      show: false, min: 0, max: maxc, dimension: 2,
      inRange: { color: ["#b9a3bd", "#5a2f62", "#f2a51f", "#f2762a"] },
    },
    series: [
      { name: "Road", type: "scatter", data: road, symbolSize: 2, large: true,
        itemStyle: { color: C.road, opacity: 0.45 }, silent: true, z: 1 },
      { name: "Conflicts", type: "scatter", data: grid, z: 2,
        symbolSize: (v) => 6 + 18 * (v[2] / maxc), itemStyle: { opacity: 0.92 } },
    ],
  };
}

export { C as chartColors };
