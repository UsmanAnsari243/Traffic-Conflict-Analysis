// ECharts option builders using the warm parchment 60-30-10 color system (zero gradients).
const C = {
  accent: "#D96B18",        // primary warm burnt amber data series
  accentStrong: "#B8520A",  // highlight terracotta (AA contrast)
  accentSoft: "rgba(217, 107, 24, 0.14)",
  high: "#C8282D",
  medium: "#B85D00",
  good: "#1F7A3E",
  ink: "#1A1816",
  ink2: "#433C35",
  muted: "#665B51",
  grid: "#EDE4DA",
  line: "#D9CABC",
  road: "#C9BCA9",
  surface: "#FFFFFF",
};

const FONT = "'Montserrat', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
const MONO = FONT;

const tooltipBase = {
  backgroundColor: "#FFFFFF",
  borderColor: "#E8DDD1",
  borderWidth: 1,
  padding: [10, 14],
  textStyle: { color: C.ink, fontSize: 12.5, fontFamily: FONT },
  extraCssText: "border-radius:12px;box-shadow:0 8px 24px rgba(26,24,22,0.08);",
};

const axisLabel = { color: C.muted, fontSize: 11.5, fontFamily: MONO };
const nameStyle = { color: C.muted, fontSize: 11.5, fontFamily: FONT };

const registry = new WeakMap();
const roRegistry = new WeakMap();

const escText = (s) => String(s).replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);

export function render(el, option, height = 280, label = "") {
  el.style.height = `${height}px`;
  if (label && !el.getAttribute("aria-label")) {
    el.setAttribute("role", "img");
    el.setAttribute("aria-label", label);
  }
  let chart = registry.get(el);
  if (!chart || chart.isDisposed?.()) {
    chart = echarts.init(el, null, { renderer: "canvas" });
    registry.set(el, chart);
    if (window.ResizeObserver) {
      const prevRo = roRegistry.get(el);
      if (prevRo) prevRo.disconnect();
      const ro = new ResizeObserver(() => {
        requestAnimationFrame(() => {
          if (!chart.isDisposed?.()) chart.resize();
        });
      });
      ro.observe(el);
      roRegistry.set(el, ro);
    }
  }
  const still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  chart.setOption(
    { animation: !still, animationDuration: 450, animationEasing: "cubicOut", animationDurationUpdate: 250, ...option },
    true
  );
  return chart;
}

export function disposeAll(root) {
  root.querySelectorAll(".chart").forEach((el) => {
    const ro = roRegistry.get(el);
    if (ro) {
      ro.disconnect();
      roRegistry.delete(el);
    }
    const c = registry.get(el);
    if (c && !c.isDisposed?.()) c.dispose();
    registry.delete(el);
  });
}

export function stackedRisk(categories, series, { yName = "", left = 6 } = {}) {
  return {
    grid: { left, right: 14, top: 36, bottom: 6, containLabel: true },
    legend: {
      show: true, top: 0, right: 0, itemWidth: 10, itemHeight: 10, itemGap: 16,
      icon: "roundRect", textStyle: { color: C.ink2, fontSize: 12, fontFamily: FONT },
    },
    tooltip: { ...tooltipBase, trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: {
      type: "category", data: categories,
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, interval: 0, hideOverlap: false, width: 110, overflow: "break" },
    },
    yAxis: {
      type: "value", name: yName, nameTextStyle: { ...nameStyle, align: "left" }, nameGap: 12,
      splitLine: { lineStyle: { color: C.grid, type: "dashed" } },
      axisLabel, axisLine: { show: false }, axisTick: { show: false },
    },
    series: series.map((s) => ({
      name: s.name, type: "bar", stack: "risk", data: s.data,
      barMaxWidth: 40,
      itemStyle: { color: s.color, borderColor: C.surface, borderWidth: 1, borderRadius: s.top ? [4, 4, 0, 0] : 0 },
      emphasis: { focus: "series" },
    })),
  };
}

export function barList(labels, values, { suffix = "", color = C.accent, dp = 0 } = {}) {
  const max = Math.max(...values, 1);
  return {
    grid: { left: 8, right: 56, top: 6, bottom: 2, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "axis", axisPointer: { type: "shadow" },
      valueFormatter: (v) => `${(+v).toFixed(dp)}${suffix}`,
    },
    xAxis: { type: "value", max: max * 1.18, show: false },
    yAxis: {
      type: "category", data: [...labels].reverse(), inverse: false,
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: C.ink2, fontSize: 12.5, fontFamily: FONT, margin: 12 },
    },
    series: [{
      type: "bar", data: [...values].reverse(), barMaxWidth: 18, barCategoryGap: "34%",
      itemStyle: { color, borderRadius: [0, 4, 4, 0] },
      label: {
        show: true, position: "right", distance: 8,
        color: C.ink, fontSize: 12, fontWeight: 600, fontFamily: MONO,
        formatter: (p) => `${(+p.value).toFixed(dp)}${suffix}`,
      },
      emphasis: { itemStyle: { color: C.accentStrong } },
    }],
  };
}

export function histogram(buckets, { xName = "", suffix = "", color = C.accent, refs = [] } = {}) {
  const cats = buckets.map((b) => (b.x0 + b.x1) / 2);
  const markLines = refs.map((r) => ({
    xAxis: r.x,
    label: {
      formatter: r.text, color: r.color || C.ink2, fontSize: 11, fontWeight: 600, fontFamily: FONT,
      position: "end", distance: 6, backgroundColor: C.surface, padding: [2, 6], borderRadius: 4,
    },
    lineStyle: { color: r.color || C.muted, type: "dashed", width: r.color ? 1.5 : 1 },
  }));
  return {
    grid: { left: 4, right: 16, top: 34, bottom: 4, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "axis", axisPointer: { type: "shadow" },
      formatter: (ps) => {
        const b = buckets[ps[0].dataIndex];
        return `${b.x0}${suffix}–${b.x1}${suffix}: <b>${b.c}</b> events`;
      },
    },
    xAxis: {
      type: "value", name: xName, nameLocation: "middle", nameGap: 30, nameTextStyle: nameStyle,
      min: buckets[0]?.x0 ?? 0, max: Math.round(buckets[buckets.length - 1]?.x1 ?? 1),
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, formatter: (v) => `${v}${suffix}` }, splitLine: { show: false },
    },
    yAxis: {
      type: "value", name: "events", nameTextStyle: nameStyle, nameGap: 12,
      max: (val) => Math.max(1, Math.ceil(val.max * 1.2)),
      splitLine: { lineStyle: { color: C.grid, type: "dashed" } }, axisLabel, axisLine: { show: false }, axisTick: { show: false },
    },
    series: [{
      type: "bar", data: buckets.map((b, i) => [cats[i], b.c]),
      barWidth: "90%",
      itemStyle: { color, borderColor: C.surface, borderWidth: 1, borderRadius: [3, 3, 0, 0] },
      markLine: refs.length ? { symbol: "none", silent: true, data: markLines } : undefined,
    }],
  };
}

export function dumbbell(rows, { refX = 30, refText = "medium risk" } = {}) {
  const labels = rows.map((r) => r.label);
  const before = rows.map((r, i) => [r.before, i]);
  const after = rows.map((r, i) => [r.after, i]);
  const links = rows.map((r, i) => ({ coords: [[r.after, i], [r.before, i]] }));
  return {
    grid: { left: 4, right: 20, top: 32, bottom: 30, containLabel: true },
    legend: {
      show: true, top: 0, left: 0, itemWidth: 10, itemHeight: 10, itemGap: 16,
      icon: "roundRect", textStyle: { color: C.ink2, fontSize: 12, fontFamily: FONT },
    },
    tooltip: {
      ...tooltipBase, trigger: "item",
      formatter: (p) => {
        const r = rows[p.dataIndex];
        if (!r) return "";
        return `${escText(r.label)}<br/>Original <b>${escText(r.before)}%</b> &rarr; After <b>${escText(r.after)}%</b><br/><span style="color:#7C7167">${escText(r.change)}</span>`;
      },
    },
    xAxis: {
      type: "value", min: 0, max: 103, name: "risk score (%)", nameLocation: "middle",
      nameGap: 28, nameTextStyle: nameStyle,
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, formatter: "{value}%" }, splitLine: { lineStyle: { color: C.grid, type: "dashed" } },
    },
    yAxis: {
      type: "category", data: labels, inverse: true,
      axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: C.ink2, fontSize: 12, fontFamily: FONT },
    },
    series: [
      { type: "lines", coordinateSystem: "cartesian2d", data: links, lineStyle: { color: C.road, width: 2.5 }, silent: true, z: 1 },
      { name: "Original", type: "scatter", data: before, symbolSize: 9, itemStyle: { color: C.muted }, z: 2 },
      {
        name: "After intervention", type: "scatter", data: after, symbolSize: 10,
        itemStyle: { color: C.good, borderColor: C.surface, borderWidth: 1.5 }, z: 3,
        markLine: {
          symbol: "none", silent: true,
          data: [{ xAxis: refX, label: { formatter: refText, color: C.ink2, fontSize: 11, fontFamily: FONT, position: "insideEndTop" }, lineStyle: { color: C.muted, type: "dashed", width: 1 } }],
        },
      },
    ],
  };
}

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
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false }, axisLabel, splitLine: { show: false },
    },
    yAxis: {
      type: "value", scale: true, name: "y (m)", nameTextStyle: nameStyle,
      axisLine: { show: false }, axisTick: { show: false }, axisLabel, splitLine: { lineStyle: { color: C.grid, type: "dashed" } },
    },
    visualMap: {
      show: false, min: 0, max: maxc, dimension: 2,
      inRange: { color: ["#C9BCA9", "#D97706", "#D96B18", "#C8282D"] },
    },
    series: [
      { name: "Road", type: "scatter", data: road, symbolSize: 2, large: true, itemStyle: { color: C.road, opacity: 0.42 }, silent: true, z: 1 },
      { name: "Conflicts", type: "scatter", data: grid, z: 2, symbolSize: (v) => 7 + 19 * (v[2] / maxc), itemStyle: { opacity: 0.92 } },
    ],
  };
}

export function speedDistribution(buckets, { speedLimit = 50 } = {}) {
  const list = Array.isArray(buckets) ? buckets : [];
  const cats = list.map((b) => String(b.range || ""));
  const data = list.map((b) => {
    const m = String(b.range || "").match(/^(\d+)/);
    const lo = m ? Number(m[1]) : 0;
    const over = lo >= Number(speedLimit || 50);
    return {
      value: Number(b.count || 0),
      itemStyle: { color: over ? C.high : C.accent, borderRadius: [4, 4, 0, 0] },
    };
  });
  return {
    grid: { left: 10, right: 16, top: 34, bottom: 34, containLabel: true },
    tooltip: {
      ...tooltipBase, trigger: "axis", axisPointer: { type: "shadow" },
      formatter: (ps) => {
        const p = ps[0];
        return `${p.name} km/h: <b>${p.value}</b> flowing samples`;
      },
    },
    xAxis: {
      type: "category", data: cats, name: "speed band (km/h)", nameLocation: "middle", nameGap: 24, nameTextStyle: nameStyle,
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false },
      axisLabel: { ...axisLabel, interval: 0 },
    },
    yAxis: {
      type: "value", name: "samples", nameTextStyle: { ...nameStyle, align: "left" }, nameGap: 12,
      minInterval: 1,
      splitLine: { lineStyle: { color: C.grid, type: "dashed" } },
      axisLabel, axisLine: { show: false }, axisTick: { show: false },
    },
    series: [{
      name: "Speed samples", type: "bar", data, barMaxWidth: 38,
      label: { show: true, position: "top", color: C.ink2, fontSize: 11, fontFamily: MONO, formatter: (p) => (p.value > 0 ? p.value : "") },
    }],
  };
}

export function flowTimeline(seriesPoints) {
  const pts = Array.isArray(seriesPoints) ? seriesPoints : [];
  return {
    grid: { left: 12, right: 14, top: 52, bottom: 30, containLabel: true },
    legend: {
      show: true, top: 0, left: "center", itemWidth: 10, itemHeight: 10, itemGap: 18,
      icon: "roundRect", textStyle: { color: C.ink2, fontSize: 11.5, fontFamily: FONT },
    },
    tooltip: { ...tooltipBase, trigger: "axis" },
    xAxis: {
      type: "category", data: pts.map((d) => `${d.t}s`),
      axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false },
      axisLabel: { ...axisLabel },
    },
    yAxis: [
      {
        type: "value", name: "Road users present", nameGap: 14, nameTextStyle: { ...nameStyle, align: "left" },
        splitLine: { lineStyle: { color: C.grid, type: "dashed" } },
        axisLabel, axisLine: { show: false }, axisTick: { show: false },
      },
      {
        type: "value", name: "Speed (km/h)", nameGap: 14, nameTextStyle: { ...nameStyle, align: "right" },
        min: 0, splitLine: { show: false },
        axisLabel, axisLine: { show: false }, axisTick: { show: false },
      },
    ],
    series: [
      {
        name: "Road users present", type: "bar", data: pts.map((d) => Number(d.active_users || 0)),
        barMaxWidth: 22, itemStyle: { color: C.accent, borderRadius: [4, 4, 0, 0] },
      },
      {
        name: "Mean speed (km/h)", type: "line", yAxisIndex: 1,
        data: pts.map((d) => Number(d.mean_speed_kmh || 0)),
        smooth: true, showSymbol: pts.length <= 12, symbolSize: 5,
        lineStyle: { color: C.ink, width: 2.2 }, itemStyle: { color: C.ink },
      },
    ],
  };
}

export { C as chartColors, FONT as chartFont };
