// Hotspots view — where on the road conflicts pile up.
import { hotspotsOf, scene, fmtInt } from "../data.js";
import { render, barList, hotspotMap } from "../charts.js";
import { pageHead, callout, kpis, chartPanel, esc } from "./ui.js";

const pct = (f) => (f == null ? "—" : `${Math.round(f * 100)}%`);

export function renderHotspots(root) {
  const h = hotspotsOf();
  const sc = scene();
  const label = sc ? sc.label : "";
  const sub = `${esc(label)} · where on the road conflicts pile up`;

  if (!h || h.empty || !h.top?.length) {
    root.innerHTML = pageHead("Hotspots", sub) +
      `<div class="empty">No conflicts were detected in this scene.</div>`;
    return;
  }

  const top = h.top;
  const lede = callout(
    `<span class="lede">In short:</span> the busiest spot, around x ${Math.round(top[0].x)} m,
     y ${Math.round(top[0].y)} m, holds <b>${pct(h.top_share)}</b> of all conflicts. The top three
     spots together hold <b>${pct(h.top3_share)}</b> — the places to look at first for signals,
     signs or lane changes.`
  );

  const kpiItems = [
    { label: "Conflicts mapped", value: `<span class="num">${fmtInt(h.total)}</span>`, note: "placed on the road" },
    { label: "Busiest spot", value: `<span class="num">${pct(h.top_share)}</span>`, note: "of all conflicts, one cell" },
    { label: "Top 3 spots", value: `<span class="num">${pct(h.top3_share)}</span>`, note: "share of all conflicts" },
    { label: "Cell size", value: `<span class="num">${h.cell} m</span>`, note: `${h.cell} × ${h.cell} m squares` },
  ];

  const mapPanel = chartPanel({
    title: "Conflict density on the road",
    find: "Grey points are vehicle paths. Larger, brighter points mean more conflicts there.",
    height: 470,
    option: hotspotMap(h.road, h.grid),
  });
  const topPanel = chartPanel({
    title: "Top 5 hotspots",
    find: `Each spot is a ${h.cell} × ${h.cell} m square.`,
    height: 210,
    option: barList(top.map((t) => `x ${Math.round(t.x)}, y ${Math.round(t.y)}`), top.map((t) => t.events)),
  });
  const typePanel = chartPanel({
    title: "Conflict types",
    find: h.types.length ? `${h.types[0].name} is the most common.` : "",
    height: 190,
    option: barList(h.types.map((t) => t.name), h.types.map((t) => t.count)),
  });

  root.innerHTML =
    pageHead("Hotspots", sub) + lede + kpis(kpiItems, 1) +
    `<div class="grid c32">${mapPanel.html}<div class="col">${topPanel.html}${typePanel.html}</div></div>`;

  mapPanel.mount(root, render);
  topPanel.mount(root, render);
  typePanel.mount(root, render);
}
