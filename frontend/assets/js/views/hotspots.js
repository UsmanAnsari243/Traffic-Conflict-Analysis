// Hotspots view — where on the road conflicts (or corridor track exposure for 0-conflict SAFE videos) pile up.
import { hotspotsOf, scene, fmtInt, isRealVideoMode, calibrationDiagnostics } from "../data.js";
import { render, barList, hotspotMap } from "../charts.js";
import { pageHead, kpis, chartPanel, callout, esc } from "./ui.js";

const pct = (f) => (f == null ? "—" : `${Math.round(f * 100)}%`);

export function renderHotspots(root) {
  const h = hotspotsOf();
  const sc = scene();
  const label = sc ? sc.label : "";
  const isTrackExposure = h?.mode === "corridor_track_exposure";
  const sub = isTrackExposure
    ? `${esc(label)} — spatial vehicle corridor density (0 conflicts detected)`
    : `${esc(label)} — where on the road conflicts pile up`;

  if (!h || h.empty || !h.top?.length) {
    root.innerHTML = pageHead("Spatial Hotspots", sub) +
      `<div class="empty">No spatial conflict points or vehicle trajectories were recorded in this scene.</div>`;
    return;
  }

  const top = h.top;
  const diag = calibrationDiagnostics();
  const uncNote = isRealVideoMode() && diag?.baseline_uncertainty_m != null
    ? `${h.cell} × ${h.cell} m grid (±${diag.baseline_uncertainty_m} m)`
    : `${h.cell} × ${h.cell} m grid`;

  const kpiItems = [
    {
      label: isTrackExposure ? "Track samples mapped" : "Conflicts mapped",
      value: `<span class="num">${fmtInt(h.total)}</span>`,
      note: isTrackExposure ? "0 conflicts (safe corridor flow)" : "placed on the road",
    },
    {
      label: isTrackExposure ? "Busiest corridor cell" : "Busiest spot",
      value: `<span class="num">${pct(h.top_share)}</span>`,
      note: `around x ${Math.round(top[0].x)} m, y ${Math.round(top[0].y)} m`,
    },
    {
      label: "Top 3 cells",
      value: `<span class="num">${pct(h.top3_share)}</span>`,
      note: isTrackExposure ? "combined trajectory density" : "combined conflict share",
    },
    {
      label: "Cell size",
      value: `<span class="num">${h.cell} m</span>`,
      note: uncNote,
    },
  ];

  const safeBanner = isTrackExposure
    ? callout("<b>0 Near-Miss Conflicts Flagged (SAFE):</b> Because no conflict events occurred in this video, the map truthfully displays actual tracked road-user spatial presence and corridor occupancy rather than synthetic conflicts.")
    : "";

  const mapPanel = chartPanel({
    title: isTrackExposure ? "Road-user corridor occupancy on ground plane" : "Conflict density on the road",
    find: isTrackExposure
      ? "Grey points trace projected vehicle paths; highlighted cells indicate peak vehicle presence across the calibrated road plane."
      : "Grey points are vehicle paths. Larger, brighter points mean more conflicts there.",
    height: 470,
    option: hotspotMap(h.road, h.grid),
  });
  const topPanel = chartPanel({
    title: isTrackExposure ? "Top 5 active corridor cells" : "Top 5 hotspots",
    find: `Each cell is a ${h.cell} × ${h.cell} m ground square.`,
    height: 210,
    option: barList(top.map((t) => `x ${Math.round(t.x)}, y ${Math.round(t.y)}`), top.map((t) => t.events)),
  });
  const typePanel = chartPanel({
    title: isTrackExposure ? "Tracked road-user mix" : "Conflict types",
    find: h.types?.length ? `${h.types[0].name} is the most common.` : "",
    height: 190,
    option: barList((h.types || []).map((t) => t.name), (h.types || []).map((t) => t.count)),
  });

  root.innerHTML =
    pageHead("Spatial Hotspots", sub) +
    safeBanner +
    kpis(kpiItems, 1) +
    `<div class="grid c32">${mapPanel.html}<div class="col">${topPanel.html}${typePanel.html}</div></div>`;

  mapPanel.mount(root, render);
  topPanel.mount(root, render);
  typePanel.mount(root, render);
}
