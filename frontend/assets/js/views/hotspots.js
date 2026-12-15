// Hotspots view — where on the road conflicts (or corridor track exposure for 0-conflict SAFE videos) pile up.
import { hotspotsOf, scene, fmtInt, isRealVideoMode, calibrationDiagnostics, notEvaluatedReason } from "../data.js";
import { render, barList, hotspotMap } from "../charts.js";
import { pageHead, kpis, chartPanel, callout, esc, disclosurePanel, bindDisclosureCharts } from "./ui.js";

const pct = (f) => (f == null ? "—" : `${Math.round(f * 100)}%`);

export function renderHotspots(root) {
  const h = hotspotsOf();
  const sc = scene();
  const label = sc ? sc.label : "";
  const isTrackExposure = h?.mode === "corridor_track_exposure";
  const sub = isTrackExposure
    ? `${esc(label)} — spatial vehicle corridor density (${notEvaluatedReason() ? "clip not evaluated" : "0 conflicts detected"})`
    : `${esc(label)} — where on the road conflicts pile up`;

  if (!sc) {
    root.innerHTML =
      pageHead("Spatial Hotspots", "Ground-plane conflict density and projected corridor occupancy.") +
      `<div class="empty" role="status" style="padding:36px 24px">
        <p style="font-weight:700;color:var(--ink);margin:0 0 8px">No analyzed real video loaded yet</p>
        <p style="margin:0 0 18px;color:var(--muted)">Analyze a real traffic video first to visualize ground-plane trajectories and hotspots.</p>
        <a class="btn btn-primary btn-sm" href="#/upload">Analyze a Real Video</a>
      </div>`;
    return;
  }

  if (!h || h.empty || !h.top?.length) {
    root.innerHTML = pageHead("Spatial Hotspots", sub) +
      `<div class="empty" role="status">No spatial conflict points or vehicle trajectories were recorded in this video.</div>`;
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
      note: isTrackExposure ? (notEvaluatedReason() ? "not evaluated" : "0 conflicts flagged") : "placed on the road",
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
    ? callout(notEvaluatedReason()
        ? `<b>Not evaluated:</b> ${esc(notEvaluatedReason())} The map shows only where road users were tracked.`
        : "<b>0 near-miss conflicts flagged:</b> the map shows where road users were tracked, not conflicts.")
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

  const cellBreakdownDisclosure = disclosurePanel({
    id: "hotspots-cells-disclosure",
    title: isTrackExposure ? "Top 5 Active Corridor Cells & Road-User Mix" : "Top 5 Hotspots & Conflict Type Breakdown",
    subtitle: `Ranked ${h.cell} × ${h.cell} m ground grid cells and event taxonomy.`,
    badge: `Top cell ${pct(h.top_share)}`,
    open: false,
    bodyHtml: `<div class="grid c2" style="margin-bottom:0">${topPanel.html}${typePanel.html}</div>`,
  });

  root.innerHTML =
    pageHead("Spatial Hotspots", sub) +
    safeBanner +
    kpis(kpiItems, 1) +
    mapPanel.html +
    `<div style="margin-top:20px">${cellBreakdownDisclosure}</div>`;

  mapPanel.mount(root, render);
  bindDisclosureCharts(root, [topPanel, typePanel], render);
}
