// App shell: clean sidebar navigation, topbar context, provenance banner, mobile drawer, and hash routing.
import {
  loadData,
  scenes,
  sceneId,
  scene,
  setScene,
  onSceneChange,
  data,
  dataSource,
  isRealVideoMode,
  calibrationDiagnostics,
  loadVideoIntoStudio,
  resetToSimulationBaseline,
} from "./data.js";
import { disposeAll } from "./charts.js";
import { renderOverview } from "./views/overview.js";
import { renderCompare } from "./views/compare.js";
import { renderHotspots } from "./views/hotspots.js";
import { renderWhatif } from "./views/whatif.js";
import { renderEvidence } from "./views/evidence.js";
import { renderEvents } from "./views/events.js";
import { renderSimulation } from "./views/simulation.js";
import { renderPlayground } from "./views/playground.js";
import { renderUpload } from "./views/upload.js";
import { renderLive, stopLiveStream } from "./views/live.js";
import { upgradeAllControls, pill, esc, cleanDisplayName } from "./views/ui.js";

const ICONS = {
  overview: '<path d="M4 13h7V4H4v9Zm0 7h7v-5H4v5Zm9 0h7V11h-7v9Zm0-16v5h7V4h-7Z"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
  sim: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m10 9.5 5 2.5-5 2.5Z"/>',
  compare: '<path d="M8 3 4 7l4 4"/><path d="M4 7h12"/><path d="m16 21 4-4-4-4"/><path d="M20 17H8"/>',
  events: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  hotspots: '<path d="M12 21s-7-5.2-7-11a7 7 0 0 1 14 0c0 5.8-7 11-7 11Z"/><circle cx="12" cy="10" r="2.5"/>',
  whatif: '<path d="M4 7h11M4 7l3-3M4 7l3 3"/><path d="M20 17H9m11 0-3-3m3 3-3 3"/>',
  playground: '<path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/>',
  evidence: '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 3 3 5-6"/>',
  live: '<rect x="2" y="6" width="14" height="12" rx="2"/><path d="m22 8-6 4 6 4V8Z"/>',
};

const VIEWS = [
  { id: "overview", label: "Overview", shortLabel: "Overview", icon: "overview", render: renderOverview, sceneScoped: true, inTopNav: true },
  { id: "live", label: "Live Stream", shortLabel: "Live", icon: "live", render: renderLive, sceneScoped: false, inTopNav: true },
  { id: "events", label: "Event Explorer", shortLabel: "Events", icon: "events", render: renderEvents, sceneScoped: true, inTopNav: true },
  { id: "hotspots", label: "Spatial Hotspots", shortLabel: "Hotspots", icon: "hotspots", render: renderHotspots, sceneScoped: true, inTopNav: true },
  { id: "simulation", label: "Live Simulation", shortLabel: "Simulation", icon: "sim", render: renderSimulation, sceneScoped: false, inTopNav: true },
  { id: "compare", label: "Scenario Compare", shortLabel: "Compare", icon: "compare", render: renderCompare, sceneScoped: false, inTopNav: true },
  { id: "whatif", label: "What-If Mitigations", shortLabel: "What-If", icon: "whatif", render: renderWhatif, sceneScoped: true, inTopNav: true },
  { id: "playground", label: "Model Sandbox", shortLabel: "Sandbox", icon: "playground", render: renderPlayground, sceneScoped: false, inTopNav: true },
  { id: "evidence", label: "Model Evidence", shortLabel: "Evidence", icon: "evidence", render: renderEvidence, sceneScoped: false, inTopNav: true },
  { id: "upload", label: "Video Analysis", shortLabel: "Analyze Video", icon: "upload", render: renderUpload, sceneScoped: false, inTopNav: false },
];

export const cleanLabel = (s) => String(s || "").replace(/\s*·\s*/g, " — ");

const viewEl = document.getElementById("view");
const navEl = document.getElementById("nav");
const navTopEl = document.getElementById("nav-top");
const sidebarEl = document.getElementById("sidebar");
const backdropEl = document.getElementById("sidebar-backdrop");

function icon(name) {
  return `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ""}</svg>`;
}

export function currentViewId() {
  const raw = (location.hash || "#/overview").replace(/^#\//, "");
  const id = raw.split("?")[0];
  return VIEWS.some((v) => v.id === id) ? id : "overview";
}

function setDrawer(open) {
  sidebarEl?.classList.toggle("open", open);
  backdropEl?.classList.toggle("open", open);
}

function buildNav() {
  navEl.innerHTML = VIEWS.map(
    (v) => `<a href="#/${v.id}" data-id="${v.id}">${icon(v.icon)}<span>${v.label}</span></a>`
  ).join("");
  if (navTopEl) {
    navTopEl.innerHTML = VIEWS.filter((v) => v.inTopNav).map(
      (v) => `<a href="#/${v.id}" data-id="${v.id}">${v.shortLabel}</a>`
    ).join("");
  }
  navEl.addEventListener("click", (e) => {
    if (e.target.closest("a")) setDrawer(false);
  });
}

function updateSceneMeta() {
  const meta = document.getElementById("scene-meta");
  const sc = scene();
  if (!meta || !sc) return;
  const n = sc.events ?? 0;
  meta.textContent = `${n} event${n === 1 ? "" : "s"}`;
  meta.className = "scene-meta-badge " + (n >= 25 ? "hot" : n <= 5 ? "ok" : "");
}

function buildScenePicker() {
  const sel = document.getElementById("scene-select");
  if (!sel) return;
  const groups = {};
  scenes().forEach((s) => {
    (groups[s.scenario] ||= []).push(s);
  });
  sel.innerHTML = Object.entries(groups)
    .map(([scenario, list]) => {
      const name = scenario.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
      const opts = list.map((s) => `<option value="${s.id}">${cleanLabel(s.label)}</option>`).join("");
      return `<optgroup label="${name}">${opts}</optgroup>`;
    })
    .join("");
  sel.value = sceneId();
  updateSceneMeta();
  upgradeAllControls(sel.parentElement || sel);
}

function syncProvenanceBanner() {
  const tagEl = document.getElementById("provenance-tag");
  const badgesEl = document.getElementById("provenance-badges");
  const resetBtn = document.getElementById("reset-baseline-btn");
  const vidSelect = document.getElementById("studio-video-select");
  const provBar = document.getElementById("provenance-bar");
  if (!tagEl || !badgesEl) return;

  if (isRealVideoMode()) {
    const ds = dataSource();
    const diag = calibrationDiagnostics() || {};
    const fname = cleanDisplayName(ds.video_filename || ds.clean_name || ds.job_id || "Video Audit");
    const jid = ds.job_id || "";
    provBar?.classList.add("real-video-active");
    tagEl.textContent = `REAL VIDEO AUDIT: ${fname} (${jid})`;

    const egoPct = diag.ego_motion_confidence != null ? `${Math.round(diag.ego_motion_confidence * 100)}%` : "—";
    const depthPct = diag.depth_confidence != null ? `${Math.round(diag.depth_confidence * 100)}%` : "—";
    const validTrk = diag.valid_tracks ?? ds.vehicles_analyzed ?? 0;
    const calibLbl = diag.calibration_status || "Auto VP Homography";

    badgesEl.innerHTML = [
      pill("info", `Calibration: ${calibLbl}`),
      pill("good", `Ego Confidence: ${egoPct}`),
      pill("good", `Depth Confidence: ${depthPct}`),
      pill("info", `Valid Tracks: ${validTrk}`),
    ].join("");

    if (resetBtn) resetBtn.style.display = "inline-flex";
    if (vidSelect && vidSelect.value !== jid) {
      vidSelect.value = jid;
    }
  } else {
    provBar?.classList.remove("real-video-active");
    tagEl.textContent = "SYNTHETIC SIMULATION BASELINE (SUMO 4-Leg Intersection)";
    badgesEl.innerHTML = pill("info", `${scenes().length} Controlled SUMO Runs`);
    if (resetBtn) resetBtn.style.display = "none";
    if (vidSelect) vidSelect.value = "";
  }
}

export async function refreshStudioVideoList() {
  const vidSelect = document.getElementById("studio-video-select");
  if (!vidSelect) return;
  let jobs = [];
  try {
    let res = await fetch("/api/videos", { cache: "no-store" });
    if (!res.ok) {
      res = await fetch("/api/jobs", { cache: "no-store" });
    }
    if (res.ok) {
      const payload = await res.json();
      jobs = (payload.videos || payload.jobs || []).filter((j) => !j.status || j.status === "completed");
    }
  } catch {
    /* offline or static mode */
  }

  const curJob = isRealVideoMode() ? dataSource().job_id : "";
  const optsHtml = [
    `<option value="">Switch to analyzed video…</option>`,
    ...jobs.map((j) => {
      const jid = j.job_id || "";
      const name = cleanDisplayName(j.video_filename || jid);
      const nConf = j.total_conflicts ?? 0;
      const rating = j.overall_rating || "AUDIT";
      return `<option value="${esc(jid)}">${esc(name)} — ${nConf} conflict${nConf === 1 ? "" : "s"} (${esc(rating)})</option>`;
    }),
  ].join("");

  vidSelect.innerHTML = optsHtml;
  vidSelect.value = curJob && jobs.some((j) => j.job_id === curJob) ? curJob : "";
  upgradeAllControls(vidSelect.parentElement || vidSelect);
}

function syncTopbar(view) {
  const sceneBar = document.getElementById("scene-bar");
  const topCta = document.getElementById("top-upload-cta");
  if (sceneBar) {
    sceneBar.style.display = view.sceneScoped && !isRealVideoMode() ? "inline-flex" : "none";
  }
  if (topCta) topCta.style.display = view.id === "upload" ? "none" : "";
  const sel = document.getElementById("scene-select");
  if (sel && sel.value !== sceneId()) sel.value = sceneId();
  updateSceneMeta();
  syncProvenanceBanner();
}

function setActiveNav(id) {
  [navEl, navTopEl].forEach((container) => {
    container?.querySelectorAll("a").forEach((a) => a.classList.toggle("active", a.dataset.id === id));
  });
}

let activeViewId = null;
let activeCleanup = null;

function renderCurrent() {
  const id = currentViewId();
  const v = VIEWS.find((x) => x.id === id) || VIEWS[0];
  if (typeof activeCleanup === "function") {
    try { activeCleanup(); } catch { /* ignore cleanup error */ }
    activeCleanup = null;
  }
  if (activeViewId === "live" && v.id !== "live") {
    stopLiveStream({ silent: true });
  }
  activeViewId = v.id;
  setActiveNav(v.id);
  syncTopbar(v);
  disposeAll(viewEl);
  viewEl.scrollTop = 0;
  window.scrollTo(0, 0);
  const maybeCleanup = v.render(viewEl);
  upgradeAllControls(viewEl);
  if (typeof maybeCleanup === "function") {
    activeCleanup = maybeCleanup;
  }
}

async function checkEngineStatus() {
  const foot = document.querySelector(".sidebar-foot");
  const headerSt = document.getElementById("header-status");
  const gen = data()?.generated_at;
  const label = document.getElementById("generated-at");
  const dateStr = gen
    ? new Date(gen).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })
    : "Ready";
  try {
    const r = await fetch("/health", { cache: "no-store" });
    if (r.ok) {
      foot?.classList.add("online");
      headerSt?.classList.add("online");
      if (label) label.textContent = `Engine Online | ${dateStr}`;
      if (headerSt) headerSt.textContent = `Engine Online | ${dateStr}`;
      return;
    }
  } catch { /* static fallback */ }
  foot?.classList.remove("online");
  headerSt?.classList.remove("online");
  if (label) label.textContent = `Static | ${dateStr}`;
  if (headerSt) headerSt.textContent = `Static | ${dateStr}`;
}

async function main() {
  document.getElementById("menu-btn")?.addEventListener("click", () => {
    setDrawer(!sidebarEl.classList.contains("open"));
  });
  document.getElementById("drawer-close")?.addEventListener("click", () => setDrawer(false));
  backdropEl?.addEventListener("click", () => setDrawer(false));

  try {
    await loadData();
  } catch (err) {
    viewEl.innerHTML = `<div class="empty"><p style="font-weight:600;color:var(--ink)">Could not load dashboard data.</p>
      <p>${err.message}</p>
      <p style="margin-top:10px">Run <code>python scripts/export_dashboard_data.py</code>, then start the server.</p></div>`;
    return;
  }

  buildNav();
  buildScenePicker();
  const sel = document.getElementById("scene-select");
  sel?.addEventListener("change", (e) => {
    setScene(e.target.value);
    updateSceneMeta();
  });

  const vidSelect = document.getElementById("studio-video-select");
  vidSelect?.addEventListener("change", async (e) => {
    const jid = e.target.value;
    if (!jid) return;
    try {
      await loadVideoIntoStudio(jid);
      if (currentViewId() === "upload" || currentViewId() === "simulation") {
        location.hash = "#/overview";
      }
    } catch (err) {
      console.error("Could not load video into Studio:", err);
    }
  });

  document.getElementById("reset-baseline-btn")?.addEventListener("click", () => {
    resetToSimulationBaseline();
  });

  await refreshStudioVideoList();
  checkEngineStatus();
  renderCurrent();

  onSceneChange(() => {
    buildScenePicker();
    syncProvenanceBanner();
    updateSceneMeta();
    renderCurrent();
  });
  window.addEventListener("hashchange", renderCurrent);
}

main();
