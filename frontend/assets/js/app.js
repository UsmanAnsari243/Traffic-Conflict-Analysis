// App shell: clean sidebar navigation, topbar context, provenance banner, mobile drawer, and hash routing.
import "./auth.js";          // first: adds the access token to requests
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
} from "./data.js";
import { disposeAll } from "./charts.js";
import { renderOverview } from "./views/overview.js";
import { renderCompare } from "./views/compare.js";
import { renderHotspots } from "./views/hotspots.js";
import { renderWhatif } from "./views/whatif.js";
import { renderEvidence } from "./views/evidence.js";
import { renderEvents } from "./views/events.js";
import { renderIntersection } from "./views/intersection.js";
import { renderOperations } from "./views/operations.js";
import { renderPlayground } from "./views/playground.js";
import { renderUpload } from "./views/upload.js";
import { renderDemo } from "./views/demo.js";
import { renderLive, stopLiveStream } from "./views/live.js";
import { upgradeAllControls, pill, esc, cleanDisplayName } from "./views/ui.js";

const ICONS = {
  overview: '<path d="M4 13h7V4H4v9Zm0 7h7v-5H4v5Zm9 0h7V11h-7v9Zm0-16v5h7V4h-7Z"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
  intersection: '<path d="M9 3v18M15 3v18M3 9h18M3 15h18"/>',
  operations: '<path d="M3 18h18M6 14v-4M12 14V6M18 14v-7"/>',
  compare: '<path d="M8 3 4 7l4 4"/><path d="M4 7h12"/><path d="m16 21 4-4-4-4"/><path d="M20 17H8"/>',
  events: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  hotspots: '<path d="M12 21s-7-5.2-7-11a7 7 0 0 1 14 0c0 5.8-7 11-7 11Z"/><circle cx="12" cy="10" r="2.5"/>',
  whatif: '<path d="M4 7h11M4 7l3-3M4 7l3 3"/><path d="M20 17H9m11 0-3-3m3 3-3 3"/>',
  playground: '<path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/>',
  evidence: '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 3 3 5-6"/>',
  live: '<rect x="2" y="6" width="14" height="12" rx="2"/><path d="m22 8-6 4 6 4V8Z"/>',
};

const VIEWS = [
  { id: "overview", label: "Overview", shortLabel: "Overview", group: "Monitor", icon: "overview", render: renderOverview, sceneScoped: true, inTopNav: true },
  { id: "live", label: "Live Stream", shortLabel: "Live", group: "Monitor", icon: "live", render: renderLive, sceneScoped: false, inTopNav: true },
  { id: "intersection", label: "Intersections & Signals", shortLabel: "Intersections", group: "Monitor", icon: "intersection", render: renderIntersection, sceneScoped: false, inTopNav: true },
  { id: "operations", label: "Traffic Ops & History", shortLabel: "Ops & History", group: "Operations", icon: "operations", render: renderOperations, sceneScoped: false, inTopNav: true },
  { id: "events", label: "Event Explorer", shortLabel: "Events", group: "Diagnostics", icon: "events", render: renderEvents, sceneScoped: true, inTopNav: true },
  { id: "hotspots", label: "Spatial Hotspots", shortLabel: "Hotspots", group: "Diagnostics", icon: "hotspots", render: renderHotspots, sceneScoped: true, inToolsMenu: true },
  { id: "compare", label: "Video Compare", shortLabel: "Video Compare", group: "Diagnostics", icon: "compare", render: renderCompare, sceneScoped: false, inToolsMenu: true },
  { id: "whatif", label: "What-If Mitigations", shortLabel: "What-If", group: "Diagnostics", icon: "whatif", render: renderWhatif, sceneScoped: true, inToolsMenu: true },
  { id: "playground", label: "Risk Calculator", shortLabel: "Risk Calculator", group: "Diagnostics", icon: "playground", render: renderPlayground, sceneScoped: false, inToolsMenu: true },
  { id: "evidence", label: "Models & Compute", shortLabel: "Models", group: "Operations", icon: "evidence", render: renderEvidence, sceneScoped: false, inTopNav: true },
  { id: "demo", label: "Project Video", shortLabel: "Project Video", group: "Diagnostics", icon: "live", render: renderDemo, sceneScoped: false, inToolsMenu: true },
  { id: "upload", label: "Video Analysis", shortLabel: "Analyze Video", group: "Monitor", icon: "upload", render: renderUpload, sceneScoped: false, inToolsMenu: false },
];

export const cleanLabel = (s) => String(s || "").replace(/\s*·\s*/g, " — ");

const viewEl = document.getElementById("view");
const navEl = document.getElementById("nav");
const navTopEl = document.getElementById("nav-top");
const sidebarEl = document.getElementById("sidebar");
const backdropEl = document.getElementById("sidebar-backdrop");
const menuBtnEl = document.getElementById("menu-btn");
const drawerCloseEl = document.getElementById("drawer-close");
const workspaceEl = document.getElementById("workspace");

function icon(name) {
  return `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}

export function currentViewId() {
  const raw = (location.hash || "#/overview").replace(/^#\//, "");
  const id = raw.split("?")[0];
  return VIEWS.some((v) => v.id === id) ? id : "overview";
}

function setDrawer(open) {
  if (!sidebarEl) return;
  sidebarEl.classList.toggle("open", open);
  backdropEl?.classList.toggle("open", open);
  sidebarEl.setAttribute("aria-hidden", open ? "false" : "true");
  menuBtnEl?.setAttribute("aria-expanded", open ? "true" : "false");
  if (workspaceEl && "inert" in workspaceEl) {
    workspaceEl.inert = open;
  }
  if (open) {
    drawerCloseEl?.focus();
  } else if (menuBtnEl && sidebarEl.contains(document.activeElement)) {
    menuBtnEl.focus();
  }
}

function buildNav() {
  const groups = ["Monitor", "Diagnostics", "Operations"];
  navEl.innerHTML = groups
    .map((grp) => {
      const items = VIEWS.filter((v) => v.group === grp)
        .map((v) => `<a href="#/${v.id}" data-id="${v.id}">${icon(v.icon)}<span>${v.label}</span></a>`)
        .join("");
      return `<div class="nav-group"><div class="nav-group-label">${grp}</div>${items}</div>`;
    })
    .join("");

  if (navTopEl) {
    const primaryLinks = VIEWS.filter((v) => v.inTopNav)
      .map((v) => `<a href="#/${v.id}" data-id="${v.id}">${v.shortLabel}</a>`)
      .join("");
    const toolLinks = VIEWS.filter((v) => v.inToolsMenu)
      .map((v) => `<a href="#/${v.id}" data-id="${v.id}">${icon(v.icon)}<span>${v.label}</span></a>`)
      .join("");
    const hasPopover = typeof HTMLElement !== "undefined" && Object.hasOwn(HTMLElement.prototype, "popover");
    navTopEl.innerHTML = `${primaryLinks}
      <div class="top-more-wrap" id="top-more-wrap">
        <button type="button" class="top-more-btn" id="top-more-btn" popovertarget="top-more-menu" aria-expanded="false" aria-controls="top-more-menu">
          <span>More Views</span>
          <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
        </button>
        <div class="top-more-menu" id="top-more-menu" popover="auto" aria-label="Additional views"${hasPopover ? "" : " hidden"}>${toolLinks}</div>
      </div>`;

    const wrap = navTopEl.querySelector("#top-more-wrap");
    const btn = navTopEl.querySelector("#top-more-btn");
    const menu = navTopEl.querySelector("#top-more-menu");

    const positionFallback = () => {
      if (!btn || !menu) return;
      if (typeof CSS !== "undefined" && CSS.supports?.("position-area", "block-end")) return;
      const bRect = btn.getBoundingClientRect();
      const mRect = menu.getBoundingClientRect();
      const top = Math.min(window.innerHeight - mRect.height - 8, bRect.bottom + 8);
      const left = Math.max(8, Math.min(window.innerWidth - mRect.width - 8, bRect.right - mRect.width));
      menu.style.position = "fixed";
      menu.style.margin = "0";
      menu.style.inset = "auto";
      menu.style.top = `${Math.max(8, top)}px`;
      menu.style.left = `${left}px`;
    };

    const closeMore = (restoreFocus = false) => {
      if (!menu) return;
      if (hasPopover && typeof menu.hidePopover === "function") {
        try { if (menu.matches(":popover-open")) menu.hidePopover(); } catch { /* ignore */ }
      } else if (!menu.hidden) {
        menu.hidden = true;
        wrap?.classList.remove("open");
        btn?.setAttribute("aria-expanded", "false");
      }
      if (restoreFocus) btn?.focus();
    };

    if (hasPopover && menu) {
      menu.addEventListener("toggle", (e) => {
        const isOpen = e.newState === "open";
        wrap?.classList.toggle("open", isOpen);
        btn?.setAttribute("aria-expanded", String(isOpen));
        if (isOpen) positionFallback();
      });
    } else if (menu) {
      btn?.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = menu.hidden;
        menu.hidden = !willOpen;
        wrap?.classList.toggle("open", willOpen);
        btn?.setAttribute("aria-expanded", String(willOpen));
      });
      document.addEventListener("click", (e) => {
        if (wrap && !wrap.contains(e.target)) closeMore(false);
      });
    }

    menu?.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeMore(true);
      }
    });
    menu?.addEventListener("click", (e) => {
      if (e.target.closest("a")) closeMore(false);
    });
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
      const opts = list.map((s) => `<option value="${esc(s.id)}">${esc(cleanLabel(s.label))}</option>`).join("");
      return `<optgroup label="${esc(name)}">${opts}</optgroup>`;
    })
    .join("");
  sel.value = sceneId();
  updateSceneMeta();
  upgradeAllControls(sel.parentElement || sel);
}

function syncProvenanceBanner() {
  const tagEl = document.getElementById("provenance-tag");
  const badgesEl = document.getElementById("provenance-badges");
  const vidSelect = document.getElementById("studio-video-select");
  const provBar = document.getElementById("provenance-bar");
  if (!tagEl || !badgesEl) return;

  if (isRealVideoMode()) {
    const ds = dataSource();
    const diag = calibrationDiagnostics() || {};
    const jid = ds.job_id || "";
    const fname = cleanDisplayName(ds.video_filename || ds.clean_name || jid || "Video Audit");
    provBar?.classList.add("real-video-active");
    tagEl.textContent = "Real-Video Audit";
    tagEl.title = `${fname} (${jid})`;

    const egoPct = diag.ego_motion_confidence != null ? `${Math.round(diag.ego_motion_confidence * 100)}%` : "—";
    const depthPct = diag.depth_confidence != null ? `${Math.round(diag.depth_confidence * 100)}%` : "—";
    const validTrk = diag.valid_tracks ?? ds.vehicles_analyzed ?? 0;
    const rawCalib = diag.calibration_status || "Calibration not reported";
    const shortCalib = rawCalib.replace(/Auto Vanishing-Point Homography/i, "Auto VP");

    badgesEl.innerHTML = [
      pill("info", shortCalib),
      pill(diag.ego_motion_confidence != null ? "good" : "info", `Ego ${egoPct}`),
      pill(diag.depth_confidence != null ? "good" : "info", `Depth ${depthPct}`),
      pill("info", `${validTrk} user${validTrk === 1 ? "" : "s"}`),
    ].join("");

    if (vidSelect && vidSelect.value !== jid) {
      vidSelect.value = jid;
      vidSelect.dispatchEvent(new Event("ui:sync"));
    }
  } else {
    provBar?.classList.remove("real-video-active");
    tagEl.textContent = "Workspace Ready";
    tagEl.removeAttribute("title");
    badgesEl.innerHTML = pill("info", "No Clip Loaded");
    if (vidSelect) {
      vidSelect.value = "";
      vidSelect.dispatchEvent(new Event("ui:sync"));
    }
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
  } catch (err) {
    console.warn("Could not load the analysis list", err);      // static mode has no API
  }

  const curJob = isRealVideoMode() ? dataSource().job_id : "";
  const optsHtml = [
    `<option value="">Switch footage…</option>`,
    ...jobs.map((j) => {
      const jid = j.job_id || "";
      const name = cleanDisplayName(j.video_filename || jid);
      const nConf = j.total_conflicts ?? 0;
      const found = j.assessment?.status === "not_evaluated" ? "not evaluated" : `${nConf} conflict${nConf === 1 ? "" : "s"}`;
      return `<option value="${esc(jid)}">${esc(name)} (${found})</option>`;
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
  const activeV = VIEWS.find((v) => v.id === id);
  [navEl, navTopEl].forEach((container) => {
    container?.querySelectorAll("a[data-id]").forEach((a) => {
      const on = a.dataset.id === id;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  });
  const moreBtn = navTopEl?.querySelector("#top-more-btn");
  if (moreBtn) {
    moreBtn.classList.toggle("active", Boolean(activeV?.inToolsMenu));
  }
}

let activeViewId = null;
let activeCleanup = null;
let renderSeq = 0;

function renderCurrent() {
  const id = currentViewId();
  const v = VIEWS.find((x) => x.id === id) || VIEWS[0];
  const mySeq = ++renderSeq;
  viewEl.dataset.renderSeq = String(mySeq);
  viewEl.dataset.activeView = v.id;
  if (typeof activeCleanup === "function") {
    try { activeCleanup(); } catch { /* ignore cleanup error */ }
    activeCleanup = null;
  }
  if (activeViewId === "live" && v.id !== "live") {
    stopLiveStream({ silent: true });
  }
  activeViewId = v.id;
  document.title = `${v.label} | Traffic Conflict AI`;
  setActiveNav(v.id);
  syncTopbar(v);
  disposeAll(viewEl);
  viewEl.scrollTop = 0;
  window.scrollTo(0, 0);
  viewEl.classList.remove("view-enter");
  void viewEl.offsetWidth;
  viewEl.classList.add("view-enter");
  const maybeCleanup = v.render(viewEl);
  upgradeAllControls(viewEl);
  if (typeof maybeCleanup === "function") {
    activeCleanup = maybeCleanup;
  }
}

async function checkEngineStatus() {
  const foot = document.getElementById("status-pill");
  const headerSt = document.getElementById("header-status");
  const headerStTxt = document.getElementById("header-status-text");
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
      if (headerSt) headerSt.title = `Engine Online | Dataset ${dateStr}`;
      if (headerStTxt) headerStTxt.textContent = "Engine Online";
      if (label) label.textContent = `Engine Online | ${dateStr}`;
      return;
    }
  } catch { /* static fallback */ }
  foot?.classList.remove("online");
  headerSt?.classList.remove("online");
  if (headerSt) headerSt.title = `Static Workspace | ${dateStr}`;
  if (headerStTxt) headerStTxt.textContent = "Static Mode";
  if (label) label.textContent = `Static | ${dateStr}`;
}

async function main() {
  menuBtnEl?.addEventListener("click", () => {
    setDrawer(!sidebarEl.classList.contains("open"));
  });
  drawerCloseEl?.addEventListener("click", () => setDrawer(false));
  backdropEl?.addEventListener("click", () => setDrawer(false));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && sidebarEl?.classList.contains("open")) {
      setDrawer(false);
    }
  });
  sidebarEl?.addEventListener("keydown", (e) => {
    if (e.key !== "Tab" || !sidebarEl.classList.contains("open")) return;
    const focusables = [...sidebarEl.querySelectorAll('a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])')];
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });

  try {
    await loadData();
  } catch (err) {
    viewEl.innerHTML = `<div class="empty"><p style="font-weight:600;color:var(--ink)">Could not load dashboard data.</p>
      <p>${esc(err.message)}</p>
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
      if (currentViewId() === "upload") {
        location.hash = "#/overview";
      }
    } catch (err) {
      console.error("Could not load video into Studio:", err);
    }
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
