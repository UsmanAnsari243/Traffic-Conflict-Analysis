// App shell: nav, scene picker, hash router, and view mounting.
import {
  loadData, scenes, sceneId, setScene, onSceneChange, data,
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
import { animateNumbers } from "./views/ui.js";

const ICONS = {
  overview: '<path d="M4 13h7V4H4v9Zm0 7h7v-5H4v5Zm9 0h7V11h-7v9Zm0-16v5h7V4h-7Z"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
  events: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  hotspots: '<path d="M12 21s-7-5.2-7-11a7 7 0 0 1 14 0c0 5.8-7 11-7 11Z"/><circle cx="12" cy="10" r="2.5"/>',
  whatif: '<path d="M4 7h11M4 7l3-3M4 7l3 3"/><path d="M20 17H9m11 0-3-3m3 3-3 3"/>',
  playground: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
  evidence: '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 3 3 5-6"/>',
  sim: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m10 9.5 5 2.5-5 2.5Z"/>',
  compare: '<path d="M8 3 4 7l4 4"/><path d="M4 7h12"/><path d="m16 21 4-4-4-4"/><path d="M20 17H8"/>',
};

const VIEWS = [
  { id: "overview", label: "Overview", icon: "overview", render: renderOverview, ready: true },
  { id: "upload", label: "Video analysis", icon: "upload", render: renderUpload, ready: true },
  { id: "simulation", label: "Simulation", icon: "sim", render: renderSimulation, ready: true },
  { id: "compare", label: "Compare scenarios", icon: "compare", render: renderCompare, ready: true },
  { id: "events", label: "Event explorer", icon: "events", render: renderEvents, ready: true },
  { id: "playground", label: "Model sandbox", icon: "playground", render: renderPlayground, ready: true },
  { id: "hotspots", label: "Hotspots", icon: "hotspots", render: renderHotspots, ready: true },
  { id: "whatif", label: "What-if analysis", icon: "whatif", render: renderWhatif, ready: true },
  { id: "evidence", label: "Model evidence", icon: "evidence", render: renderEvidence, ready: true },
];

const viewEl = document.getElementById("view");
const navEl = document.getElementById("nav");

function icon(name) {
  return `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ""}</svg>`;
}

function currentViewId() {
  const id = (location.hash || "#/overview").replace(/^#\//, "");
  return VIEWS.some((v) => v.id === id) ? id : "overview";
}

function buildNav() {
  navEl.innerHTML = VIEWS.map(
    (v) => `<a href="#/${v.id}" data-id="${v.id}">${icon(v.icon)}<span>${v.label}</span>${
      v.ready ? "" : '<span class="soon">soon</span>'
    }</a>`
  ).join("");
}

function buildScenePicker() {
  const sel = document.getElementById("scene-select");
  const groups = {};
  scenes().forEach((s) => {
    (groups[s.scenario] ||= []).push(s);
  });
  sel.innerHTML = Object.entries(groups)
    .map(([scenario, list]) => {
      const name = scenario.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
      const opts = list
        .map((s) => `<option value="${s.id}">${s.label}</option>`)
        .join("");
      return `<optgroup label="${name}">${opts}</optgroup>`;
    })
    .join("");
  sel.value = sceneId();
  sel.addEventListener("change", (e) => setScene(e.target.value));
}

function setActiveNav(id) {
  navEl.querySelectorAll("a").forEach((a) => {
    a.classList.toggle("active", a.dataset.id === id);
  });
}

function placeholder(v) {
  return `
    <div class="page-head">
      <h1>${v.label}</h1>
      <p class="sub">This view is being ported from the previous dashboard into the new interface.</p>
    </div>
    <div class="empty">
      <p style="margin:0 0 6px;font-weight:600;color:var(--ink)">Coming in the next build stage</p>
      <p style="margin:0">The <b>${v.label}</b> charts are next in line. The data for them is already exported and ready.</p>
    </div>`;
}

function renderCurrent() {
  const id = currentViewId();
  const v = VIEWS.find((x) => x.id === id);
  setActiveNav(id);
  disposeAll(viewEl);
  viewEl.scrollTop = 0;
  window.scrollTo(0, 0);
  if (v.ready && v.render) {
    v.render(viewEl);
    animateNumbers(viewEl);
  } else {
    viewEl.innerHTML = placeholder(v);
  }
}

async function main() {
  try {
    await loadData();
  } catch (err) {
    viewEl.innerHTML = `<div class="empty"><p style="font-weight:600;color:var(--ink)">Could not load the data.</p>
      <p>${err.message}</p>
      <p style="margin-top:10px">Generate it with <code>python scripts/export_dashboard_data.py</code>, then serve this folder with <code>python -m http.server</code>.</p></div>`;
    return;
  }

  const gen = data().generated_at;
  if (gen) {
    const d = new Date(gen);
    document.getElementById("generated-at").textContent =
      "Data from " + d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  }

  buildNav();
  buildScenePicker();
  renderCurrent();

  onSceneChange(() => renderCurrent());
  window.addEventListener("hashchange", renderCurrent);

  // glass spotlight: panels read the cursor position as CSS variables
  viewEl.addEventListener("pointermove", (e) => {
    const card = e.target.closest && e.target.closest(".panel, .kpis, .callout");
    if (!card) return;
    const r = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${e.clientX - r.left}px`);
    card.style.setProperty("--my", `${e.clientY - r.top}px`);
  });
}

main();
