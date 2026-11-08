// Loads the exported dashboard.json and holds the small amount of shared state
// (which scene is selected). Everything downstream reads pre-computed numbers.

const state = {
  data: null,
  sceneId: null,
  listeners: new Set(),
};

export async function loadData() {
  const res = await fetch("data/dashboard.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`Could not load dashboard.json (${res.status})`);
  state.data = await res.json();
  const scenes = state.data.scenes || [];
  // prefer a scene that actually has conflicts, else the first
  const withEvents = scenes.find((s) => s.events > 0) || scenes[0];
  state.sceneId = withEvents ? withEvents.id : null;
  return state.data;
}

export const data = () => state.data;
export const scenes = () => (state.data ? state.data.scenes : []);
export const sceneId = () => state.sceneId;
export const config = () => (state.data ? state.data.config : {});

export function scene() {
  return scenes().find((s) => s.id === state.sceneId) || null;
}

export function setScene(id) {
  if (id === state.sceneId) return;
  state.sceneId = id;
  state.listeners.forEach((fn) => fn(id));
}

export function onSceneChange(fn) {
  state.listeners.add(fn);
  return () => state.listeners.delete(fn);
}

// per-view slices for the current scene
export const overviewOf = (id = state.sceneId) => state.data?.overview?.[id] || null;
export const hotspotsOf = (id = state.sceneId) => state.data?.hotspots?.[id] || null;
export const whatifOf = (id = state.sceneId) => state.data?.whatif?.[id] || null;
export const compare = () => state.data?.compare || null;

// ---------- formatting ----------
export const fmtInt = (n) =>
  n == null ? "—" : Math.round(n).toLocaleString("en-US");

export const fmtPct = (frac, dp = 0) =>
  frac == null ? "—" : `${(frac * 100).toFixed(dp)}%`;

export const fmtPctRaw = (val, dp = 0) =>
  val == null ? "—" : `${val.toFixed(dp)}%`;

export const fmtTtc = (s) => (s == null ? "—" : `${s.toFixed(1)} s`);

export function levelClass(level) {
  return level === "high" ? "high" : level === "medium" ? "medium" : "low";
}

export function capitalize(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}
