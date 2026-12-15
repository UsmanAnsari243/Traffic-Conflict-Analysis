"""Run small checks against the browser modules with Node (skipped when Node is absent)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "frontend/assets/js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_module(tmp_path, module, body):
    """Import a copy of a dependency-free frontend module as ESM and print `body`'s result as JSON."""
    (tmp_path / "mod.mjs").write_text((JS / module).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "run.mjs").write_text(
        'import * as M from "./mod.mjs";\n' + body + "\nprocess.stdout.write(JSON.stringify(result));\n",
        encoding="utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run.mjs")], capture_output=True, text=True,
                          encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_browser_has_no_second_report_transformer(tmp_path):
    """The server builds the Studio payload; when it cannot, loading fails loudly instead of guessing."""
    result = run_module(tmp_path, "data.js", """
globalThis.fetch = async () => ({ ok: false, status: 503, json: async () => ({ error: "server down" }) });
let message = null;
try { await M.loadVideoIntoStudio("job_1"); } catch (e) { message = String(e.message); }
const result = { has_converter: "convertVideoReportToStudioDashboard" in M, message };
""")
    assert result["has_converter"] is False
    assert "server down" in result["message"]


def test_a_report_without_a_job_id_cannot_be_loaded(tmp_path):
    result = run_module(tmp_path, "data.js", """
let message = null;
try { await M.loadVideoIntoStudio({ events: [] }); } catch (e) { message = String(e.message); }
const result = message;
""")
    assert "job" in result.lower()


def test_headings_escape_report_strings(tmp_path):
    payload = "<img src=x onerror=alert(1)>'"
    html = run_module(tmp_path, "views/ui.js",
                      f"const p = {json.dumps(payload)};"
                      'const result = M.sectionHead(p, p) + M.pageHead(p, "plain");')
    assert "<img" not in html and "&#39;" in html


def test_signal_windows_stay_separate_across_gaps(tmp_path):
    result = run_module(tmp_path, "data.js",
                        'const t = [0, 1, 2, 40, 41].map((s) => ({signal_group: "SG1", state: "red", timestamp_s: s}));'
                        "const result = M.signalWindows(t).map((w) => [w.t0, w.t1, w.items.length]);")
    assert result == [[0, 2, 3], [40, 41, 2]]


def test_a_dashboard_load_error_is_shown_as_text_not_markup():
    source = (JS / "app.js").read_text(encoding="utf-8")
    assert "<p>${err.message}</p>" not in source and "${esc(err.message)}" in source


def test_a_failed_job_shows_why_it_failed(tmp_path):
    result = run_module(tmp_path, "job_labels.js", """
const result = {
  with_reason: M.failedJobLabel({ status: "failed", step: "Error during analysis: Risk model gbm.joblib is missing" }),
  no_reason: M.failedJobLabel({ status: "failed", step: "" }),
  long: M.failedJobLabel({ status: "failed", step: "Error during analysis: " + "x".repeat(400) }).length,
};
""")
    assert result["with_reason"] == "Analysis failed: Risk model gbm.joblib is missing"
    assert result["no_reason"] == "Analysis failed"
    assert result["long"] <= 140


def test_live_view_reports_clean_stream_end_and_stream_error(tmp_path):
    (tmp_path / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")
    (tmp_path / "auth.js").write_text((JS / "auth.js").read_text(encoding="utf-8"), encoding="utf-8")
    views_dir = tmp_path / "views"
    views_dir.mkdir()
    (views_dir / "ui.js").write_text((JS / "views/ui.js").read_text(encoding="utf-8"), encoding="utf-8")
    (views_dir / "live.js").write_text((JS / "views/live.js").read_text(encoding="utf-8"), encoding="utf-8")

    harness = r'''
const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);

function decodeEntities(s) {
  return String(s).replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

function parseAttrs(raw) {
  const attrs = {};
  const re = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw)) !== null) {
    attrs[m[1]] = m[2] ?? m[3] ?? m[4] ?? "";
  }
  return attrs;
}

class FakeTextNode {
  constructor(text) {
    this._text = String(text);
    this.parentNode = null;
  }
  get textContent() { return this._text; }
}

class FakeClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(cls) {
    this._set = new Set(String(cls || "").split(/\s+/).filter(Boolean));
  }
  add(...names) { names.forEach((n) => this._set.add(n)); }
  remove(...names) { names.forEach((n) => this._set.delete(n)); }
  toggle(name, force) {
    const on = force === undefined ? !this._set.has(name) : Boolean(force);
    if (on) this._set.add(name);
    else this._set.delete(name);
    return on;
  }
  contains(name) { return this._set.has(name); }
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.id = "";
    this.attributes = {};
    this.dataset = {};
    this.style = {};
    this.children = [];
    this._nodes = [];
    this.parentNode = null;
    this.listeners = new Map();
    this.classList = new FakeClassList(this);
    this.disabled = false;
    this.checked = false;
    this.hidden = false;
    this.tabIndex = 0;
    this._isBody = false;
  }
  get parentElement() { return this.parentNode; }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur._isBody) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get className() { return [...this.classList._set].join(" "); }
  set className(v) { this.classList._syncFromString(v); }
  get textContent() {
    return this._nodes.map((n) => n.textContent).join("");
  }
  set textContent(v) {
    this._nodes = [];
    this.children = [];
    if (v !== "" && v != null) this.appendChild(new FakeTextNode(String(v)));
  }
  get innerHTML() { return this.textContent; }
  set innerHTML(html) {
    this._nodes = [];
    this.children = [];
    parseHtmlInto(this, String(html || ""));
  }
  setAttribute(name, val) {
    const k = String(name);
    const v = String(val);
    this.attributes[k] = v;
    if (k === "id") this.id = v;
    else if (k === "class") this.className = v;
    else if (k === "disabled") this.disabled = true;
    else if (k === "checked") this.checked = true;
    else if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = v;
    }
  }
  getAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null;
  }
  removeAttribute(name) {
    delete this.attributes[name];
    if (name === "disabled") this.disabled = false;
    else if (name === "checked") this.checked = false;
  }
  appendChild(node) {
    if (node.parentNode) node.parentNode._removeChild(node);
    node.parentNode = this;
    this._nodes.push(node);
    if (node instanceof FakeElement) this.children.push(node);
    return node;
  }
  _removeChild(node) {
    this._nodes = this._nodes.filter((n) => n !== node);
    this.children = this.children.filter((c) => c !== node);
    node.parentNode = null;
  }
  insertBefore(newNode, refNode) {
    if (!refNode) return this.appendChild(newNode);
    if (newNode.parentNode) newNode.parentNode._removeChild(newNode);
    newNode.parentNode = this;
    const idx = this._nodes.indexOf(refNode);
    if (idx < 0) return this.appendChild(newNode);
    this._nodes.splice(idx, 0, newNode);
    this.children = this._nodes.filter((n) => n instanceof FakeElement);
    return newNode;
  }
  insertAdjacentElement(pos, el) {
    if (pos === "afterend" && this.parentNode) {
      const idx = this.parentNode._nodes.indexOf(this);
      const next = this.parentNode._nodes[idx + 1] || null;
      this.parentNode.insertBefore(el, next);
    }
    return el;
  }
  insertAdjacentHTML() {}
  replaceChildren(...nodes) {
    this._nodes = [];
    this.children = [];
    nodes.forEach((n) => this.appendChild(n));
  }
  remove() { this.parentNode?._removeChild(this); }
  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const arr = this.listeners.get(type);
    if (arr) this.listeners.set(type, arr.filter((f) => f !== fn));
  }
  dispatchEvent(evt) {
    evt.target ??= this;
    evt.currentTarget = this;
    for (const fn of [...(this.listeners.get(evt.type) || [])]) fn(evt);
    return true;
  }
  click() { this.dispatchEvent({ type: "click", target: this, preventDefault() {} }); }
  focus() { globalThis.document.activeElement = this; }
  _matches(sel) {
    const part = sel.trim();
    if (!part) return false;
    const attrMatch = part.match(/^([a-zA-Z0-9_-]*)\[([a-zA-Z0-9_-]+)(?:=["']?([^"'\]]*)["']?)?\]$/);
    if (attrMatch) {
      const [, tag, attr, val] = attrMatch;
      if (tag && this.tagName !== tag.toUpperCase()) return false;
      const got = this.getAttribute(attr);
      return val === undefined ? got !== null : got === val;
    }
    if (part.startsWith("#")) return this.id === part.slice(1);
    if (part.startsWith(".")) return this.classList.contains(part.slice(1));
    return this.tagName === part.toUpperCase();
  }
  closest(sel) {
    let cur = this;
    while (cur && cur instanceof FakeElement) {
      if (cur._matches(sel)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch._matches(sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

class FakeSelectElement extends FakeElement {
  constructor() {
    super("select");
    this._value = null;
  }
  get options() { return this.children.filter((c) => c.tagName === "OPTION"); }
  get selectedIndex() { return this.options.length ? 0 : -1; }
  get selectedOptions() { return this.selectedIndex >= 0 ? [this.options[this.selectedIndex]] : []; }
  get value() {
    if (this._value !== null) return this._value;
    return this.options[0]?.getAttribute("value") ?? "";
  }
  set value(v) { this._value = String(v); }
}

class FakeImageElement extends FakeElement {
  constructor() {
    super("img");
    this.onload = null;
    this.onerror = null;
  }
  get src() { return this.getAttribute("src") ?? ""; }
  set src(v) { this.setAttribute("src", v); }
}

function makeElement(tag) {
  const t = tag.toLowerCase();
  if (t === "select") return new FakeSelectElement();
  if (t === "img") return new FakeImageElement();
  return new FakeElement(t);
}

function parseHtmlInto(rootEl, html) {
  const stack = [rootEl];
  const re = /<\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>/g;
  let last = 0;
  let m;
  while ((m = re.exec(html)) !== null) {
    if (m.index > last) {
      stack[stack.length - 1].appendChild(new FakeTextNode(decodeEntities(html.slice(last, m.index))));
    }
    last = re.lastIndex;
    const raw = m[0];
    const tag = m[1].toLowerCase();
    if (raw.startsWith("</")) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === tag.toUpperCase()) { stack.length = i; break; }
      }
      continue;
    }
    const el = makeElement(tag);
    for (const [k, v] of Object.entries(parseAttrs(m[2]))) el.setAttribute(k, v);
    stack[stack.length - 1].appendChild(el);
    if (!m[3] && !VOID_TAGS.has(tag)) stack.push(el);
  }
  if (last < html.length) {
    stack[stack.length - 1].appendChild(new FakeTextNode(decodeEntities(html.slice(last))));
  }
}

const body = new FakeElement("body");
body._isBody = true;
const docListeners = new Map();
globalThis.document = {
  body,
  activeElement: null,
  createElement: (tag) => makeElement(tag),
  createTextNode: (t) => new FakeTextNode(t),
  getElementById: (id) => body.querySelector(`#${id}`),
  querySelector: (sel) => body.querySelector(sel),
  addEventListener: (type, fn) => {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
};

const winListeners = new Map();
globalThis.window = globalThis;
globalThis.location = { href: "http://127.0.0.1:8000/", origin: "http://127.0.0.1:8000" };
globalThis.sessionStorage = { getItem: () => "", setItem: () => {} };
globalThis.CSS = { escape: (s) => String(s) };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.HTMLSelectElement = FakeSelectElement;
globalThis.HTMLImageElement = FakeImageElement;
globalThis.Event = class { constructor(type, opts = {}) { this.type = type; this.bubbles = !!opts.bubbles; } };
globalThis.addEventListener = (type, fn) => {
  if (!winListeners.has(type)) winListeners.set(type, []);
  winListeners.get(type).push(fn);
};
globalThis.removeEventListener = (type, fn) => {
  const arr = winListeners.get(type);
  if (arr) winListeners.set(type, arr.filter((f) => f !== fn));
};

let nextTimerId = 0;
const intervals = new Map();
globalThis.setInterval = (fn, ms) => {
  const id = ++nextTimerId;
  intervals.set(id, { fn, ms });
  return id;
};
globalThis.clearInterval = (id) => {
  if (id != null) intervals.delete(id);
};

const telemetryQueue = [];
function jsonResp(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ "content-type": "application/json" }),
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  };
}

globalThis.fetch = async (url) => {
  const path = String(url);
  if (path.startsWith("/api/jobs")) return jsonResp({ live_videos: ["data/raw/videos/demo.mp4"] });
  if (path.startsWith("/api/v1/cameras")) return jsonResp({ cameras: [] });
  if (path.startsWith("/api/v1/warnings")) return jsonResp({ warnings: [] });
  if (path.startsWith("/api/live-stop")) return jsonResp({ ok: true });
  if (path.startsWith("/api/live-telemetry")) {
    return jsonResp(telemetryQueue.shift() ?? { running: false, state: "stopped", error: null });
  }
  return jsonResp({});
};

const flush = async () => {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
};

const { renderLive } = await import("./views/live.js");
const root = document.createElement("div");
body.appendChild(root);
const unmount = renderLive(root);
await flush();

const startBtn = root.querySelector("#live-start-btn");
const pillEl = root.querySelector("#live-state-pill");
const noteEl = root.querySelector("#live-note");
const imgEl = root.querySelector("#live-stream-img");

// Case A: clean stream end after running
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 18.0, vehicles: 2, frame: 5, tracks: [], recent_conflicts: [] },
  { running: false, state: "stopped", error: null, fps: 0, vehicles: 0, frame: 5, tracks: [], recent_conflicts: [] }
);
startBtn.click();
await flush();
const startedSrc = imgEl.src;
const runningBadge = pillEl.textContent;
const pollEntryA = [...intervals.values()][0];
await pollEntryA.fn();
await flush();
const caseA = {
  startedSrc,
  runningBadge,
  badge: pillEl.textContent,
  note: noteEl.textContent,
  noteDisplay: noteEl.style.display,
  intervalsOpen: intervals.size,
};

// Case B1: stream error reported via telemetry after running
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 14.0, vehicles: 1, frame: 3, tracks: [], recent_conflicts: [] },
  { running: false, state: "failed", error: "Upstream RTSP 503", fps: 0, vehicles: 0, frame: 3, tracks: [], recent_conflicts: [] }
);
startBtn.click();
await flush();
const pollEntryB = [...intervals.values()][0];
await pollEntryB.fn();
await flush();
const caseBTelemetry = {
  badge: pillEl.textContent,
  note: noteEl.textContent,
  noteDisplay: noteEl.style.display,
  intervalsOpen: intervals.size,
};

// Case B2: img.onerror fallback fetching /api/live-telemetry error
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 12.0, vehicles: 1, frame: 1, tracks: [], recent_conflicts: [] },
  { running: false, state: "failed", error: "Upstream RTSP 503" }
);
startBtn.click();
await flush();
await imgEl.onerror();
await flush();
const caseBOnerror = {
  badge: pillEl.textContent,
  note: noteEl.textContent,
  noteDisplay: noteEl.style.display,
  intervalsOpen: intervals.size,
};

unmount();
await flush();
const result = { caseA, caseBTelemetry, caseBOnerror, intervalsAfterUnmount: intervals.size };
process.stdout.write(JSON.stringify(result));
'''
    (tmp_path / "run_live.mjs").write_text(harness, encoding="utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run_live.mjs")], capture_output=True, text=True,
                          encoding="utf-8", timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)

    assert out["caseA"]["startedSrc"].startswith("/api/live-stream?")
    assert "Live" in out["caseA"]["runningBadge"]
    assert "Ended" in out["caseA"]["badge"]
    assert "The stream ended" in out["caseA"]["note"]
    assert out["caseA"]["noteDisplay"] == "block"
    assert out["caseA"]["intervalsOpen"] == 0

    for err_case in (out["caseBTelemetry"], out["caseBOnerror"]):
        assert "Offline" in err_case["badge"]
        assert "Stream error" in err_case["note"]
        assert "Upstream RTSP 503" in err_case["note"]
        assert err_case["noteDisplay"] == "block"
        assert err_case["intervalsOpen"] == 0

    assert out["intervalsAfterUnmount"] == 0


def _dom_harness_prelude():
    return r'''
const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);

function decodeEntities(s) {
  return String(s).replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

function parseAttrs(raw) {
  const attrs = {};
  const re = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw)) !== null) {
    attrs[m[1]] = m[2] ?? m[3] ?? m[4] ?? "";
  }
  return attrs;
}

class FakeTextNode {
  constructor(text) { this._text = String(text); this.parentNode = null; }
  get textContent() { return this._text; }
}

class FakeClassList {
  constructor(el) { this._el = el; this._set = new Set(); }
  _syncFromString(cls) { this._set = new Set(String(cls || "").split(/\s+/).filter(Boolean)); }
  add(...names) { names.forEach((n) => this._set.add(n)); }
  remove(...names) { names.forEach((n) => this._set.delete(n)); }
  toggle(name, force) {
    const on = force === undefined ? !this._set.has(name) : Boolean(force);
    if (on) this._set.add(name);
    else this._set.delete(name);
    return on;
  }
  contains(name) { return this._set.has(name); }
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.id = "";
    this.attributes = {};
    this.dataset = {};
    this.style = {};
    this.children = [];
    this._nodes = [];
    this.parentNode = null;
    this.listeners = new Map();
    this.classList = new FakeClassList(this);
    this.disabled = false;
    this.checked = false;
    this.hidden = false;
    this.tabIndex = 0;
    this._isBody = false;
  }
  get parentElement() { return this.parentNode; }
  get isConnected() {
    let cur = this;
    while (cur) { if (cur._isBody) return true; cur = cur.parentNode; }
    return false;
  }
  get open() { return Object.prototype.hasOwnProperty.call(this.attributes, "open"); }
  set open(v) {
    const prev = this.open;
    if (v) this.setAttribute("open", "");
    else this.removeAttribute("open");
    if (prev !== Boolean(v)) this.dispatchEvent({ type: "toggle", target: this, preventDefault() {} });
  }
  get className() { return [...this.classList._set].join(" "); }
  set className(v) { this.classList._syncFromString(v); }
  get textContent() { return this._nodes.map((n) => n.textContent).join(""); }
  set textContent(v) {
    this._nodes = [];
    this.children = [];
    if (v !== "" && v != null) this.appendChild(new FakeTextNode(String(v)));
  }
  get innerHTML() { return this.textContent; }
  set innerHTML(html) {
    this._nodes = [];
    this.children = [];
    parseHtmlInto(this, String(html || ""));
  }
  setAttribute(name, val) {
    const k = String(name);
    const v = String(val);
    this.attributes[k] = v;
    if (k === "id") this.id = v;
    else if (k === "class") this.className = v;
    else if (k === "disabled") this.disabled = true;
    else if (k === "checked") this.checked = true;
    else if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = v;
    }
  }
  getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null; }
  hasAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attributes, name); }
  removeAttribute(name) {
    delete this.attributes[name];
    if (name === "disabled") this.disabled = false;
    else if (name === "checked") this.checked = false;
  }
  appendChild(node) {
    if (node.parentNode) node.parentNode._removeChild(node);
    node.parentNode = this;
    this._nodes.push(node);
    if (node instanceof FakeElement) this.children.push(node);
    return node;
  }
  _removeChild(node) {
    this._nodes = this._nodes.filter((n) => n !== node);
    this.children = this.children.filter((c) => c !== node);
    node.parentNode = null;
  }
  insertBefore(newNode, refNode) {
    if (!refNode) return this.appendChild(newNode);
    if (newNode.parentNode) newNode.parentNode._removeChild(newNode);
    newNode.parentNode = this;
    const idx = this._nodes.indexOf(refNode);
    if (idx < 0) return this.appendChild(newNode);
    this._nodes.splice(idx, 0, newNode);
    this.children = this._nodes.filter((n) => n instanceof FakeElement);
    return newNode;
  }
  insertAdjacentElement(pos, el) {
    if (pos === "afterend" && this.parentNode) {
      const idx = this.parentNode._nodes.indexOf(this);
      const next = this.parentNode._nodes[idx + 1] || null;
      this.parentNode.insertBefore(el, next);
    }
    return el;
  }
  insertAdjacentHTML() {}
  replaceChildren(...nodes) { this._nodes = []; this.children = []; nodes.forEach((n) => this.appendChild(n)); }
  remove() { this.parentNode?._removeChild(this); }
  contains(other) { let cur = other; while (cur) { if (cur === this) return true; cur = cur.parentNode; } return false; }
  addEventListener(type, fn) { if (!this.listeners.has(type)) this.listeners.set(type, []); this.listeners.get(type).push(fn); }
  removeEventListener(type, fn) { const arr = this.listeners.get(type); if (arr) this.listeners.set(type, arr.filter((f) => f !== fn)); }
  dispatchEvent(evt) {
    evt.target ??= this;
    evt.currentTarget = this;
    for (const fn of [...(this.listeners.get(evt.type) || [])]) fn(evt);
    return true;
  }
  click() { this.dispatchEvent({ type: "click", target: this, preventDefault() {} }); }
  focus() { globalThis.document.activeElement = this; }
  _matchesSingle(part) {
    if (!part) return false;
    const attrMatch = part.match(/^([a-zA-Z0-9_-]*)(?:\.([a-zA-Z0-9_-]+))?\[([a-zA-Z0-9_-]+)(?:=["']?([^"'\]]*)["']?)?\]$/);
    if (attrMatch) {
      const [, tag, cls, attr, val] = attrMatch;
      if (tag && this.tagName !== tag.toUpperCase()) return false;
      if (cls && !this.classList.contains(cls)) return false;
      const got = this.getAttribute(attr);
      return val === undefined ? got !== null : got === val;
    }
    const compound = part.match(/^([a-zA-Z0-9_-]+)?((?:\.[a-zA-Z0-9_-]+)+)$/);
    if (compound) {
      const [, tag, classes] = compound;
      if (tag && this.tagName !== tag.toUpperCase()) return false;
      return classes.split(".").filter(Boolean).every((c) => this.classList.contains(c));
    }
    if (part.startsWith("#")) return this.id === part.slice(1);
    if (part.startsWith(".")) return this.classList.contains(part.slice(1));
    return this.tagName === part.toUpperCase();
  }
  _matches(sel) {
    return String(sel).split(",").some((s) => {
      const tokens = s.trim().split(/\s+/);
      if (!tokens.length) return false;
      if (tokens.length === 1) return this._matchesSingle(tokens[0]);
      if (!this._matchesSingle(tokens[tokens.length - 1])) return false;
      let cur = this.parentNode;
      for (let i = tokens.length - 2; i >= 0; i--) {
        while (cur && cur instanceof FakeElement && !cur._matchesSingle(tokens[i])) cur = cur.parentNode;
        if (!cur || !(cur instanceof FakeElement)) return false;
        cur = cur.parentNode;
      }
      return true;
    });
  }
  closest(sel) {
    let cur = this;
    while (cur && cur instanceof FakeElement) { if (cur._matches(sel)) return cur; cur = cur.parentNode; }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => { for (const ch of node.children) { if (ch._matches(sel)) out.push(ch); walk(ch); } };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  get tHead() { return this.querySelector("thead"); }
  get tBodies() { return this.querySelectorAll("tbody"); }
  get rows() { return this.querySelectorAll("tr"); }
  get cells() { return this.children.filter((c) => c.tagName === "TH" || c.tagName === "TD"); }
}

class FakeSelectElement extends FakeElement {
  constructor() { super("select"); this._value = null; }
  get options() { return this.children.filter((c) => c.tagName === "OPTION"); }
  get selectedIndex() { return this.options.length ? 0 : -1; }
  get selectedOptions() { return this.selectedIndex >= 0 ? [this.options[this.selectedIndex]] : []; }
  get value() { if (this._value !== null) return this._value; return this.options[0]?.getAttribute("value") ?? ""; }
  set value(v) { this._value = String(v); }
}

class FakeImageElement extends FakeElement {
  constructor() { super("img"); this.onload = null; this.onerror = null; }
  get src() { return this.getAttribute("src") ?? ""; }
  set src(v) { this.setAttribute("src", v); }
}

function makeElement(tag) {
  const t = tag.toLowerCase();
  if (t === "select") return new FakeSelectElement();
  if (t === "img") return new FakeImageElement();
  return new FakeElement(t);
}

function parseHtmlInto(rootEl, html) {
  const stack = [rootEl];
  const re = /<\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>/g;
  let last = 0;
  let m;
  while ((m = re.exec(html)) !== null) {
    if (m.index > last) stack[stack.length - 1].appendChild(new FakeTextNode(decodeEntities(html.slice(last, m.index))));
    last = re.lastIndex;
    const raw = m[0];
    const tag = m[1].toLowerCase();
    if (raw.startsWith("</")) {
      for (let i = stack.length - 1; i > 0; i--) { if (stack[i].tagName === tag.toUpperCase()) { stack.length = i; break; } }
      continue;
    }
    const el = makeElement(tag);
    for (const [k, v] of Object.entries(parseAttrs(m[2]))) el.setAttribute(k, v);
    stack[stack.length - 1].appendChild(el);
    if (!m[3] && !VOID_TAGS.has(tag)) stack.push(el);
  }
  if (last < html.length) stack[stack.length - 1].appendChild(new FakeTextNode(decodeEntities(html.slice(last))));
}

const body = new FakeElement("body");
body._isBody = true;
const docListeners = new Map();
globalThis.document = {
  body,
  activeElement: null,
  createElement: (tag) => makeElement(tag),
  createTextNode: (t) => new FakeTextNode(t),
  getElementById: (id) => body.querySelector(`#${id}`),
  querySelector: (sel) => body.querySelector(sel),
  addEventListener: (type, fn) => {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
  removeEventListener: (type, fn) => {
    const arr = docListeners.get(type);
    if (arr) docListeners.set(type, arr.filter((f) => f !== fn));
  },
};
const winListeners = new Map();
globalThis.window = globalThis;
globalThis.location = { href: "http://127.0.0.1:8000/", origin: "http://127.0.0.1:8000", hash: "#/overview" };
globalThis.sessionStorage = { getItem: () => "", setItem: () => {} };
globalThis.CSS = { escape: (s) => String(s) };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.HTMLSelectElement = FakeSelectElement;
globalThis.HTMLImageElement = FakeImageElement;
globalThis.Event = class { constructor(type, opts = {}) { this.type = type; this.bubbles = !!opts.bubbles; } };
globalThis.addEventListener = (type, fn) => { if (!winListeners.has(type)) winListeners.set(type, []); winListeners.get(type).push(fn); };
globalThis.removeEventListener = (type, fn) => { const arr = winListeners.get(type); if (arr) winListeners.set(type, arr.filter((f) => f !== fn)); };
globalThis.echarts = {
  init: () => ({ setOption() {}, resize() {}, dispose() {}, isDisposed: () => false, on() {} }),
};
'''


def test_live_view_clears_placeholder_on_error_and_sync_clears_tracks_on_end(tmp_path):
    """R2 live.js fixes: remove 'Stream ready' on error and synchronously clear Tracked Objects on stream end."""
    (tmp_path / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")
    (tmp_path / "auth.js").write_text((JS / "auth.js").read_text(encoding="utf-8"), encoding="utf-8")
    views_dir = tmp_path / "views"
    views_dir.mkdir()
    (views_dir / "ui.js").write_text((JS / "views/ui.js").read_text(encoding="utf-8"), encoding="utf-8")
    (views_dir / "live.js").write_text((JS / "views/live.js").read_text(encoding="utf-8"), encoding="utf-8")

    script = _dom_harness_prelude() + r'''
let nextTimerId = 0;
const intervals = new Map();
globalThis.setInterval = (fn, ms) => { const id = ++nextTimerId; intervals.set(id, { fn, ms }); return id; };
globalThis.clearInterval = (id) => { if (id != null) intervals.delete(id); };

let resolvePendingStop = null;
const telemetryQueue = [];
function jsonResp(payload, status = 200) {
  return { ok: status >= 200 && status < 300, status, headers: new Headers({ "content-type": "application/json" }), json: async () => payload, text: async () => JSON.stringify(payload) };
}
globalThis.fetch = async (url) => {
  const path = String(url);
  if (path.startsWith("/api/jobs")) return jsonResp({ live_videos: ["data/raw/videos/demo.mp4"] });
  if (path.startsWith("/api/v1/cameras")) return jsonResp({ cameras: [] });
  if (path.startsWith("/api/v1/warnings")) return jsonResp({ warnings: [] });
  if (path.startsWith("/api/live-stop")) {
    return await new Promise((resolve) => { resolvePendingStop = () => resolve(jsonResp({ ok: true })); });
  }
  if (path.startsWith("/api/live-telemetry")) {
    return jsonResp(telemetryQueue.shift() ?? { running: false, state: "stopped", error: null });
  }
  return jsonResp({});
};

const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0)); };
const { renderLive } = await import("./views/live.js");
const root = document.createElement("div");
body.appendChild(root);
const unmount = renderLive(root);
await flush();

const startBtn = root.querySelector("#live-start-btn");
const imgEl = root.querySelector("#live-stream-img");
const phEl = root.querySelector("#live-placeholder");
const vehEl = root.querySelector("#live-vehicles");
const tracksEl = root.querySelector("#live-tracks-wrap");

// 1. Render active track row, then transition to stream end and check BEFORE /api/live-stop resolves!
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 18.0, vehicles: 1, frame: 5, tracks: [{ id: 1, cls: "car", speed_kmh: 35, distance_m: 12, risk: 45, level: "medium" }], recent_conflicts: [] },
  { running: false, state: "stopped", error: null, fps: 0, vehicles: 0, frame: 5, tracks: [], recent_conflicts: [] }
);
startBtn.click();
await flush();
const rowsWhileRunning = tracksEl.querySelectorAll("tr").length;
const unknownSpeed = root.querySelector("#live-ego-speed").textContent;
const pollA = [...intervals.values()][0];
// Trigger end poll without resolving /api/live-stop yet
const endPollPromise = pollA.fn();
// Wait only for /api/live-telemetry microtask, NOT /api/live-stop
await new Promise((r) => setTimeout(r, 0));
const syncAfterEnd = {
  vehicles: vehEl.textContent,
  trRows: tracksEl.querySelectorAll("tr").length,
  placeholderText: phEl.textContent,
  hasErrorClass: phEl.classList.contains("live-placeholder--error"),
};
resolvePendingStop?.();
resolvePendingStop = null;
await endPollPromise;
await flush();

// 2. Stream error via telemetry removes "Stream ready"
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 14.0, vehicles: 1, frame: 3, tracks: [{ id: 2, cls: "person", speed_kmh: 5, distance_m: 6, risk: 70, level: "high" }], recent_conflicts: [] },
  { running: false, state: "failed", error: "Upstream RTSP 503", fps: 0, vehicles: 0, frame: 3, tracks: [], recent_conflicts: [] }
);
startBtn.click();
await flush();
const pollB = [...intervals.values()][0];
const errPollPromise = pollB.fn();
await new Promise((r) => setTimeout(r, 0));
const errTelemetryPh = {
  text: phEl.textContent,
  hasErrorClass: phEl.classList.contains("live-placeholder--error"),
  vehicles: vehEl.textContent,
  trRows: tracksEl.querySelectorAll("tr").length,
};
resolvePendingStop?.();
resolvePendingStop = null;
await errPollPromise;
await flush();

// 3. Stream error via img.onerror removes "Stream ready" immediately
telemetryQueue.push(
  { running: true, state: "running", error: null, fps: 12.0, vehicles: 1, frame: 1, tracks: [], recent_conflicts: [] },
  { running: false, state: "failed", error: "Upstream RTSP 503" }
);
startBtn.click();
await flush();
const onErrPromise = imgEl.onerror();
const syncOnErrorPh = {
  text: phEl.textContent,
  hasErrorClass: phEl.classList.contains("live-placeholder--error"),
};
await new Promise((r) => setTimeout(r, 10));
resolvePendingStop?.();
resolvePendingStop = null;
await onErrPromise;
await flush();

unmount();
process.stdout.write(JSON.stringify({ rowsWhileRunning, unknownSpeed, syncAfterEnd, errTelemetryPh, syncOnErrorPh, finalOnErrText: phEl.textContent }));
'''
    (tmp_path / "run_live_fixes.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run_live_fixes.mjs")], check=False, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)

    assert out["rowsWhileRunning"] >= 2  # thead + 1 track row
    assert out["unknownSpeed"] == "—"
    assert out["syncAfterEnd"]["vehicles"] == "0"
    assert out["syncAfterEnd"]["trRows"] == 0
    assert "Stream ready" not in out["syncAfterEnd"]["placeholderText"]
    assert "Stream ended" in out["syncAfterEnd"]["placeholderText"]

    assert out["errTelemetryPh"]["hasErrorClass"] is True
    assert "Stream ready" not in out["errTelemetryPh"]["text"]
    assert "Stream unavailable" in out["errTelemetryPh"]["text"]
    assert out["errTelemetryPh"]["vehicles"] == "0"
    assert out["errTelemetryPh"]["trRows"] == 0

    assert out["syncOnErrorPh"]["hasErrorClass"] is True
    assert "Stream ready" not in out["syncOnErrorPh"]["text"]
    assert "Stream unavailable" in out["syncOnErrorPh"]["text"]
    assert "Upstream RTSP 503" in out["finalOnErrText"]


def test_progressive_disclosure_layers_across_views(tmp_path):
    """R3 progressive disclosure: secondary panels start collapsed, Layer 1 remains visible, and zero fake data."""
    (tmp_path / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")
    for fn in ("auth.js", "charts.js", "data.js", "job_labels.js"):
        (tmp_path / fn).write_text((JS / fn).read_text(encoding="utf-8"), encoding="utf-8")
    views_dir = tmp_path / "views"
    views_dir.mkdir()
    for p in (JS / "views").glob("*.js"):
        (views_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    script = _dom_harness_prelude() + r'''
const studioFixture = {
  generated_at: "2026-01-01T00:00:00Z",
  data_source: { source_type: "real_video", job_id: "job_1", video_filename: "clip.mp4", vehicles_analyzed: 4, assessment: { status: "evaluated" } },
  scenes: [{ id: "job_1", label: "clip.mp4", scenario: "real_video", events: 1 }],
  config: { ttc_danger: 1.5, level_cuts: { medium: 30, high: 60 } },
  calibration_diagnostics: { diagnostics_schema_version: 2, calibration_status: "Auto VP", calibration_mode: "auto_vp_pinhole", baseline_uncertainty_m: 0.45, valid_tracks: 4 },
  overview: {
    job_1: {
      n: 1, minutes: 0.5, duration_s: 30, vehicles: 4, n_high: 1, n_danger: 1, conflicts_per_min: 2.0, closest_ttc: 0.9, median_risk: 82,
      top_type: { name: "Crossing", count: 1, share: 1 },
      when: { minutes: [0], busiest: 0, high: [1], medium: [0] },
      types: [{ name: "Crossing", count: 1 }],
      risk_hist: [{ x0: 80, x1: 85, c: 1 }],
      ttc_hist: [{ x0: 0.75, x1: 1.0, c: 1 }],
      top_events: [{ event_id: "ev1", risk: 82, risk_model_peak: 64, kinematic_override: true, level: "high", type: "Crossing", when: "0:04", ttc: 0.9, instantaneous_ttc: 1.1, confidence: 0.88, uncertainty_m: 0.42, reason: "closing on a crossing path" }],
    },
  },
  events: {
    job_1: {
      events: [{ event_id: "ev1", track_a: 1, track_b: 2, conflict_type: "Crossing", type_name: "Crossing", t_peak: 4.0, t_start: 3.5, t_end: 4.5, risk_peak: 82, peak_risk: 82, risk_model_peak: 64, kinematic_override: true, risk_level: "high", min_ttc: 0.9, instantaneous_ttc: 1.1, mttc: 0.85, drac: 4.1, psd: 0.7, delta_v_kmh: 22, distance: 4.5, closing_speed_kmh: 28, reason: "closing on a crossing path", factors: { ttc_capped: 1.4 } }],
      traj: [{ t: 4.0, track_id: 1, x: 0, y: 0, speed: 8 }, { t: 4.0, track_id: 2, x: 4, y: 0, speed: 6 }],
    },
  },
  evidence: {
    event_level: [
      { method: "ML risk score (trained on SUMO label)", event_recall: 0.9, caught_1s_early: 0.8, event_precision: 0.85, false_alarms_per_min: 0.4, sumo_conflicts: 10 },
      { method: "Baseline: TTC now < 1.5", event_recall: 0.6, caught_1s_early: 0.4, event_precision: 0.7, false_alarms_per_min: 1.1, sumo_conflicts: 10 },
    ],
    calibration: [{ band: "[60, 100]", conflict_rate: 0.8 }],
    ablation: [{ variant: "without junction", pr_auc_change: -0.05 }],
    shap: [{ name: "TTC", mean_abs_shap: 0.9 }, { name: "Closing speed", mean_abs_shap: 0.5 }, { name: "Distance", mean_abs_shap: 0.3 }],
    models: [{ model: "HistGBM", pr_auc: 0.89, f1: 0.82, event_recall: 0.9, false_alarms_per_min: 0.4 }],
    comprehensive: { per_scenario: { crossing: { pr_auc: 0.9, recall: 0.9, f1: 0.85, provenance: "synthetic_sumo" } } },
    evaluation_run: { model_artifact_match: "matched", dataset_manifest_match: "matched", export_integrity: { pairing_status: "matched" }, model_sha256: "abc123", dataset_manifest_sha256: "def456", test_scenes: ["s1"] },
  },
};

const jsonResp = (p) => ({ ok: true, status: 200, headers: new Headers({ "content-type": "application/json" }), json: async () => p, text: async () => JSON.stringify(p) });
globalThis.fetch = async (url) => {
  const path = String(url);
  if (path.startsWith("/api/v1/system/hardware")) return jsonResp({ hardware: { cpu_logical: 8, ram_total_gb: 16, ram_available_gb: 8, disk_free_gb: 100, cuda_available: false }, active_profile: { name: "Balanced", imgsz: 832, frame_stride: 2 } });
  if (path.startsWith("/api/v1/models")) return jsonResp({ models: [{ model_id: "gbm_v1", model_type: "risk", version: "1", backend: "hist_gbm", provenance: "sumo", is_active: true, sha256: "deadbeef1234" }] });
  if (path.startsWith("/api/jobs")) return jsonResp({ jobs: [{ job_id: "job_1", status: "completed", video_filename: "clip.mp4", total_conflicts: 1, surrogate_conflict_score: 82 }] });
  if (path.startsWith("/api/report")) return jsonResp({ job_id: "job_1", video_filename: "clip.mp4", vehicles_analyzed: 4, video_duration_s: 30, total_conflicts: 1, surrogate_conflict_score: 82, overall_rating: "HIGH RISK", annotated_video_url: "/outputs/job_1/annotated.mp4", events: [{ risk_score: 82, risk_model_peak: 64, kinematic_override: true, risk_level: "high", track_a: 1, track_b: 2, conflict_type: "Crossing", time_s: 4, min_ttc: 0.9, distance_m: 4.5, reason: "closing" }], primary_factors: [], interventions: [], timeline: [], bev_map: { tracks: [], pins: [] } });
  return jsonResp({});
};

const { setStudioDashboard } = await import("./data.js");
setStudioDashboard(studioFixture);

const { renderOverview } = await import("./views/overview.js");
const { renderEvents } = await import("./views/events.js");
const { renderEvidence } = await import("./views/evidence.js");
const { renderUpload } = await import("./views/upload.js");

const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0)); };

const ovRoot = document.createElement("div"); body.appendChild(ovRoot);
renderOverview(ovRoot);
const ovClosedCount = ovRoot.querySelectorAll("details.disclosure-panel").filter((d) => !d.open).length;
const ovHasRiskiestTable = ovRoot.textContent.includes("closing on a crossing path") && ovRoot.textContent.includes("Raw ML 64%");
ovRoot.querySelector("#calib-diag-panel").open = true;
const ovOpened = ovRoot.querySelector("#calib-diag-panel").open;

const evRoot = document.createElement("div"); body.appendChild(evRoot);
renderEvents(evRoot);
const evClosedCount = evRoot.querySelectorAll("details.disclosure-panel").filter((d) => !d.open).length;
const evHasModelOverride = evRoot.textContent.includes("Raw ML 64%");

const mdRoot = document.createElement("div"); body.appendChild(mdRoot);
renderEvidence(mdRoot);
await flush();
const mdClosedCount = mdRoot.querySelectorAll("details.disclosure-panel").filter((d) => !d.open).length;
const mdHasComputeSlot = Boolean(mdRoot.querySelector("#compute-hw-slot")) && mdRoot.textContent.includes("gbm_v1");
const mdColabInsideDetails = Boolean(mdRoot.querySelector("#colab-offload-disclosure #colab-bundle-btn"));

const upRoot = document.createElement("div"); body.appendChild(upRoot);
renderUpload(upRoot);
await flush();
const upHasUploadAndJob = Boolean(upRoot.querySelector("#video-input")) && Boolean(upRoot.querySelector(".job-item")) && Boolean(upRoot.querySelector(".job-delete-btn"));
upRoot.querySelector(".job-item").click();
await flush();
const upHasLayer1Report = Boolean(upRoot.querySelector("#annotated-player")) && Boolean(upRoot.querySelector("#annotated-download")) && Boolean(upRoot.querySelector("#export-json-btn"));
const upClosedPostDisclosures = upRoot.querySelectorAll("#report-container details.disclosure-panel").filter((d) => !d.open).length;

process.stdout.write(JSON.stringify({
  ovClosedCount, ovHasRiskiestTable, ovOpened,
  evClosedCount, evHasModelOverride,
  mdClosedCount, mdHasComputeSlot, mdColabInsideDetails,
  upHasUploadAndJob, upHasLayer1Report, upClosedPostDisclosures,
}));
'''
    (tmp_path / "run_r3.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run_r3.mjs")], check=False, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)

    assert out["ovClosedCount"] >= 2
    assert out["ovHasRiskiestTable"] is True
    assert out["ovOpened"] is True
    assert out["evClosedCount"] >= 1
    assert out["evHasModelOverride"] is True
    assert out["mdClosedCount"] >= 3
    assert out["mdHasComputeSlot"] is True
    assert out["mdColabInsideDetails"] is True
    assert out["upHasUploadAndJob"] is True
    assert out["upHasLayer1Report"] is True
    assert out["upClosedPostDisclosures"] >= 3

