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
                          encoding="utf-8", timeout=60)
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
                          encoding="utf-8", timeout=30)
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
