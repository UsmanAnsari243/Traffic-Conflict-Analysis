// Small HTML-building helpers shared by every view.
import { fmtInt } from "../data.js";

export function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

export function pageHead(title, sub) {
  return `<div class="page-head"><h1>${esc(title)}</h1>${sub ? `<p class="sub">${sub}</p>` : ""}</div>`;
}

const INFO_ICON =
  '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><circle cx="12" cy="7.8" r=".6" fill="currentColor" stroke="none"/></svg>';

export function callout(html) {
  return `<div class="callout"><span class="mark">${INFO_ICON}</span><div>${html}</div></div>`;
}

// items: [{label, value, note}]; lead = index to emphasise
export function kpis(items, lead = 0) {
  const cells = items
    .map(
      (it, i) =>
        `<div class="kpi${i === lead ? " lead" : ""}">
          <div class="k-label">${esc(it.label)}</div>
          <div class="k-value">${it.value}</div>
          <div class="k-note">${esc(it.note || "")}</div>
        </div>`
    )
    .join("");
  return `<div class="kpis" style="--n:${items.length}">${cells}</div>`;
}

export function sectionHead(title, find) {
  return `<div class="sec-head"><p class="sec-title">${esc(title)}</p>${
    find ? `<p class="sec-find">${find}</p>` : ""
  }</div>`;
}

// A panel wrapping a chart. Returns {html, mount(root)} so the caller can
// build markup first, then initialise the chart once it is in the DOM.
let _cid = 0;
export function chartPanel({ title, find, height = 280, option, caption, cls = "" }) {
  const id = `chart-${++_cid}`;
  const html = `<section class="panel ${cls}">
      ${sectionHead(title, find)}
      <div class="chart" id="${id}"></div>
      ${caption ? `<p class="caption">${caption}</p>` : ""}
    </section>`;
  return {
    html,
    mount(root, render) {
      const el = root.querySelector(`#${id}`);
      if (el) render(el, option, height);
    },
  };
}

export function pill(level, text) {
  const cls = level === "high" ? "high" : level === "medium" ? "medium" : "low";
  return `<span class="pill ${cls}">${esc(text)}</span>`;
}

// inline risk meter for tables
export function meter(value, level) {
  const cls = level === "high" ? "high" : level === "medium" ? "medium" : "low";
  return `<div class="meter"><span class="track"><span class="fill ${cls}" style="width:${Math.max(0, Math.min(100, value))}%"></span></span><span class="val">${Math.round(value)}%</span></div>`;
}

// A search box for a table (wire it with enhanceTable).
const SEARCH_ICON =
  '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>';

export function searchInput(placeholder = "Search…") {
  return `<label class="tsearch">${SEARCH_ICON}<input type="search" placeholder="${esc(placeholder)}" aria-label="${esc(placeholder)}"></label>`;
}

// Make a table's headers click-to-sort, and (optionally) a search box filter rows.
export function enhanceTable(tableEl, { search } = {}) {
  if (!tableEl || !tableEl.tHead || !tableEl.tBodies[0]) return;
  const ths = [...tableEl.tHead.rows[0].cells];
  const tbody = tableEl.tBodies[0];

  const valueOf = (row, i) => {
    const cell = row.cells[i];
    if (!cell) return { raw: "", num: NaN };
    const raw = cell.dataset.sort ?? cell.textContent.trim();
    const num = parseFloat(String(raw).replace(/[^0-9.\-]/g, ""));
    return { raw, num };
  };

  let activeIdx = -1, dir = 1;
  ths.forEach((th, i) => {
    th.classList.add("sortable");
    th.tabIndex = 0;
    th.setAttribute("role", "button");
    const numeric = th.classList.contains("num");
    const sort = () => {
      dir = activeIdx === i ? -dir : 1;
      activeIdx = i;
      ths.forEach((t) => t.removeAttribute("data-dir"));
      th.setAttribute("data-dir", dir > 0 ? "asc" : "desc");
      [...tbody.rows]
        .sort((a, b) => {
          const va = valueOf(a, i), vb = valueOf(b, i);
          const bothNum = !isNaN(va.num) && !isNaN(vb.num) &&
            (numeric || a.cells[i]?.dataset.sort != null);
          const cmp = bothNum ? va.num - vb.num : va.raw.localeCompare(vb.raw);
          return cmp * dir;
        })
        .forEach((r) => tbody.appendChild(r));
    };
    th.addEventListener("click", sort);
    th.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sort(); }
    });
  });

  if (search) {
    search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase();
      let shown = 0;
      [...tbody.rows].forEach((r) => {
        const match = !q || r.textContent.toLowerCase().includes(q);
        r.style.display = match ? "" : "none";
        if (match) shown++;
      });
      let note = tableEl.parentElement.querySelector(".tsearch-empty");
      if (shown === 0 && q) {
        if (!note) {
          note = document.createElement("p");
          note.className = "caption tsearch-empty";
          tableEl.parentElement.appendChild(note);
        }
        note.textContent = `No events match “${search.value.trim()}”.`;
      } else if (note) note.remove();
    });
  }
}

export { fmtInt };
