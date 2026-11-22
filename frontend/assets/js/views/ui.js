// Shared flat UI builders (zero gradients, zero emojis, zero dot labels).

export function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

export function cleanText(s) {
  return String(s || "").replace(/\s*·\s*/g, " — ");
}

export function cleanDisplayName(s) {
  let out = String(s || "").trim();
  if (/^annotated_conflict_video_\d+_[0-9a-f]+\./i.test(out)) {
    return out.replace(/^annotated_conflict_video_\d+_([0-9a-f]+)\./i, "Recorded Conflict ($1).");
  }
  return out.replace(/^(?:annotated_conflict_|annotated_)?video_\d+_[0-9a-f]+_/i, "").trim();
}

export function pageHead(title, sub) {
  return `<div class="page-head"><h1>${esc(title)}</h1>${sub ? `<p class="sub">${cleanText(sub)}</p>` : ""}</div>`;
}

export function animateNumbers() {
  /* Disabled staggered number ticks for instant readability */
}

const INFO_ICON =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/></svg>';

export function callout(html) {
  return `<div class="callout"><span class="mark">${INFO_ICON}</span><div>${html}</div></div>`;
}

export function kpis(items, lead = 0) {
  const cells = items
    .map(
      (it, i) =>
        `<div class="kpi${i === lead ? " lead" : ""}${it.tone === "danger" ? " danger" : ""}">
          <div class="k-label">${esc(it.label)}</div>
          <div class="k-value">${it.value}</div>
          <div class="k-note">${esc(cleanText(it.note || ""))}</div>
        </div>`
    )
    .join("");
  return `<div class="kpis" style="--n:${items.length}">${cells}</div>`;
}

export function sectionHead(title, find, rightHtml = "") {
  const left = `<div class="sec-head-copy"><p class="sec-title">${esc(title)}</p>${
    find ? `<p class="sec-find">${cleanText(find)}</p>` : ""
  }</div>`;
  return `<div class="sec-head">${left}${rightHtml}</div>`;
}

let _cid = 0;
export function chartPanel({ title, find, height = 280, option, caption, cls = "" }) {
  const id = `chart-${++_cid}`;
  const html = `<section class="panel ${cls}">
      ${sectionHead(title, find)}
      <div class="chart" id="${id}"></div>
      ${caption ? `<p class="caption">${cleanText(caption)}</p>` : ""}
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
  const l = String(level || "").toLowerCase();
  const cls = l.includes("high") ? "high" : l.includes("medium") ? "medium" : l.includes("info") ? "info" : "good";
  return `<span class="pill ${cls}">${esc(text)}</span>`;
}

export function meter(value, level) {
  const l = String(level || "").toLowerCase();
  const cls = l.includes("high") ? "high" : l.includes("medium") ? "medium" : "good";
  return `<div class="meter"><span class="track"><span class="fill ${cls}" style="width:${Math.max(0, Math.min(100, value))}%"></span></span><span class="val">${Math.round(value)}%</span></div>`;
}

const SEARCH_ICON =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>';

export function searchInput(placeholder = "Filter...") {
  return `<label class="tsearch">${SEARCH_ICON}<input type="search" placeholder="${esc(placeholder)}" aria-label="${esc(placeholder)}"></label>`;
}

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
        note.textContent = `No events match "${search.value.trim()}".`;
      } else if (note) note.remove();
    });
  }
}

const CHEV_ICON =
  '<svg class="ui-select-chev" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>';
const CHECK_ICON =
  '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';

let _openMenuCloser = null;
let _globalCloseBound = false;

function _ensureGlobalSelectCloser() {
  if (_globalCloseBound || typeof document === "undefined") return;
  _globalCloseBound = true;
  document.addEventListener("click", (e) => {
    if (_openMenuCloser) _openMenuCloser(e.target);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && _openMenuCloser) _openMenuCloser(null);
  });
}

export function upgradeSelect(selectEl) {
  if (!selectEl || selectEl.tagName !== "SELECT" || selectEl.dataset.uiUpgraded === "1") return;
  selectEl.dataset.uiUpgraded = "1";
  _ensureGlobalSelectCloser();

  const parentWrap = selectEl.closest(".select-wrap");
  const isCompact = parentWrap ? parentWrap.classList.contains("select-compact") : false;

  const box = document.createElement("div");
  box.className = `ui-select${isCompact ? " compact" : ""}`;
  selectEl.parentNode.insertBefore(box, selectEl);
  box.appendChild(selectEl);
  selectEl.classList.add("ui-select-native");
  selectEl.tabIndex = -1;

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "ui-select-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  if (selectEl.getAttribute("aria-label")) {
    trigger.setAttribute("aria-label", selectEl.getAttribute("aria-label"));
  }
  const lblSpan = document.createElement("span");
  lblSpan.className = "ui-select-val";
  trigger.appendChild(lblSpan);
  trigger.insertAdjacentHTML("beforeend", CHEV_ICON);

  const menu = document.createElement("div");
  menu.className = "ui-select-menu";
  menu.setAttribute("role", "listbox");
  menu.hidden = true;

  box.appendChild(trigger);
  box.appendChild(menu);

  const closeMenu = () => {
    if (menu.hidden) return;
    menu.hidden = true;
    box.classList.remove("open");
    trigger.setAttribute("aria-expanded", "false");
    if (_openMenuCloser === outsideHandler) _openMenuCloser = null;
  };

  const outsideHandler = (target) => {
    if (!target || !box.contains(target)) closeMenu();
  };

  const syncLabel = () => {
    const opt = selectEl.selectedOptions?.[0] || selectEl.options?.[selectEl.selectedIndex];
    const txt = opt ? opt.textContent.trim() : "Select…";
    lblSpan.textContent = txt || "Select…";
    trigger.title = txt;
    trigger.disabled = !!selectEl.disabled;
    menu.querySelectorAll(".ui-select-opt").forEach((el) => {
      const sel = el.dataset.value === selectEl.value;
      el.classList.toggle("on", sel);
      el.setAttribute("aria-selected", sel ? "true" : "false");
    });
  };

  const rebuildMenu = () => {
    menu.innerHTML = "";
    const addOpt = (opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ui-select-opt";
      btn.setAttribute("role", "option");
      btn.dataset.value = opt.value;
      btn.disabled = !!opt.disabled;
      const t = document.createElement("span");
      t.className = "ui-select-opt-txt";
      t.textContent = opt.textContent;
      const chk = document.createElement("span");
      chk.className = "ui-select-opt-chk";
      chk.innerHTML = CHECK_ICON;
      btn.appendChild(t);
      btn.appendChild(chk);
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (opt.disabled) return;
        const changed = selectEl.value !== opt.value;
        selectEl.value = opt.value;
        syncLabel();
        closeMenu();
        trigger.focus();
        if (changed) {
          selectEl.dispatchEvent(new Event("change", { bubbles: true }));
        }
      });
      menu.appendChild(btn);
    };

    for (const child of selectEl.children) {
      if (child.tagName === "OPTGROUP") {
        const grpLbl = document.createElement("div");
        grpLbl.className = "ui-select-group";
        grpLbl.textContent = child.label || "";
        menu.appendChild(grpLbl);
        for (const opt of child.children) {
          if (opt.tagName === "OPTION") addOpt(opt);
        }
      } else if (child.tagName === "OPTION") {
        addOpt(child);
      }
    }
    syncLabel();
  };

  const openMenu = () => {
    if (selectEl.disabled) return;
    if (_openMenuCloser && _openMenuCloser !== outsideHandler) {
      _openMenuCloser(null);
    }
    rebuildMenu();
    menu.hidden = false;
    box.classList.add("open");
    trigger.setAttribute("aria-expanded", "true");
    _openMenuCloser = outsideHandler;
    const active = menu.querySelector(".ui-select-opt.on");
    active?.scrollIntoView({ block: "nearest" });
  };

  trigger.addEventListener("click", (e) => {
    e.stopPropagation();
    if (menu.hidden) openMenu();
    else closeMenu();
  });

  trigger.addEventListener("keydown", (e) => {
    const opts = [...menu.querySelectorAll(".ui-select-opt:not([disabled])")];
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (menu.hidden) openMenu();
      else if (opts.length) {
        const idx = opts.findIndex((o) => o.classList.contains("on"));
        const next = opts[(idx + (e.key === "ArrowDown" ? 1 : -1) + opts.length) % opts.length];
        next?.focus();
      }
    } else if (e.key === "Enter" || e.key === " ") {
      if (menu.hidden) { e.preventDefault(); openMenu(); }
    }
  });

  menu.addEventListener("keydown", (e) => {
    const opts = [...menu.querySelectorAll(".ui-select-opt:not([disabled])")];
    const cur = opts.indexOf(document.activeElement);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      opts[(cur + 1) % opts.length]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      opts[(cur - 1 + opts.length) % opts.length]?.focus();
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeMenu();
      trigger.focus();
    }
  });

  const protoDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
  if (protoDesc?.get && protoDesc?.set) {
    Object.defineProperty(selectEl, "value", {
      configurable: true,
      get() { return protoDesc.get.call(this); },
      set(v) { protoDesc.set.call(this, v); syncLabel(); },
    });
  }

  selectEl.addEventListener("change", syncLabel);
  const obs = new MutationObserver(() => rebuildMenu());
  obs.observe(selectEl, { childList: true, subtree: true, characterData: true });
  rebuildMenu();
}

export function upgradeCheckbox(chkEl) {
  if (!chkEl || chkEl.type !== "checkbox" || chkEl.dataset.uiUpgraded === "1") return;
  chkEl.dataset.uiUpgraded = "1";
  chkEl.classList.add("ui-check-input");
  const parentLabel = chkEl.closest("label");
  if (parentLabel) parentLabel.classList.add("ui-check-label");
  const box = document.createElement("span");
  box.className = "ui-check-box";
  box.setAttribute("aria-hidden", "true");
  box.innerHTML = CHECK_ICON;
  chkEl.insertAdjacentElement("afterend", box);
}

export function upgradeAllControls(root = document) {
  if (!root || !root.querySelectorAll) return;
  root.querySelectorAll("select").forEach(upgradeSelect);
  root.querySelectorAll('input[type="checkbox"]').forEach(upgradeCheckbox);
}
