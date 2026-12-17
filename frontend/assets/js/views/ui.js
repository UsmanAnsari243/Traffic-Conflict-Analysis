// Shared flat UI builders (zero gradients, zero emojis, zero dot labels).

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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
  const left = `<div class="sec-head-copy"><h2 class="sec-title">${esc(title)}</h2>${
    find ? `<p class="sec-find">${esc(cleanText(find))}</p>` : ""
  }</div>`;
  return `<div class="sec-head">${left}${rightHtml}</div>`;
}

export function disclosurePanel({ id = "", title, subtitle = "", badge = "", open = false, cls = "", bodyHtml = "" } = {}) {
  const idAttr = id ? ` id="${esc(id)}"` : "";
  const openAttr = open ? " open" : "";
  const extraCls = cls ? ` ${esc(cls)}` : "";
  return `<details class="disclosure-panel${extraCls}"${idAttr}${openAttr}>
    <summary class="disclosure-summary">
      <span class="disclosure-summary-copy">
        <span class="disclosure-title">${esc(title || "")}</span>
        ${subtitle ? `<span class="disclosure-sub">${esc(cleanText(subtitle))}</span>` : ""}
      </span>
      ${badge ? `<span class="disclosure-badge">${badge}</span>` : ""}
    </summary>
    <div class="disclosure-body">${bodyHtml}</div>
  </details>`;
}

export function bindDisclosureCharts(root, mounts = [], renderFn) {
  if (!root || !Array.isArray(mounts) || !mounts.length) return;
  const active = mounts.filter(Boolean);
  const mounted = new Set();
  const tryMountAll = () => {
    active.forEach((m) => {
      if (mounted.has(m)) return;
      if (typeof m.canMount === "function" && !m.canMount(root)) return;
      const elId = m.id ? root.querySelector(`#${m.id}`) : null;
      const hostDetails = elId?.closest?.("details");
      if (hostDetails && !hostDetails.open) return;
      mounted.add(m);
      m.mount(root, renderFn);
    });
  };
  tryMountAll();
  root.querySelectorAll("details.disclosure-panel, details.disclosure-inline").forEach((det) => {
    if (det.dataset.chartToggleBound === "1") return;
    det.dataset.chartToggleBound = "1";
    det.addEventListener("toggle", () => {
      if (!det.open) return;
      const run = () => {
        tryMountAll();
        if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
          window.dispatchEvent(new Event("resize"));
        }
      };
      if (typeof requestAnimationFrame === "function") requestAnimationFrame(run);
      else run();
    });
  });
}

let _cid = 0;
export function chartPanel({ title, find, height = 280, option, caption, cls = "" }) {
  const id = `chart-${++_cid}`;
  const aria = cleanText(find ? `${title}: ${find}` : title);
  const html = `<section class="panel ${cls}">
      ${sectionHead(title, find)}
      <div class="chart" id="${id}" role="img" aria-label="${esc(aria)}"></div>
      ${caption ? `<p class="caption">${cleanText(caption)}</p>` : ""}
    </section>`;
  return {
    id,
    html,
    mount(root, render) {
      const el = root.querySelector(`#${id}`);
      if (el) render(el, option, height, aria);
    },
  };
}

const PILL_ICONS = {
  high: '<svg viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.2 14.2 13H1.8Z"/><line x1="8" y1="6.4" x2="8" y2="9.4"/><circle cx="8" cy="11.3" r="0.5" fill="currentColor"/></svg>',
  medium: '<svg viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="6"/><line x1="8" y1="5" x2="8" y2="8.5"/><circle cx="8" cy="11" r="0.5" fill="currentColor"/></svg>',
  good: '<svg viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3.5 8.5 6.5 11.5 12.5 5"/></svg>',
  info: '<svg viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="6"/><line x1="8" y1="7" x2="8" y2="11"/><circle cx="8" cy="4.9" r="0.4" fill="currentColor"/></svg>',
};

export function pill(level, text) {
  const l = String(level || "").toLowerCase();
  const cls = l.includes("high") || l.includes("crit") ? "high" : l.includes("medium") || l.includes("warn") ? "medium" : l.includes("info") || l.startsWith("not") ? "info" : "good";
  return `<span class="pill ${cls}">${PILL_ICONS[cls] || ""}${esc(text)}</span>`;
}

export function meter(value, level) {
  const l = String(level || "").toLowerCase();
  const cls = l.includes("high") ? "high" : l.includes("medium") ? "medium" : "good";
  const v = Math.max(0, Math.min(100, Number(value) || 0));
  return `<div class="meter" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(v)}" aria-label="${esc(cls)} risk ${Math.round(v)} percent"><span class="track"><span class="fill ${cls}" style="width:${v}%"></span></span><span class="val">${Math.round(v)}%</span></div>`;
}

const SEARCH_ICON =
  '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>';

export function searchInput(placeholder = "Filter...") {
  return `<label class="tsearch">${SEARCH_ICON}<input type="search" placeholder="${esc(placeholder)}" aria-label="${esc(placeholder)}"></label>`;
}

export function enhanceTable(tableEl, { search } = {}) {
  if (!tableEl || !tableEl.tHead || !tableEl.tBodies[0]) return;
  const wrap = tableEl.closest?.(".table-wrap");
  if (wrap) {
    if (!wrap.hasAttribute("tabindex")) wrap.setAttribute("tabindex", "0");
    if (!wrap.getAttribute("role")) wrap.setAttribute("role", "region");
    if (!wrap.getAttribute("aria-label")) {
      wrap.setAttribute("aria-label", tableEl.getAttribute("aria-label") || "Data table");
    }
  }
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
    th.setAttribute("aria-sort", "none");
    const numeric = th.classList.contains("num");
    const sort = () => {
      dir = activeIdx === i ? -dir : 1;
      activeIdx = i;
      ths.forEach((t) => {
        t.removeAttribute("data-dir");
        t.setAttribute("aria-sort", "none");
      });
      th.setAttribute("data-dir", dir > 0 ? "asc" : "desc");
      th.setAttribute("aria-sort", dir > 0 ? "ascending" : "descending");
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

  // Make clickable rows accessible via keyboard Enter / Space
  tbody.querySelectorAll("tr.row-click").forEach((tr) => {
    if (!tr.hasAttribute("tabindex")) tr.tabIndex = 0;
    if (!tr.getAttribute("role")) tr.setAttribute("role", "button");
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        tr.click();
      }
    });
  });

  if (search) {
    search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase();
      let shown = 0;
      [...tbody.rows].forEach((r) => {
        const match = !r.dataset.filtered && (!q || r.textContent.toLowerCase().includes(q));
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
  if (selectEl.id) {
    trigger.id = `${selectEl.id}-trigger`;
    const assocLabel = document.querySelector(`label[for="${CSS.escape(selectEl.id)}"]`);
    if (assocLabel) {
      if (!assocLabel.id) assocLabel.id = `${selectEl.id}-label`;
      trigger.setAttribute("aria-labelledby", assocLabel.id);
      assocLabel.addEventListener("click", (e) => {
        e.preventDefault();
        trigger.focus();
      });
    }
  }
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

  selectEl.addEventListener("ui:sync", syncLabel);
  selectEl.addEventListener("change", syncLabel);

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
    } else if (e.key === "Home") {
      e.preventDefault();
      opts[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      opts[opts.length - 1]?.focus();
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
  root.querySelectorAll("select").forEach((sel) => {
    if (sel.dataset.uiUpgraded === "1") sel.dispatchEvent(new Event("ui:sync"));
    else upgradeSelect(sel);
  });
  root.querySelectorAll('input[type="checkbox"]').forEach(upgradeCheckbox);
}

let _toastTimer = null;
export function showToast(message, tone = "info", durationMs = 4200) {
  const region = typeof document !== "undefined" ? document.getElementById("toast-region") : null;
  if (!region || !message) return;
  const t = document.createElement("div");
  const safeTone = ["good", "warn", "error", "info"].includes(tone) ? tone : "info";
  t.className = `toast toast-${safeTone}`;
  t.innerHTML = `<span class="toast-msg">${esc(message)}</span><button type="button" class="toast-close" aria-label="Dismiss notification">&times;</button>`;
  const closeBtn = t.querySelector(".toast-close");
  const dismiss = () => {
    if (_toastTimer) clearTimeout(_toastTimer);
    if (region.contains(t)) region.replaceChildren();
  };
  const scheduleDismiss = () => {
    if (_toastTimer) clearTimeout(_toastTimer);
    _toastTimer = setTimeout(dismiss, durationMs);
  };
  closeBtn?.addEventListener("click", dismiss);
  t.addEventListener("mouseenter", () => { if (_toastTimer) clearTimeout(_toastTimer); });
  t.addEventListener("mouseleave", scheduleDismiss);
  region.replaceChildren(t);
  scheduleDismiss();
}

export async function apiRequest(url, options = {}) {
  const resp = await fetch(url, { cache: "no-store", ...options });
  let payload = null;
  const ct = resp.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    try { payload = await resp.json(); } catch { payload = null; }
  } else {
    try {
      const txt = await resp.text();
      payload = txt ? JSON.parse(txt) : null;
    } catch { payload = null; }
  }
  if (!resp.ok) {
    const msg = payload?.error || payload?.detail || `Request failed (${resp.status})`;
    const err = new Error(msg);
    err.status = resp.status;
    err.payload = payload;
    throw err;
  }
  return payload || {};
}

export function setButtonBusy(btn, isBusy, busyLabel = "Working…") {
  if (!btn) return;
  if (isBusy) {
    if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = busyLabel;
  } else {
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    if (btn.dataset.origHtml) {
      btn.innerHTML = btn.dataset.origHtml;
      delete btn.dataset.origHtml;
    }
  }
}

export function askInlineConfirm(btn, labelOrOpts = "Click again to confirm", onConfirm) {
  if (!btn) return;
  const opts = typeof labelOrOpts === "object" && labelOrOpts !== null
    ? labelOrOpts
    : { confirmLabel: labelOrOpts, onConfirm };
  const confirmText = String(opts.confirmLabel || "Click again to confirm");
  const cb = typeof opts.onConfirm === "function" ? opts.onConfirm : onConfirm;
  if (btn.dataset.confirmArmed === "1") {
    clearTimeout(Number(btn.dataset.confirmTimer || 0));
    delete btn.dataset.confirmArmed;
    if (btn.dataset.confirmOrig) {
      btn.innerHTML = btn.dataset.confirmOrig;
      delete btn.dataset.confirmOrig;
    }
    btn.classList.remove("btn-danger-arm");
    cb?.();
    return;
  }
  btn.dataset.confirmOrig = btn.innerHTML;
  btn.dataset.confirmArmed = "1";
  btn.classList.add("btn-danger-arm");
  btn.textContent = confirmText;
  const tid = setTimeout(() => {
    delete btn.dataset.confirmArmed;
    if (btn.dataset.confirmOrig) {
      btn.innerHTML = btn.dataset.confirmOrig;
      delete btn.dataset.confirmOrig;
    }
    btn.classList.remove("btn-danger-arm");
  }, 4000);
  btn.dataset.confirmTimer = String(tid);
}

/** Lets a pointer-only canvas be used from the keyboard: arrows move a marker, Enter or Space clicks there. */
export function keyboardPointer(canvas) {
  if (!canvas) return;
  const host = canvas.parentElement;
  host.style.position = "relative";
  const mark = document.createElement("div");
  mark.setAttribute("aria-hidden", "true");
  mark.style.cssText = "position:absolute;width:14px;height:14px;margin:-7px 0 0 -7px;border:2px solid #B8520A;border-radius:50%;box-shadow:0 0 0 2px #fff;pointer-events:none;display:none";
  host.appendChild(mark);
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "application");
  canvas.setAttribute("aria-label", `${canvas.getAttribute("aria-label")}. Arrow keys move the marker (Shift for larger steps), Enter places a point.`);
  let x = 0.5;
  let y = 0.5;
  const show = () => {
    mark.style.left = `${canvas.offsetLeft + x * canvas.offsetWidth}px`;
    mark.style.top = `${canvas.offsetTop + y * canvas.offsetHeight}px`;
    mark.style.display = "block";
  };
  canvas.addEventListener("focus", show);
  canvas.addEventListener("blur", () => { mark.style.display = "none"; });
  canvas.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.1 : 0.01;
    const move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (move) {
      x = Math.min(1, Math.max(0, x + move[0]));
      y = Math.min(1, Math.max(0, y + move[1]));
      show();
    } else if (e.key === "Enter" || e.key === " ") {
      const r = canvas.getBoundingClientRect();
      canvas.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX: r.left + x * r.width, clientY: r.top + y * r.height }));
    } else {
      return;
    }
    e.preventDefault();
  });
}
