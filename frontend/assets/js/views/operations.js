// Traffic Operations & Historical Intelligence — Volume, Composition, Congestion & Persistent SQLite Trends
import { render, barList, chartColors as C, chartFont } from "../charts.js";
import { dataSource, data, isRealVideoMode } from "../data.js";
import { pageHead, sectionHead, kpis, callout, pill, esc, apiRequest, setButtonBusy, showToast, disclosurePanel } from "./ui.js";

export function renderOperations(root) {
  let activeFilters = { camera_id: "", severity: "", event_type: "" };

  const curRep = data()?.raw_report || {};
  const ta = curRep.traffic_analytics || {};
  const inter = curRep.intersection_diagnostics || {};
  const vol = ta.volume_and_mix || {};
  const spd = ta.speeds_kmh || {};
  const hw = ta.headways || {};
  const clsMix = curRep.class_breakdown || vol.by_class || {};

  const queues = inter.queues_and_congestion || {};
  // a missing source object means "not measured", not zero
  // with no road user at all, zero flow or congestion is not a measurement
  const nobody = dataSource().vehicles_analyzed === 0;
  const known = (value, format = (v) => `${v}`) => (value == null || nobody ? "—" : format(value));
  const curKpis = [
    { label: "Analyzed Users", value: known(vol.total_road_users ?? vol.total_users ?? curRep.vehicles_analyzed), note: `${known(vol.vru_count)} VRUs | Flow ${known(vol.hourly_flow_rate)} veh/h` },
    { label: "V85 Speed", value: `${spd.p85_v85 ?? "—"} km/h`, note: `Median V50: ${spd.median_v50 ?? "—"} km/h` },
    { label: "Median Headway", value: hw.median_headway_s != null ? `${hw.median_headway_s} s` : "—", note: `${known(hw.tailgating_events)} short-headway events` },
    { label: "Congestion Proxy", value: known(queues.congestion_index, (v) => Number(v).toFixed(2)), note: `Max queue ${known(queues.max_queue_vehicles)} vehicles` },
  ];

  root.innerHTML = `
    ${pageHead(
      "Traffic Operations & Historical Trends",
      "Flow, modal mix, queue/congestion proxies from the active footage alongside persistent SQLite historical trends and warning logs."
    )}

    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead(
        "Active Clip Traffic Operations",
        isRealVideoMode()
          ? `Operational telemetry for ${dataSource().video_filename || dataSource().job_id}`
          : "Load an analyzed real video to inspect single-clip counts & speeds; SQLite historical records appear below."
      )}
      ${kpis(curKpis, 0)}
      <div class="class-pills" style="margin-top:12px">
        ${Object.entries(clsMix).map(([k, v]) => `<span class="cls-chip ${["person","bicycle","motorcycle"].includes(k) ? "vru" : ""}">${esc(k)} <span class="num">${v}</span></span>`).join("") || `<span class="caption">No class counts yet</span>`}
      </div>
      <div id="ops-ts-chart" class="chart" role="img" aria-label="Active clip user volume and mean speed timeline" style="height:220px;margin-top:8px"></div>
    </section>

    <section class="panel pad-lg" style="margin-bottom:20px">
      ${sectionHead("Historical Analytics & Exposure Trend", "Persistent SQLite records across analyzed videos (grouped by analysis time).")}
      ${disclosurePanel({
        id: "ops-filters-disclosure",
        title: "Historical Query Filters",
        subtitle: "Filter logged sessions and warnings by camera source, event type, or severity.",
        badge: "Optional filters",
        open: false,
        cls: "disclosure-inline",
        bodyHtml: `
          <div class="live-controls" style="margin-bottom:0">
            <div class="live-field">
              <label for="hist-cam-filter">Camera / Source Filter</label>
              <input id="hist-cam-filter" class="live-input" type="text" placeholder="Optional camera_id" />
            </div>
            <div class="live-field">
              <label for="hist-type-filter">Event Type Filter</label>
              <input id="hist-type-filter" class="live-input" type="text" placeholder="e.g. rear_end, vru" />
            </div>
            <div class="live-field">
              <label for="hist-sev-filter">Warning Severity</label>
              <div class="select-wrap">
                <select id="hist-sev-filter">
                  <option value="">All Severities</option>
                  <option value="high">High</option>
                  <option value="medium">Medium</option>
                  <option value="low">Low</option>
                </select>
              </div>
            </div>
            <div class="live-actions" style="margin-left:0">
              <button type="button" class="btn btn-primary" id="hist-refresh-btn">Apply Filters</button>
              <button type="button" class="btn btn-ghost btn-sm" id="hist-clear-btn">Clear</button>
            </div>
          </div>`,
      })}
      <div id="hist-body"><p class="caption">Loading persistent historical metrics from SQLite…</p></div>
    </section>
  `;

  // Render active clip flow time series if present
  const tsEl = root.querySelector("#ops-ts-chart");
  const tsRows = ta.time_series || [];
  if (tsEl && tsRows.length) {
    render(tsEl, {
      grid: { left: 44, right: 44, top: 24, bottom: 26 },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: tsRows.map((r) => `${r.t}s`), axisLabel: { color: C.muted, fontFamily: chartFont, fontSize: 11 } },
      yAxis: [
        { type: "value", name: "Users", axisLabel: { color: C.muted, fontFamily: chartFont, fontSize: 11 } },
        { type: "value", name: "km/h", axisLabel: { color: C.muted, fontFamily: chartFont, fontSize: 11 }, splitLine: { show: false } },
      ],
      series: [
        { name: "Active Users", type: "bar", data: tsRows.map((r) => r.active_users), itemStyle: { color: C.accent } },
        { name: "Mean Speed", type: "line", yAxisIndex: 1, smooth: true, data: tsRows.map((r) => r.mean_speed_kmh), itemStyle: { color: C.good } },
      ],
    }, 220, "Active clip user volume and mean speed timeline");
  } else if (tsEl) {
    tsEl.innerHTML = `<p class="caption">Run or select a video audit to chart per-interval user flow and mean speed.</p>`;
  }

  const histBody = root.querySelector("#hist-body");
  const refreshBtn = root.querySelector("#hist-refresh-btn");
  async function loadHistory(showToastOnFilter = false) {
    const qs = new URLSearchParams();
    if (activeFilters.camera_id) qs.set("camera_id", activeFilters.camera_id);
    if (activeFilters.event_type) qs.set("event_type", activeFilters.event_type);
    if (activeFilters.severity) qs.set("severity", activeFilters.severity);
    try {
      const h = await apiRequest(`/api/v1/history?${qs.toString()}`);
      const tot = h.totals || {};
      const histKpis = [
        { label: "Logged Sessions", value: `${tot.sessions ?? 0}`, note: `${tot.observation_s ?? 0} s cumulative duration` },
        { label: "Cumulative Users", value: `${tot.total_users ?? 0}`, note: `VRUs: ${tot.total_vrus ?? 0}` },
        { label: "Historical Conflicts", value: `${tot.total_conflicts ?? 0}`, note: `${tot.high_risk_conflicts ?? 0} high risk (${tot.conflicts_per_hour ?? 0}/hr)` },
        { label: "Exposure Rate", value: `${tot.exposure_rate_per_1k ?? 0}`, note: "conflicts per 1k users" },
      ];

      const recRows = (h.recurrent_types || []).slice(0, 8);
      const warns = (h.recent_warnings || []).slice(0, 20);

      histBody.innerHTML = `
        ${h.statistical_caution ? callout(`<b>Statistical Scope:</b> ${esc(h.statistical_caution)}`) : ""}
        ${kpis(histKpis, 0)}
        <div style="margin-top:16px;margin-bottom:20px">
          <h3 style="margin:0 0 8px;font-size:14px">Session Exposure Trend</h3>
          <div id="hist-trend-chart" class="chart" role="img" aria-label="Historical session conflict exposure trend" style="height:220px"></div>
        </div>
        ${disclosurePanel({
          id: "ops-taxonomy-disclosure",
          title: "Recurrent Conflict Taxonomy",
          subtitle: "Most frequent conflict categories logged across SQLite sessions.",
          badge: `${recRows.length} type${recRows.length === 1 ? "" : "s"}`,
          open: false,
          bodyHtml: `<div id="hist-types-chart" class="chart" role="img" aria-label="Recurrent conflict taxonomy breakdown" style="height:220px"></div>`,
        })}
        ${disclosurePanel({
          id: "ops-warnings-disclosure",
          title: "Logged Safety Warnings & Lifecycle",
          subtitle: "Acknowledge or resolve persisted live warning state records.",
          badge: `${warns.length} warning${warns.length === 1 ? "" : "s"}`,
          open: false,
          bodyHtml: `
            <div class="table-wrap"><table class="data" aria-label="Logged safety warnings">
              <thead><tr><th>Warning</th><th>Camera</th><th>State</th><th>Type</th><th class="num" title="Surrogate conflict score; not a crash probability">Surrogate Conflict Score</th><th class="num">Min TTC</th><th>Actions</th></tr></thead>
              <tbody>
                ${warns.map((w) => `
                  <tr>
                    <td class="num">${esc(w.warning_id)}</td>
                    <td>${esc(w.camera_id || "—")}</td>
                    <td>${pill(w.state === "critical" ? "high" : w.state === "warning" ? "medium" : "info", w.state)}</td>
                    <td>${esc(w.event_type)}</td>
                    <td class="num">${w.risk_score}%</td>
                    <td class="num">${w.min_ttc != null ? `${w.min_ttc} s` : "—"}</td>
                    <td>
                      <div style="display:flex;gap:6px;flex-wrap:wrap">
                        ${w.state === "resolved" || w.state === "expired" ? "" : `<button type="button" class="btn btn-secondary btn-sm warn-act-btn" data-id="${esc(w.warning_id)}" data-act="ack">Ack</button>`}
                        <button type="button" class="btn btn-secondary btn-sm warn-act-btn" data-id="${esc(w.warning_id)}" data-act="resolve">Resolve</button>
                      </div>
                    </td>
                  </tr>
                `).join("") || `<tr><td colspan="7">No warning lifecycle records persisted yet.</td></tr>`}
              </tbody>
            </table></div>`,
        })}
      `;

      const trend = h.trend || [];
      if (trend.length) {
        render(histBody.querySelector("#hist-trend-chart"), {
          grid: { left: 42, right: 20, top: 20, bottom: 26 },
          tooltip: { trigger: "axis" },
          xAxis: { type: "category", data: trend.map((x) => cleanLabelShort(x.label)), axisLabel: { color: C.muted, fontSize: 10.5 } },
          yAxis: { type: "value", name: "/1k", axisLabel: { color: C.muted, fontSize: 10.5 } },
          series: [{ type: "bar", name: "Conflicts / 1k", data: trend.map((x) => x.exposure_rate_per_1k), itemStyle: { color: C.high } }],
        }, 220, "Historical session conflict exposure trend");
      } else {
        histBody.querySelector("#hist-trend-chart").innerHTML = `<p class="caption">No historical trend points persisted yet.</p>`;
      }

      const taxDisc = histBody.querySelector("#ops-taxonomy-disclosure");
      const mountTaxonomy = () => {
        const typesEl = histBody.querySelector("#hist-types-chart");
        if (!typesEl) return;
        if (recRows.length) {
          render(typesEl, barList(recRows.map((r) => r.type), recRows.map((r) => r.count), { dp: 0 }), 220, "Recurrent conflict taxonomy breakdown");
        } else {
          typesEl.innerHTML = `<p class="caption">No recurrent conflict patterns yet.</p>`;
        }
      };
      taxDisc?.addEventListener("toggle", () => {
        if (taxDisc.open) mountTaxonomy();
      });

      histBody.querySelectorAll(".warn-act-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const wid = btn.dataset.id;
          const act = btn.dataset.act;
          setButtonBusy(btn, true, act === "ack" ? "Acking…" : "Resolving…");
          try {
            await apiRequest(`/api/v1/warnings/${encodeURIComponent(wid)}/${act}`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: "{}",
            });
            showToast(`Warning ${wid} marked ${act === "ack" ? "acknowledged" : "resolved"}`, "good");
            await loadHistory();
          } catch (err) {
            showToast(err.message, "error");
            setButtonBusy(btn, false);
          }
        });
      });

      if (showToastOnFilter) showToast(`Filtered ${tot.sessions ?? 0} sessions`, "info");
    } catch (err) {
      histBody.innerHTML = `<div class="empty" style="padding:20px;text-align:left">
        <p style="margin:0 0 6px;font-weight:600;color:var(--ink)">Could not load historical SQLite metrics</p>
        <p style="margin:0;color:var(--muted);font-size:13px">${esc(err.message || "Start api_server.py to load persistent historical records.")}</p>
      </div>`;
    }
  }

  function cleanLabelShort(s) {
    const str = String(s || "session");
    return str.length > 16 ? str.slice(0, 14) + "…" : str;
  }

  const clearBtn = root.querySelector("#hist-clear-btn");
  const applyFilters = async () => {
    activeFilters.camera_id = root.querySelector("#hist-cam-filter")?.value.trim() || "";
    activeFilters.event_type = root.querySelector("#hist-type-filter")?.value.trim() || "";
    activeFilters.severity = root.querySelector("#hist-sev-filter")?.value || "";
    setButtonBusy(refreshBtn, true, "Filtering…");
    await loadHistory(true);
    setButtonBusy(refreshBtn, false);
  };

  refreshBtn?.addEventListener("click", applyFilters);
  clearBtn?.addEventListener("click", async () => {
    const camIn = root.querySelector("#hist-cam-filter");
    const typeIn = root.querySelector("#hist-type-filter");
    const sevSel = root.querySelector("#hist-sev-filter");
    if (camIn) camIn.value = "";
    if (typeIn) typeIn.value = "";
    if (sevSel) {
      sevSel.value = "";
      sevSel.dispatchEvent(new Event("ui:sync"));
    }
    activeFilters = { camera_id: "", event_type: "", severity: "" };
    setButtonBusy(clearBtn, true, "Resetting…");
    await loadHistory(false);
    setButtonBusy(clearBtn, false);
    showToast("Cleared historical SQLite filters.", "info");
  });
  ["#hist-cam-filter", "#hist-type-filter"].forEach((sel) => {
    root.querySelector(sel)?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        applyFilters();
      }
    });
  });

  loadHistory();
}
