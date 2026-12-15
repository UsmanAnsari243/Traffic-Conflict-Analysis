// Compare view — compares all real analyzed videos side by side (no synthetic SUMO placeholders).
import { compare, fmtInt, isRealVideoMode, dataSource, loadVideoIntoStudio } from "../data.js";
import { render, stackedRisk, barList, chartColors as C } from "../charts.js";
import { pageHead, kpis, chartPanel, sectionHead, callout, esc, enhanceTable, cleanDisplayName, showToast, disclosurePanel, bindDisclosureCharts } from "./ui.js";

export async function renderCompare(root) {
  const seq = root.dataset.renderSeq;
  let runs = [];
  let per = [];
  let share = [];
  let loadFailed = false;

  try {
    const res = await fetch("/api/videos", { cache: "no-store" });
    if (res.ok) {
      const payload = await res.json();
      const vids = (payload.videos || []).filter((v) => !v.status || v.status === "completed");
      const known = (n) => (n == null ? null : Number(n));
      runs = vids.map((v) => {
        const name = cleanDisplayName(v.video_filename || v.job_id);
        const total = Number(v.total_conflicts || 0);
        const high = known(v.high_risk_conflicts);          // null when the audit could not be evaluated
        const med = known(v.medium_risk_conflicts);
        const peak = v.accident_probability == null ? null : Math.round(Number(v.accident_probability));
        return {
          job_id: v.job_id,
          scenario: v.job_id,
          name,
          scene: name,
          events: total,
          high,
          medium: med,
          peak_risk: peak,
          rating: v.overall_rating || "NOT RATED",
          vehicles: known(v.vehicles_analyzed),
          duration_s: v.video_duration_s != null ? Number(v.video_duration_s).toFixed(1) : "—",
        };
      });
    }
  } catch {
    loadFailed = true;          // fall back to the in-memory compare slice, and say so
  }
  if (root.dataset.renderSeq !== seq) return;

  if (!runs.length) {
    const cmp = compare();
    if (cmp && Array.isArray(cmp.runs) && cmp.runs.length) {
      runs = cmp.runs;
    }
  }

  if (!runs.length) {
    root.innerHTML =
      pageHead("Video Audit Compare", "Side-by-side comparison across real analyzed traffic videos.") +
      `<div class="empty" style="padding:36px 24px">
        <p style="font-weight:700;font-size:16px;color:var(--ink);margin:0 0 8px">No analyzed videos to compare yet</p>
        <p style="margin:0 0 18px;color:var(--muted)">Analyze real footage under Video Analysis to compare conflict rates, peak risks, and road-user counts across clips.</p>
        <a class="btn btn-primary btn-sm" href="#/upload">Analyze a Real Video</a>
      </div>`;
    return;
  }

  per = runs.map((r) => ({
    ...r,
    name: String(r.name || r.scene || r.job_id || "Video").slice(0, 26),
  }));
  share = per
    .map((p) => ({
      name: p.name,
      share: p.events > 0 ? +((p.high / p.events) * 100).toFixed(1) : 0,
    }))
    .sort((a, b) => b.share - a.share);

  const hasLevels = per.every((p) => p.high != null);
  const ds = dataSource();
  const realVideo = isRealVideoMode();
  const names = per.map((p) => p.name);

  const kpiItems = per.slice(0, 4).map((p) => ({
    label: p.name,
    value: `<span class="num">${p.rating === "NOT EVALUATED" ? "—" : fmtInt(p.events)}</span>`,
    note: `${p.high == null ? "" : `${fmtInt(p.high)} high-risk | `}Peak ${p.peak_risk == null ? "—" : `${p.peak_risk}%`} (${p.rating || "AUDIT"})`,
  }));

  const activeBanner = realVideo
    ? callout(`<b>Comparing Analyzed Real Footage:</b> Active clip <b>${esc(cleanDisplayName(ds.video_filename || ds.job_id))}</b> (${ds.assessment?.status === "not_evaluated" ? "not evaluated" : `${fmtInt(ds.total_conflicts)} conflicts, ${ds.accident_probability == null ? "unreported" : `${ds.accident_probability}%`} peak risk`}) alongside ${runs.length} real video audit${runs.length === 1 ? "" : "s"}. Click any card or table row to inspect it in Overview.`)
    : "";

  const stacked = hasLevels ? chartPanel({
    title: "Conflicts per analyzed video by risk level",
    find: `${worst(per)} shows the highest count of high-risk events (${fmtInt(Math.max(...per.map((p) => p.high)))}).`,
    height: 310,
    option: stackedRisk(names, [
      { name: "High risk", data: per.map((p) => p.high), color: C.high },
      { name: "Medium risk", data: per.map((p) => p.medium), color: C.medium, top: true },
    ], { yName: "events", left: 20 }),
  }) : chartPanel({
    title: "Conflicts per analyzed video",
    find: "The split by risk level is not reported in the analysis list.",
    height: 310,
    option: barList(names, per.map((p) => p.events)),
  });

  const shareChart = hasLevels ? chartPanel({
    title: "Share of events that are high risk",
    find: share.length ? `Highest share in ${share[0].name}.` : "",
    height: 310,
    option: barList(share.map((s) => s.name), share.map((s) => s.share), { suffix: "%" }),
  }) : null;

  const rowsHtml = runs
    .map(
      (r) => `<tr class="row-click" data-jid="${esc(r.job_id || "")}" title="Load ${esc(r.name)} into Studio Overview">
        <td class="strong">${esc(r.name)}</td>
        <td>${esc(r.rating || "AUDIT")}</td>
        <td class="num">${r.vehicles == null ? "—" : fmtInt(r.vehicles)}</td>
        <td class="num">${esc(r.duration_s)} s</td>
        <td class="num">${r.rating === "NOT EVALUATED" ? "not evaluated" : fmtInt(r.events)}</td>
        <td class="num">${r.high == null ? "—" : fmtInt(r.high)}</td>
        <td class="num">${r.medium == null ? "—" : fmtInt(r.medium)}</td>
        <td class="num">${r.peak_risk == null ? "—" : Math.round(r.peak_risk) + "%"}</td>
      </tr>`
    )
    .join("");

  const table = `<section class="panel pad-lg">
      ${sectionHead("Analyzed Real Video Audits", `${runs.length} analyzed clip${runs.length === 1 ? "" : "s"}. Click or press Enter on any row to load that video into Studio Overview.`)}
      <div class="table-wrap"><table class="data" aria-label="Analyzed real video audits">
        <thead><tr>
          <th>Video Clip</th><th>Rating</th><th class="num">Road Users</th><th class="num">Duration</th>
          <th class="num">Conflicts</th><th class="num">High Risk</th>
          <th class="num">Medium Risk</th><th class="num">Peak Risk</th>
        </tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table></div>
    </section>`;

  const shareDisclosure = shareChart
    ? disclosurePanel({
        id: "compare-share-disclosure",
        title: "High-Risk Share Breakdown",
        subtitle: "Percentage of flagged events in each video classified as high risk.",
        badge: share.length ? `Top: ${share[0].name} (${share[0].share}%)` : "Breakdown",
        open: false,
        bodyHtml: shareChart.html,
      })
    : "";

  root.innerHTML =
    pageHead("Video Audit Compare", "Side-by-side surrogate safety comparison across real analyzed traffic videos.") +
    (loadFailed ? `<p class="caption" role="status">Could not load the analysis list; showing the current clip only.</p>` : "") +
    activeBanner +
    kpis(kpiItems, 0) +
    stacked.html +
    table +
    shareDisclosure;

  stacked.mount(root, render);
  if (shareChart) bindDisclosureCharts(root, [shareChart], render);

  const tbl = root.querySelector("table.data");
  enhanceTable(tbl);

  tbl?.querySelectorAll("tbody tr[data-jid]").forEach((tr) => {
    tr.addEventListener("click", async () => {
      const jid = tr.dataset.jid;
      if (!jid) return;
      try {
        await loadVideoIntoStudio(jid);
        location.hash = "#/overview";
      } catch (err) {
        showToast(err?.message || "Could not load selected video audit.", "error");
      }
    });
  });

  const cards = root.querySelectorAll(".kpis .kpi");
  per.slice(0, 4).forEach((p, i) => {
    const card = cards[i];
    if (!card || !p.job_id) return;
    card.classList.add("clickable");
    card.setAttribute("role", "button");
    card.tabIndex = 0;
    card.title = `Open ${p.name} in Overview`;
    const go = async () => {
      try {
        await loadVideoIntoStudio(p.job_id);
        location.hash = "#/overview";
      } catch (err) {
        showToast(err?.message || "Could not load selected video audit.", "error");
      }
    };
    card.addEventListener("click", go);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
    });
  });
}

function worst(per) {
  return per.reduce((a, b) => (b.high > a.high ? b : a), per[0]).name;
}
