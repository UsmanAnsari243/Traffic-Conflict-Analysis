// Visual 4-point homography, conflict zone polygon, and virtual tripwire gate calibrator.
import { mediaUrl } from "../auth.js";
import { showToast, askInlineConfirm, setButtonBusy, keyboardPointer } from "./ui.js";

const ROAD_CORNER_STEPS = ["1 Top-Left", "2 Top-Right", "3 Bottom-Right", "4 Bottom-Left"];
const ROAD_CORNER_TAGS = ["1 TL", "2 TR", "3 BR", "4 BL"];

export function createCalibratorController({ root, getLastUploadMeta, onRerunJob }) {
  const calibState = {
    img: null,
    naturalW: 1280,
    naturalH: 720,
    roadPts: [],
    zonePts: [],
    tripwiresPx: [],
    pendingTripwirePt: null,
    hoverPt: null,
    gridLines: [],
    reprojErrorM: null,
    tool: "road", // "road" | "zone" | "tripwire"
  };

  const calibDetails = root.querySelector("#calib-details");
  const calibBadge = root.querySelector("#calib-summary-badge");
  const calibVideoFile = root.querySelector("#calib-video-file");
  const calibFile = root.querySelector("#calib-file");
  const calibUndoBtn = root.querySelector("#calib-undo-btn");
  const calibClear = root.querySelector("#calib-clear");
  const calibJson = root.querySelector("#calib-json");
  const calibStatus = root.querySelector("#calib-status");
  const calibVisualGrid = root.querySelector("#calib-visual-grid");
  const calibCanvas = root.querySelector("#calib-canvas");
  if (calibCanvas) keyboardPointer(calibCanvas);
  const calibToolSeg = root.querySelector("#calib-tool-seg");
  const calibGuidance = root.querySelector("#calib-guidance");
  const calibWidth = root.querySelector("#calib-width");
  const calibLength = root.querySelector("#calib-length");
  const calibSpeedLimit = root.querySelector("#calib-speed-limit");
  const calibReadout = root.querySelector("#calib-pts-readout");
  const calibReprojReadout = root.querySelector("#calib-reproj-readout");
  const calibApplyBtn = root.querySelector("#calib-apply-btn");
  const calibRerunBtn = root.querySelector("#calib-rerun-btn");

  function syncSummaryBadge() {
    if (!calibBadge) return;
    const hasJson = Boolean(calibJson?.value?.trim());
    const gates = calibState.tripwiresPx.length;
    const road = calibState.roadPts.length;
    if (road === 4 || hasJson) {
      calibBadge.textContent = gates ? `Custom H · ${gates} gate${gates === 1 ? "" : "s"}` : "Custom H ready";
    } else if (road > 0 || calibState.zonePts.length > 0 || gates > 0) {
      calibBadge.textContent = `${road}/4 corners · ${gates} gate${gates === 1 ? "" : "s"}`;
    } else {
      calibBadge.textContent = "Optional · Auto perspective";
    }
  }

  function updateCalibReadout() {
    if (calibReadout) {
      if (calibState.tool === "road") {
        const stepIdx = calibState.roadPts.length;
        const stepLabel = stepIdx < 4
          ? `Next corner: ${ROAD_CORNER_STEPS[stepIdx]} (${stepIdx}/4)`
          : "4/4 Road corners placed";
        calibReadout.textContent = `${stepLabel} | Zone: ${calibState.zonePts.length} pts | Gates: ${calibState.tripwiresPx.length}`;
      } else if (calibState.tool === "zone") {
        calibReadout.textContent = `Zone polygon: ${calibState.zonePts.length} vertices (need >= 3) | Road: ${calibState.roadPts.length}/4 | Gates: ${calibState.tripwiresPx.length}`;
      } else {
        const nextGate = `Gate ${calibState.tripwiresPx.length + 1}`;
        const prompt = calibState.pendingTripwirePt
          ? `Click ${nextGate} end point (p2)`
          : `Click ${nextGate} start point (p1)`;
        calibReadout.textContent = `${prompt} | Saved gates: ${calibState.tripwiresPx.length} | Road: ${calibState.roadPts.length}/4`;
      }
    }

    if (calibReprojReadout) {
      if (calibState.reprojErrorM != null) {
        calibReprojReadout.style.display = "block";
        calibReprojReadout.textContent = `Homography H reprojection error: ${Number(calibState.reprojErrorM).toFixed(2)} m`;
      } else {
        calibReprojReadout.style.display = "none";
      }
    }
    syncSummaryBadge();
  }

  function drawCalibCanvas() {
    if (!calibCanvas || !calibState.img) return;
    const ctx = calibCanvas.getContext("2d");
    const cw = calibCanvas.width;
    const ch = calibCanvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(calibState.img, 0, 0, cw, ch);

    const sx = cw / Math.max(calibState.naturalW, 1);
    const sy = ch / Math.max(calibState.naturalH, 1);

    // 1. Projected perspective ground-plane grid lines from solved H
    if (calibState.gridLines.length) {
      ctx.save();
      ctx.strokeStyle = "rgba(217, 107, 24, 0.58)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 5]);
      calibState.gridLines.forEach((seg) => {
        let pts = null;
        if (Array.isArray(seg) && seg.length >= 2 && Array.isArray(seg[0])) {
          pts = seg;
        } else if (seg && Array.isArray(seg.p1) && Array.isArray(seg.p2)) {
          pts = [seg.p1, seg.p2];
        } else if (seg && seg.x1 != null && seg.y1 != null && seg.x2 != null && seg.y2 != null) {
          pts = [[seg.x1, seg.y1], [seg.x2, seg.y2]];
        }
        if (!pts || pts.length < 2) return;
        ctx.beginPath();
        pts.forEach(([x, y], idx) => {
          if (idx === 0) ctx.moveTo(x * sx, y * sy);
          else ctx.lineTo(x * sx, y * sy);
        });
        ctx.stroke();
      });
      ctx.restore();
    }

    // 2. Zone polygon
    if (calibState.zonePts.length) {
      ctx.save();
      ctx.beginPath();
      calibState.zonePts.forEach(([x, y], idx) => {
        if (idx === 0) ctx.moveTo(x * sx, y * sy);
        else ctx.lineTo(x * sx, y * sy);
      });
      if (calibState.zonePts.length >= 3) ctx.closePath();
      ctx.fillStyle = "rgba(200, 40, 45, 0.16)";
      ctx.strokeStyle = "#C8282D";
      ctx.lineWidth = 2;
      if (calibState.zonePts.length >= 3) ctx.fill();
      ctx.stroke();
      calibState.zonePts.forEach(([x, y], idx) => {
        ctx.fillStyle = "#C8282D";
        ctx.beginPath();
        ctx.arc(x * sx, y * sy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 10px Montserrat, sans-serif";
        ctx.fillText(`Z${idx + 1}`, x * sx + 7, y * sy - 4);
      });
      ctx.restore();
    }

    // 3. 4-point road calibration quad
    if (calibState.roadPts.length) {
      ctx.save();
      ctx.beginPath();
      calibState.roadPts.forEach(([x, y], idx) => {
        if (idx === 0) ctx.moveTo(x * sx, y * sy);
        else ctx.lineTo(x * sx, y * sy);
      });
      if (calibState.roadPts.length === 4) ctx.closePath();
      ctx.fillStyle = "rgba(217, 107, 24, 0.18)";
      ctx.strokeStyle = "#D96B18";
      ctx.lineWidth = 2.5;
      if (calibState.roadPts.length === 4) ctx.fill();
      ctx.stroke();
      calibState.roadPts.forEach(([x, y], idx) => {
        const px = x * sx;
        const py = y * sy;
        ctx.fillStyle = "#D96B18";
        ctx.beginPath();
        ctx.arc(px, py, 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "700 10.5px Montserrat, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(idx + 1), px, py + 3.5);
        ctx.font = "700 10px Montserrat, sans-serif";
        ctx.fillText(ROAD_CORNER_TAGS[idx] || String(idx + 1), px, py - 11);
      });
      ctx.restore();
    }

    // 4. Completed Tripwire Gates
    calibState.tripwiresPx.forEach((tw, idx) => {
      const [x1, y1] = tw.p1;
      const [x2, y2] = tw.p2;
      const ax = x1 * sx;
      const ay = y1 * sy;
      const bx = x2 * sx;
      const by = y2 * sy;
      ctx.save();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 4.5;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();

      ctx.strokeStyle = "#1F7A3E";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();

      [[ax, ay], [bx, by]].forEach(([px, py]) => {
        ctx.fillStyle = "#1F7A3E";
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });

      const mx = 0.5 * (ax + bx);
      const my = 0.5 * (ay + by);
      const label = tw.name || `Gate ${idx + 1}`;
      ctx.font = "700 10.5px Montserrat, sans-serif";
      const twW = ctx.measureText(label).width + 12;
      ctx.fillStyle = "#1F7A3E";
      ctx.beginPath();
      ctx.roundRect(mx - twW / 2, my - 19, twW, 17, 6);
      ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.textAlign = "center";
      ctx.fillText(label, mx, my - 7);
      ctx.restore();
    });

    // 5. Pending Tripwire Gate start point & hover preview
    if (calibState.pendingTripwirePt) {
      const [x1, y1] = calibState.pendingTripwirePt;
      const ax = x1 * sx;
      const ay = y1 * sy;
      ctx.save();
      if (calibState.hoverPt) {
        ctx.strokeStyle = "#1F7A3E";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(calibState.hoverPt[0] * sx, calibState.hoverPt[1] * sy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = "#1F7A3E";
      ctx.beginPath();
      ctx.arc(ax, ay, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "700 10px Montserrat, sans-serif";
      ctx.fillText(`G${calibState.tripwiresPx.length + 1} p1`, ax + 8, ay - 5);
      ctx.restore();
    }

    updateCalibReadout();
  }

  function updateCalibTool(toolName) {
    calibState.tool = toolName;
    if (toolName !== "tripwire") calibState.pendingTripwirePt = null;
    calibToolSeg?.querySelectorAll("button").forEach((el) => {
      const on = el.dataset.tool === toolName;
      el.classList.toggle("on", on);
      el.setAttribute("aria-pressed", String(on));
    });
    if (calibGuidance) {
      if (toolName === "road") {
        calibGuidance.innerHTML = "Order: <b>1 Top-Left &rarr; 2 Top-Right &rarr; 3 Bottom-Right &rarr; 4 Bottom-Left</b> clockwise on road surface.";
      } else if (toolName === "zone") {
        calibGuidance.innerHTML = "Click <b>3+ vertices</b> around the intersection box or crosswalk polygon to map <code>zone_world</code>.";
      } else {
        calibGuidance.innerHTML = "Click <b>start (p1) &amp; end (p2)</b> pairs across approach lanes to place counting gates (<code>Gate 1</code>, <code>Gate 2</code>, ...).";
      }
    }
    updateCalibReadout();
    if (calibState.img) drawCalibCanvas();
  }

  function loadVideoFrameForCalib(srcUrl, seekTime = 1.0) {
    if (!srcUrl) return;
    const tmpVid = document.createElement("video");
    tmpVid.muted = true;
    tmpVid.playsInline = true;
    tmpVid.preload = "auto";
    mediaUrl(srcUrl).then((url) => { tmpVid.src = url; })
      .catch(() => showToast("Could not load the video frame.", "error"));
    tmpVid.onloadeddata = () => {
      tmpVid.currentTime = Math.min(seekTime, Math.max((tmpVid.duration || 2) * 0.25, 0));
    };
    tmpVid.onseeked = () => {
      const w = tmpVid.videoWidth || 1280;
      const h = tmpVid.videoHeight || 720;
      const snap = document.createElement("canvas");
      snap.width = 640;
      snap.height = Math.max(200, Math.round(640 * (h / Math.max(w, 1))));
      snap.getContext("2d").drawImage(tmpVid, 0, 0, snap.width, snap.height);
      const img = new Image();
      img.onload = () => {
        calibState.img = img;
        calibState.naturalW = w;
        calibState.naturalH = h;
        if (calibCanvas) {
          calibCanvas.width = snap.width;
          calibCanvas.height = snap.height;
        }
        if (calibVisualGrid) calibVisualGrid.style.display = "grid";
        drawCalibCanvas();
      };
      img.src = snap.toDataURL("image/jpeg", 0.9);
      if (srcUrl.startsWith("blob:")) URL.revokeObjectURL(srcUrl);
    };
  }

  calibVideoFile?.addEventListener("change", () => {
    const f = calibVideoFile.files?.[0];
    if (!f) return;
    calibState.roadPts = [];
    calibState.zonePts = [];
    calibState.tripwiresPx = [];
    calibState.pendingTripwirePt = null;
    calibState.gridLines = [];
    calibState.reprojErrorM = null;
    loadVideoFrameForCalib(URL.createObjectURL(f), 1.5);
    if (calibDetails) calibDetails.open = true;
  });

  calibToolSeg?.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tool]");
    if (!b) return;
    updateCalibTool(b.dataset.tool);
  });

  function canvasEventToNaturalPt(e) {
    const rect = calibCanvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (calibState.naturalW / Math.max(rect.width, 1));
    const cy = (e.clientY - rect.top) * (calibState.naturalH / Math.max(rect.height, 1));
    return [Math.round(cx), Math.round(cy)];
  }

  calibCanvas?.addEventListener("mousemove", (e) => {
    if (calibState.tool !== "tripwire" || !calibState.pendingTripwirePt) return;
    calibState.hoverPt = canvasEventToNaturalPt(e);
    drawCalibCanvas();
  });

  calibCanvas?.addEventListener("mouseleave", () => {
    if (calibState.hoverPt) {
      calibState.hoverPt = null;
      if (calibState.img) drawCalibCanvas();
    }
  });

  calibCanvas?.addEventListener("click", (e) => {
    const pt = canvasEventToNaturalPt(e);
    if (calibState.tool === "road") {
      if (calibState.roadPts.length >= 4) {
        calibState.roadPts = [];
        calibState.gridLines = [];
        calibState.reprojErrorM = null;
      }
      calibState.roadPts.push(pt);
    } else if (calibState.tool === "zone") {
      calibState.zonePts.push(pt);
    } else if (calibState.tool === "tripwire") {
      if (!calibState.pendingTripwirePt) {
        calibState.pendingTripwirePt = pt;
      } else {
        const idx = calibState.tripwiresPx.length + 1;
        calibState.tripwiresPx.push({
          name: `Gate ${idx}`,
          p1: calibState.pendingTripwirePt,
          p2: pt,
        });
        calibState.pendingTripwirePt = null;
        calibState.hoverPt = null;
      }
    }
    drawCalibCanvas();
  });

  calibUndoBtn?.addEventListener("click", () => {
    if (calibState.tool === "road") {
      calibState.roadPts.pop();
      calibState.gridLines = [];
      calibState.reprojErrorM = null;
    } else if (calibState.tool === "zone") {
      calibState.zonePts.pop();
    } else if (calibState.tool === "tripwire") {
      if (calibState.pendingTripwirePt) calibState.pendingTripwirePt = null;
      else calibState.tripwiresPx.pop();
    }
    if (calibState.img) drawCalibCanvas();
    else updateCalibReadout();
  });

  async function buildCalibPayloadFromVisual() {
    if (calibState.roadPts.length < 4) {
      if (calibStatus) calibStatus.textContent = "Select 4 clockwise ground road corners first (1 TL -> 2 TR -> 3 BR -> 4 BL).";
      return null;
    }
    const W = Math.max(1, parseFloat(calibWidth?.value) || 7.0);
    const L = Math.max(1, parseFloat(calibLength?.value) || 20.0);
    const reqBody = {
      pixel_pts: calibState.roadPts.slice(0, 4),
      world_pts: [[0, L], [W, L], [W, 0], [0, 0]],
      zone_pts: calibState.zonePts,
      tripwires_px: calibState.tripwiresPx,
      img_w: calibState.naturalW,
      img_h: calibState.naturalH,
    };

    if (calibApplyBtn) {
      calibApplyBtn.disabled = true;
      calibApplyBtn.textContent = "Solving Homography...";
    }

    let result = null;
    try {
      const resp = await fetch("/api/calibrate-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      result = await resp.json();
    } catch (err) {
      if (calibStatus) calibStatus.textContent = `Calibration API error (${err.message}). Start api_server.py to solve homography.`;
      return null;
    } finally {
      if (calibApplyBtn) {
        calibApplyBtn.disabled = false;
        calibApplyBtn.textContent = "Build Calibration JSON";
      }
    }

    const payload = {
      pixel_pts: result.pixel_pts || reqBody.pixel_pts,
      world_pts: result.world_pts || reqBody.world_pts,
    };
    if (Array.isArray(result.zone_world) && result.zone_world.length >= 3) {
      payload.zone_world = result.zone_world;
    }
    if (Array.isArray(result.tripwires) && result.tripwires.length) {
      payload.tripwires = result.tripwires;
    }

    calibState.gridLines = Array.isArray(result.grid_lines) ? result.grid_lines : [];
    const rawErr = result.reprojection_error_m ?? result.reproj_error_m ?? result.error_m ?? null;
    calibState.reprojErrorM = rawErr != null && Number.isFinite(Number(rawErr)) ? Number(rawErr) : null;

    if (calibJson) calibJson.value = JSON.stringify(payload);
    if (calibState.img) drawCalibCanvas();
    else updateCalibReadout();

    const errStr = calibState.reprojErrorM != null ? `, error ${calibState.reprojErrorM.toFixed(2)} m` : "";
    const gateStr = payload.tripwires?.length ? `, ${payload.tripwires.length} gate(s)` : "";
    const zoneStr = payload.zone_world ? ", zone mapped" : "";
    if (calibStatus) calibStatus.textContent = `Homography H built (${W} m x ${L} m${errStr}${zoneStr}${gateStr})`;
    syncSummaryBadge();
    return payload;
  }

  calibApplyBtn?.addEventListener("click", async () => {
    setButtonBusy(calibApplyBtn, true, "Building…");
    try {
      const built = await buildCalibPayloadFromVisual();
      if (built) {
        showToast("Homography calibration JSON updated.", "good");
        if (getLastUploadMeta?.() && calibRerunBtn) {
          calibRerunBtn.style.display = "inline-flex";
        }
      }
    } finally {
      setButtonBusy(calibApplyBtn, false);
    }
  });

  calibRerunBtn?.addEventListener("click", async () => {
    const meta = getLastUploadMeta?.();
    if (!meta) return;
    let built = null;
    if (calibState.roadPts.length === 4) {
      built = await buildCalibPayloadFromVisual();
    } else if (calibJson?.value.trim()) {
      try { built = JSON.parse(calibJson.value); } catch { built = null; }
    }
    if (!built) {
      showToast("Provide 4 valid road corners or valid calibration JSON before re-analyzing.", "warn");
      return;
    }
    setButtonBusy(calibRerunBtn, true, "Queueing…");
    try {
      await onRerunJob?.(meta.job_id, meta.filename, built);
    } finally {
      setButtonBusy(calibRerunBtn, false);
    }
  });

  calibFile?.addEventListener("change", async () => {
    if (!calibFile.files.length) return;
    const text = await calibFile.files[0].text();
    try {
      JSON.parse(text);
      if (calibJson) calibJson.value = text;
      if (calibStatus) calibStatus.textContent = `Loaded ${calibFile.files[0].name}`;
      syncSummaryBadge();
      showToast(`Loaded calibration JSON (${calibFile.files[0].name}).`, "good");
    } catch {
      if (calibStatus) calibStatus.textContent = `Invalid JSON syntax in ${calibFile.files[0].name}`;
      showToast("Selected calibration file is not valid JSON.", "error");
      calibFile.value = "";
    }
  });

  calibJson?.addEventListener("input", syncSummaryBadge);

  calibClear?.addEventListener("click", () => {
    askInlineConfirm(calibClear, {
      confirmLabel: "Confirm Clear",
      onConfirm: () => {
        if (calibJson) calibJson.value = "";
        calibState.roadPts = [];
        calibState.zonePts = [];
        calibState.tripwiresPx = [];
        calibState.pendingTripwirePt = null;
        calibState.hoverPt = null;
        calibState.gridLines = [];
        calibState.reprojErrorM = null;
        if (calibFile) calibFile.value = "";
        if (calibState.img) drawCalibCanvas();
        else updateCalibReadout();
        if (calibStatus) calibStatus.textContent = "Automatic perspective & class-width auto-scaling enabled";
        showToast("Cleared manual calibration points.", "info");
      },
    });
  });

  syncSummaryBadge();

  return {
    calibState,
    buildCalibPayloadFromVisual,
    getSpeedLimitKmh: () => Math.max(10, parseFloat(calibSpeedLimit?.value) || 50),
    getJsonCalibrationText: () => calibJson?.value?.trim() || "",
    openCalibFromReport(targetTool = "road", videoUrl = "", seekTime = 1.0) {
      if (calibDetails) calibDetails.open = true;
      updateCalibTool(targetTool);
      if (!calibState.img && videoUrl) {
        loadVideoFrameForCalib(videoUrl, Math.max(0.5, seekTime));
      }
      calibDetails?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    },
  };
}
