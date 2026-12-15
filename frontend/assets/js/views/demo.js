// Project Video view: the silent academic demonstration video (narration is overlaid by the team separately).
// The large MP4 lives in data/showcase/ (gitignored, served with HTTP range support at /data/showcase/).
import { mediaUrl } from "../auth.js";
import { pageHead, callout, esc } from "./ui.js";

const VIDEO_URL = "/data/showcase/tca_demo_web.mp4";
const POSTER_URL = "assets/media/tca_demo_poster.jpg";
const CHAPTERS = [
  { t: 0, label: "Introduction" },
  { t: 30, label: "AI approach, data and methodology" },
  { t: 120, label: "Live demonstration" },
  { t: 270, label: "Results and conclusion" },
];
const fmt = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

export async function renderDemo(root) {
  const seq = root.dataset.renderSeq;
  let available = false;
  try {
    const r = await fetch(VIDEO_URL, { headers: { Range: "bytes=0-0" }, cache: "no-store" });
    available = r.ok;
  } catch {
    available = false;
  }
  if (root.dataset.renderSeq !== seq) return;
  const body = available
    ? `<div class="panel demo-video-panel">
         <div class="demo-frame">
           <video id="demo-video" controls preload="metadata" playsinline poster="${POSTER_URL}"
                  aria-label="Traffic Conflict Analysis project demonstration video, about 5 minutes 45 seconds" width="1920" height="1080"></video>
         </div>
         <div class="demo-chapters" role="group" aria-label="Jump to a section of the video">
           ${CHAPTERS.map((c) => `<button type="button" class="chip-btn" data-seek="${c.t}"><span class="demo-ts">${fmt(c.t)}</span> ${esc(c.label)}</button>`).join("")}
         </div>
       </div>`
    : callout(`The demonstration video is not in this checkout. Render it with <code>cd video &amp;&amp; npm run render</code> and copy the web version to <code>data/showcase/tca_demo_web.mp4</code>.`);
  root.innerHTML = `${pageHead("Project Video", "Silent demonstration of the pipeline, a live run on real footage, one success, two failures and the baseline comparison.")}${body}`;
  const v = root.querySelector("#demo-video");
  if (v) {
    try {
      v.src = await mediaUrl(VIDEO_URL);
    } catch {
      v.src = VIDEO_URL;
    }
    root.querySelectorAll("[data-seek]").forEach((b) =>
      b.addEventListener("click", () => {
        v.currentTime = Number(b.dataset.seek);
        v.focus();
      }),
    );
  }
}
