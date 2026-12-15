// Small text helpers for the saved-audit list (no DOM, so they can be tested alone).

const MAX_REASON = 120;

/** "Analysis failed", plus the server's stated reason when it gave one. */
export function failedJobLabel(job) {
  const reason = String((job && job.step) || "").replace(/^Error during analysis:\s*/i, "").trim();
  if (!reason) return "Analysis failed";
  const short = reason.length > MAX_REASON ? `${reason.slice(0, MAX_REASON - 1)}\u2026` : reason;
  return `Analysis failed: ${short}`;
}
