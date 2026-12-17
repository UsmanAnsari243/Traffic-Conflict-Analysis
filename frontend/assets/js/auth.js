// Access token support for servers started with TCA_API_TOKEN.
// The token is kept in sessionStorage and only ever sent in the Authorization header: never in a URL or a log.
// Images, videos and new windows cannot send headers, so with a token their content is fetched and shown from
// a local blob: URL. Without a token everything loads directly, as before.

const KEY = "tca_token";
const PROTECTED = /^\/(api|outputs|data)\//;
const plainFetch = window.fetch.bind(window);

export const token = () => sessionStorage.getItem(KEY) || "";

function needsToken(url) {
  const target = new URL(url, location.href);
  return target.origin === location.origin && target.protocol.startsWith("http") && PROTECTED.test(target.pathname);
}

window.fetch = async (input, init = {}) => {
  const url = input instanceof Request ? input.url : String(input);
  if (!needsToken(url)) return plainFetch(input, init);
  if (token()) {
    const headers = new Headers(init.headers || (input instanceof Request ? input.headers : undefined));
    headers.set("Authorization", `Bearer ${token()}`);
    init = { ...init, headers };
  }
  const response = await plainFetch(input, init);
  if (response.status === 401) askForToken(token() ? "The access token is no longer accepted." : "");
  return response;
};

function askForToken(message) {
  if (document.getElementById("token-dialog")) return;
  const dialog = document.createElement("dialog");
  dialog.id = "token-dialog";
  dialog.setAttribute("aria-labelledby", "token-title");
  dialog.style.cssText = "max-width:360px;width:90%;padding:24px;border:1px solid #888;border-radius:12px";
  dialog.innerHTML = `
    <form id="token-form">
      <h2 id="token-title" style="margin:0 0 8px;font-size:18px">Access token required</h2>
      <p style="margin:0 0 12px;font-size:13px">This server was started with an access token (TCA_API_TOKEN).</p>
      <label for="token-input" style="display:block;font-size:13px;margin-bottom:4px">Access token</label>
      <input id="token-input" type="password" autocomplete="off" required class="live-input" style="width:100%">
      <p id="token-error" role="alert" style="margin:8px 0;font-size:13px;color:#b3261e;min-height:1em"></p>
      <button type="submit" class="btn btn-primary">Continue</button>
    </form>`;
  document.body.appendChild(dialog);
  const error = dialog.querySelector("#token-error");
  error.textContent = message;
  dialog.querySelector("#token-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const candidate = dialog.querySelector("#token-input").value.trim();
    error.textContent = "";
    try {
      const check = await plainFetch("/api/jobs", { headers: { Authorization: `Bearer ${candidate}` } });
      if (check.status === 401) {
        error.textContent = "That access token was not accepted.";
        return;
      }
      sessionStorage.setItem(KEY, candidate);
      location.reload();
    } catch {
      error.textContent = "The server could not be reached.";
    }
  });
  dialog.showModal();
}

/** A URL an element can use for this resource. */
export async function mediaUrl(url) {
  if (!token() || !needsToken(url)) return url;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load the file (${response.status})`);
  return URL.createObjectURL(await response.blob());
}

/** Open a report export; with a token it is downloaded instead. */
export async function openExport(url, filename) {
  if (!token()) {
    window.open(url, "_blank");
    return;
  }
  const link = document.createElement("a");
  link.href = await mediaUrl(url);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

const marker = (bytes, second, from) => {
  for (let i = bytes.indexOf(0xff, from); i >= 0; i = bytes.indexOf(0xff, i + 1)) {
    if (bytes[i + 1] === second) return i;
  }
  return -1;
};

/** Show an MJPEG stream in an <img>. Returns a function that stops it. */
export function showStream(img, url) {
  if (!token()) {
    img.src = url;
    return () => {};
  }
  const control = new AbortController();
  let shown = "";
  (async () => {
    try {
      const response = await fetch(url, { signal: control.signal });
      if (!response.ok) throw new Error(String(response.status));
      const reader = response.body.getReader();
      let pending = new Uint8Array(0);
      for (;;) {
        const { done, value } = await reader.read();
        if (done || !img.isConnected) break;
        const joined = new Uint8Array(pending.length + value.length);
        joined.set(pending);
        joined.set(value, pending.length);
        pending = joined;
        // each part is one JPEG, delimited by its start (FFD8) and end (FFD9) markers
        let start = marker(pending, 0xd8, 0);
        let end = start < 0 ? -1 : marker(pending, 0xd9, start + 2);
        while (end >= 0) {
          const next = URL.createObjectURL(new Blob([pending.slice(start, end + 2)], { type: "image/jpeg" }));
          img.src = next;
          if (shown) URL.revokeObjectURL(shown);
          shown = next;
          pending = pending.slice(end + 2);
          start = marker(pending, 0xd8, 0);
          end = start < 0 ? -1 : marker(pending, 0xd9, start + 2);
        }
      }
      reader.cancel().catch(() => {});
    } catch { /* reported below unless we stopped it ourselves */ }
    if (!control.signal.aborted && img.isConnected) img.onerror?.(new Event("error"));
  })();
  return () => {
    control.abort();
    if (shown) URL.revokeObjectURL(shown);
  };
}
