// Use a modelViz-llm server on another machine (e.g. a Colab GPU behind a tunnel) from this page.
// Loaded before app.js: when a remote server is set, every fetch("/api/...") goes to it with its access token,
// so the rest of the UI works unchanged. Set from the GPU chip in the header, or by opening this page with
// ?remote=<url>&token=<token> (the link colab.launch(tunnel=True) prints).

const KEY = "modelviz.remote";

export function getRemote() {
  try { return JSON.parse(localStorage.getItem(KEY) || "null"); } catch { return null; }
}

function setRemote(r) {
  if (r) localStorage.setItem(KEY, JSON.stringify(r));
  else localStorage.removeItem(KEY);
}

// ?remote=…&token=… configures it once, then disappears from the address bar (the token isn't left in history)
const params = new URLSearchParams(location.search);
if (params.get("remote")) {
  setRemote({ url: params.get("remote").replace(/\/+$/, ""), token: params.get("token") || "" });
  params.delete("remote");
  params.delete("token");
  history.replaceState(null, "", location.pathname + (params.toString() ? `?${params}` : ""));
}

const originalFetch = window.fetch.bind(window);
const active = getRemote();
if (active) {
  window.fetch = (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    if (url.startsWith("/api/")) {
      const headers = new Headers(init.headers || (typeof input === "string" ? {} : input.headers));
      if (active.token) headers.set("X-ModelViz-Token", active.token);
      return originalFetch(active.url + url, { ...init, headers });
    }
    return originalFetch(input, init);
  };
}

async function probe(url, token) {
  const r = await originalFetch(`${url}/api/tuning/info`, { headers: token ? { "X-ModelViz-Token": token } : {} });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || `${r.status} ${r.statusText}`);
  return d;
}

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

/** "Run on" dialog: this computer, or a remote modelViz-llm server (URL + token). */
export function showRemoteDialog() {
  const cur = getRemote();
  const url = el("input", { class: "tune-input wide", placeholder: "https://…trycloudflare.com", spellcheck: "false", value: cur?.url || "" });
  const token = el("input", { class: "tune-input wide", placeholder: "access token", spellcheck: "false", type: "password", value: cur?.token || "" });
  const msg = el("div");
  const close = () => box.remove();
  const connect = el("button", { class: "btn primary small", onclick: async () => {
    const u = url.value.trim().replace(/\/+$/, "");
    if (!/^https?:\/\//.test(u)) { msg.replaceChildren(el("div", { class: "status error" }, "Enter the server address (https://…)")); return; }
    connect.disabled = true;
    msg.replaceChildren(el("div", { class: "note" }, "Connecting…"));
    try {
      const info = await probe(u, token.value.trim());
      setRemote({ url: u, token: token.value.trim() });
      msg.replaceChildren(el("div", { class: "note" }, `Connected: ${info.device_name}, ${info.memory_gb} GB. Reloading…`));
      setTimeout(() => location.reload(), 600);
    } catch (e) {
      msg.replaceChildren(el("div", { class: "status error" }, `Couldn't connect: ${e.message}`));
      connect.disabled = false;
    }
  } }, "Test & connect");
  const local = el("button", { class: "btn small", onclick: () => { setRemote(null); location.reload(); } }, "Use this computer");
  const box = el("div", { class: "fb-backdrop", onclick: (e) => { if (e.target === box) close(); } },
    el("div", { class: "fb-dialog", role: "dialog", "aria-label": "Where to run" },
      el("div", { class: "fb-head" }, el("strong", {}, "Where models run"),
        el("button", { class: "btn small", onclick: close, "aria-label": "Close" }, "×")),
      el("div", { class: "note" }, cur
        ? `Now: remote server ${cur.url}. Models, steering, analysis and tuning run there; this page is only the UI.`
        : "Now: this computer. To use a GPU elsewhere (e.g. Colab), start it there with colab.launch(tunnel=True) and paste the address and token it prints."),
      el("div", { class: "section-title" }, "Connect to a remote GPU"),
      el("div", { class: "steer-row" }, el("label", {}, "Server ", url)),
      el("div", { class: "steer-row" }, el("label", {}, "Token ", token)),
      el("div", { class: "steer-row" }, connect, cur ? local : null),
      msg));
  document.querySelector(".viz-root").append(box);
  url.focus();
}
