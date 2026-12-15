// "Open from disk…": browse folders on this machine (served by the app, since a browser
// page can't see real file paths) and open any model folder or weight file.

import { api } from "./compare.js";

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const fmtSize = (b) => (b == null ? "" : b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(0)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const RECENT_KEY = "modelviz.recentLocations";
const recent = () => { try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); } catch { return []; } };

export class FileBrowser {
  /** onOpen(path) is called with the chosen folder / file. */
  constructor(onOpen) {
    this.onOpen = onOpen;
    this.pathInput = el("input", { class: "tune-input wide", spellcheck: "false", "aria-label": "Folder path" });
    this.pathInput.addEventListener("keydown", (e) => { if (e.key === "Enter") this.go(this.pathInput.value); });
    this.roots = el("div", { class: "fb-roots" });
    this.list = el("div", { class: "fb-list", role: "listbox" });
    this.openHere = el("button", { class: "btn primary small", onclick: () => this.open(this.current.path) }, "Open this folder");
    this.err = el("div");
    this.dialog = el("div", { class: "fb-backdrop", onclick: (e) => { if (e.target === this.dialog) this.close(); } },
      el("div", { class: "fb-dialog", role: "dialog", "aria-label": "Open a model from disk" },
        el("div", { class: "fb-head" }, el("strong", {}, "Open a model from disk"),
          el("button", { class: "btn small", onclick: () => this.close(), "aria-label": "Close" }, "×")),
        el("div", { class: "note" }, "Folders and files the app can load are marked. Supported: safetensors (+ config.json), PyTorch .bin/.pt, torch.export .pt2, ONNX, GGUF, Orbax (JAX) checkpoints."),
        this.roots,
        el("div", { class: "steer-row" },
          el("button", { class: "btn small", title: "Up one folder", onclick: () => this.current?.parent && this.go(this.current.parent) }, "↑"),
          this.pathInput, el("button", { class: "btn small", onclick: () => this.go(this.pathInput.value) }, "Go")),
        this.err, this.list,
        el("div", { class: "fb-foot" }, this.openHere)));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.dialog.isConnected) this.close(); });
  }

  show(start) {
    document.querySelector(".viz-root").append(this.dialog);
    this.go(start || recent()[0] || "");
  }

  close() { this.dialog.remove(); }

  async go(path) {
    this.err.replaceChildren();
    try {
      const d = await api(`/api/fs/list${path ? `?path=${encodeURIComponent(path)}` : ""}`);
      this.current = d;
      this.pathInput.value = d.path;
      const rec = recent().filter((r) => r !== d.path).slice(0, 4);
      this.roots.replaceChildren(
        ...d.roots.map((r) => el("button", { class: "chip", onclick: () => this.go(r.path) }, r.name)),
        ...(rec.length ? [el("span", { class: "muted" }, "Recent:"), ...rec.map((r) =>
          el("button", { class: "chip", title: r, onclick: () => this.open(r) }, r.split("/").filter(Boolean).slice(-2).join("/")))] : []));
      this.openHere.disabled = !d.loadable;
      this.openHere.textContent = d.loadable ? `Open this folder (${d.loadable})` : "This folder has no model";
      this.list.replaceChildren(...(d.entries.length ? d.entries.map((e) => this.row(e)) : [el("div", { class: "empty" }, "No folders or weight files here")]));
    } catch (e) {
      this.err.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }

  row(e) {
    const r = el("div", { class: "fb-row" + (e.loadable ? " loadable" : ""), role: "option", tabindex: 0 },
      el("span", { class: "fb-icon" }, e.is_dir ? "📁" : "📄"),
      el("span", { class: "fb-name mono" }, e.name),
      e.loadable ? el("span", { class: "fb-kind" }, e.loadable) : null,
      el("span", { class: "fb-size muted num" }, fmtSize(e.size)),
      e.loadable ? el("button", { class: "btn small primary", onclick: (ev) => { ev.stopPropagation(); this.open(e.path); } }, "Open") : null);
    const act = () => (e.is_dir ? this.go(e.path) : e.loadable && this.open(e.path));
    r.addEventListener("dblclick", act);
    r.addEventListener("click", () => { if (e.is_dir) this.go(e.path); });
    r.addEventListener("keydown", (k) => { if (k.key === "Enter") act(); });
    return r;
  }

  open(path) {
    localStorage.setItem(RECENT_KEY, JSON.stringify([path, ...recent().filter((r) => r !== path)].slice(0, 8)));
    this.close();
    this.onOpen(path);
  }
}
