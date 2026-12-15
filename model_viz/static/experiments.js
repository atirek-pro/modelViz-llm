// "Experiments…": save the current setup (model, steering, weight edits, analysis prompt, patching) with a
// snapshot of its results, reload it later, share it as a .json file, or copy it as Python (model_viz.Model).

import { apiError } from "./steering.js";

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
async function api(url, body, method) {
  const r = await fetch(url, body === undefined ? { method: method || "GET" } : { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, d);
  return d;
}

export class ExperimentsDialog {
  /** ctx: { source(), collect() -> partial experiment, restore(exp, applied) -> Promise, openModel(src) -> Promise } */
  constructor(ctx) {
    this.ctx = ctx;
    this.name = el("input", { class: "tune-input", placeholder: "name", spellcheck: "false" });
    this.note = el("input", { class: "tune-input wide", placeholder: "what this shows (optional)" });
    this.msg = el("div");
    this.list = el("div", { class: "fb-list" });
    this.code = el("div");
    this.file = el("input", { type: "file", accept: ".json,application/json", hidden: true });
    this.file.addEventListener("change", () => this.importFile());
    this.dialog = el("div", { class: "fb-backdrop", onclick: (e) => { if (e.target === this.dialog) this.close(); } },
      el("div", { class: "fb-dialog", role: "dialog", "aria-label": "Experiments" },
        el("div", { class: "fb-head" }, el("strong", {}, "Experiments"),
          el("button", { class: "btn small", onclick: () => this.close(), "aria-label": "Close" }, "×")),
        el("div", { class: "note" }, "An experiment keeps the model (pinned to its exact version), the steering setup, weight edits, the analysis prompt and the patching setup, plus a snapshot of the results. Share the .json file: anyone can load it here or run it from Python."),
        el("div", { class: "steer-row" }, this.name, this.note,
          el("button", { class: "btn primary small", onclick: () => this.save() }, "Save current")),
        el("div", { class: "steer-row" },
          el("button", { class: "btn small", onclick: () => this.file.click() }, "Import .json…"),
          el("button", { class: "btn small", onclick: () => this.showPython(this.current()) }, "Current setup as Python"), this.file),
        this.msg, this.list, this.code));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.dialog.isConnected) this.close(); });
  }

  show() {
    document.querySelector(".viz-root").append(this.dialog);
    this.code.replaceChildren();
    this.refresh();
  }

  close() { this.dialog.remove(); }

  say(text, error = false) { this.msg.replaceChildren(el("div", { class: error ? "status error" : "note" }, text)); }

  current() {
    return { format: "model_viz.experiment", version: 1, name: this.name.value || "current", note: this.note.value,
             created: new Date().toISOString().slice(0, 16).replace("T", " "),
             model: { source: this.ctx.source(), commit: null }, edits: [], ...this.ctx.collect() };
  }

  async refresh() {
    try {
      const { experiments } = await api("/api/experiments");
      this.list.replaceChildren(...(experiments.length ? experiments.map((x) => this.row(x)) : [el("div", { class: "empty" }, "No saved experiments yet")]));
    } catch (e) { this.say(e.message, true); }
  }

  row(x) {
    return el("div", { class: "fb-row exp-row" },
      el("div", { class: "exp-main" }, el("strong", {}, x.name), el("span", { class: "muted mono" }, ` ${x.model}`),
        el("div", { class: "note" }, [x.note, x.parts.join(" · "), x.created].filter(Boolean).join(" — "))),
      el("button", { class: "btn small primary", onclick: () => this.load(x.name) }, "Load"),
      el("button", { class: "btn small", onclick: () => this.download(x.name) }, "Download"),
      el("button", { class: "btn small", onclick: async () => this.showPython(await api(`/api/experiments/${encodeURIComponent(x.name)}`)) }, "Python"),
      el("button", { class: "btn small", title: "Delete", onclick: () => this.remove(x.name) }, "×"));
  }

  async save() {
    if (!this.name.value.trim()) { this.say("Give it a name first.", true); this.name.focus(); return; }
    try {
      const r = await api("/api/experiments", { experiment: this.current(), capture: true });
      this.say(`Saved "${r.name}" (${r.experiment.edits.length} weight edit(s)${r.experiment.model.commit ? `, model commit ${r.experiment.model.commit.slice(0, 10)}` : ""}).`);
      this.refresh();
    } catch (e) { this.say(e.message, true); }
  }

  async load(name, data = null) {
    try {
      const exp = data || await api(`/api/experiments/${encodeURIComponent(name)}`);
      if (exp.model.source !== this.ctx.source()) {
        this.say(`Opening ${exp.model.source}…`);
        await this.ctx.openModel(exp.model.source);
      }
      this.say("Loading the weights and re-applying the experiment… (the first time downloads the model)");
      const applied = await api("/api/experiments/apply", { experiment: exp });
      await this.ctx.restore(exp, applied);
      this.say(`Loaded "${exp.name}".` + (applied.commit_matches ? "" : " Note: the model on the Hub changed since it was saved."));
      this.close();
    } catch (e) { this.say(e.message, true); }
  }

  async download(name) {
    const exp = await api(`/api/experiments/${encodeURIComponent(name)}`);
    const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(exp, null, 1)], { type: "application/json" })), download: `${name}.json` });
    document.body.append(a);
    a.click();
    a.remove();
  }

  async importFile() {
    const f = this.file.files[0];
    this.file.value = "";
    if (!f) return;
    try {
      const exp = JSON.parse(await f.text());
      const r = await api("/api/experiments", { experiment: exp, capture: false });
      this.say(`Imported "${r.name}".`);
      this.refresh();
    } catch (e) { this.say(`Couldn't import: ${e.message}`, true); }
  }

  async remove(name) {
    if (!confirm(`Delete the experiment "${name}"?`)) return;
    await api(`/api/experiments/${encodeURIComponent(name)}`, undefined, "DELETE");
    this.refresh();
  }

  async showPython(exp) {
    try {
      const { code } = await api("/api/experiments/python", { experiment: exp });
      const ta = el("textarea", { class: "steer-text mono", rows: Math.min(18, code.split("\n").length + 1), readonly: true });
      ta.value = code;
      const copy = el("button", { class: "btn small", onclick: async () => { await navigator.clipboard?.writeText(code); copy.textContent = "Copied"; } }, "Copy");
      this.code.replaceChildren(el("div", { class: "section-title" }, "As a Python script (model_viz.Model)"), ta, copy);
    } catch (e) { this.say(e.message, true); }
  }
}
