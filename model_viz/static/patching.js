// Activation patching / causal tracing view (inside the Activations tab).
// Which layers, sub-layers (attention / MLP) and heads carry a behaviour: the corrupted run is repeated
// with one piece of the clean run's activations copied in, and the cell shows how much of the clean
// answer that restores (1 = all of it, 0 = nothing, negative = it pushes the other way).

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
const show = (t) => (t === "" ? "∅" : t.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥"));
const pct = (v) => (Math.abs(v) < 0.005 ? "0%" : `${v > 0 ? "" : "−"}${Math.abs(v * 100).toFixed(0)}%`);

// Diverging scale (reference palette): blue = restores the clean answer, red = pushes away, gray midpoint = no effect.
const POLES = { light: { mid: "#f0efec", pos: "#1c5cab", neg: "#e34948" }, dark: { mid: "#383835", pos: "#3987e5", neg: "#e66767" } };
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function diverging(v, dark) {
  const p = POLES[dark ? "dark" : "light"];
  const t = Math.min(1, Math.abs(v));
  const a = hex(p.mid), b = hex(v >= 0 ? p.pos : p.neg);
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, d);
  return d;
}

export class PatchingView {
  /** ctx: { source, isDark(), tip:{show,place,hide}, isLoaded() } */
  constructor(box, ctx) {
    this.ctx = ctx;
    const inp = (value, ph) => { const i = el("input", { class: "tune-input wide", spellcheck: "false", placeholder: ph }); i.value = value; return i; };
    this.clean = inp("The Eiffel Tower is located in the city of", "clean prompt");
    this.answer = inp("Paris", "answer");
    this.corrupted = inp("The Colosseum is located in the city of", "corrupted prompt (same number of tokens)");
    this.wrong = inp("Rome", "its answer (optional)");
    this.subject = inp("", "or: subject to corrupt with noise, e.g. Eiffel Tower");
    this.mode = el("select", { class: "btn small" },
      el("option", { value: "residual" }, "residual stream (layer × token)"),
      el("option", { value: "sublayers" }, "attention vs MLP output (layer × token)"),
      el("option", { value: "heads" }, "attention heads (layer × head)"));
    this.runBtn = el("button", { class: "btn primary", onclick: () => this.run() }, "Run patching");
    this.out = el("div", { style: "display:flex;flex-direction:column;gap:14px" });
    this.form = el("div", { class: "patch-form" },
      el("label", {}, "Clean prompt", this.clean), el("label", {}, "Answer", this.answer),
      el("label", {}, "Corrupted prompt", this.corrupted), el("label", {}, "Its answer", this.wrong),
      el("label", { class: "span2" }, "Causal tracing instead (no corrupted prompt): noise on", this.subject));
    box.replaceChildren(
      el("h3", {}, "Activation patching: which layers and heads cause the answer"),
      el("p", { class: "sub" }, "Runs the corrupted input again many times, each time copying in one piece of the clean run, and measures how much of the clean answer comes back. 100% = that piece alone restores it. Leave the corrupted prompt empty and name a subject to corrupt it with noise instead (causal tracing). Uses the loaded model, including weight edits."),
      this.form,
      el("div", { class: "steer-row" }, el("label", {}, "Patch ", this.mode), this.runBtn),
      this.out);
  }

  state() {
    return { clean: this.clean.value, answer: this.answer.value, corrupted: this.corrupted.value, wrong: this.wrong.value,
             subject: this.subject.value, mode: this.mode.value };
  }

  setState(s) {
    for (const k of ["clean", "answer", "corrupted", "wrong", "subject"]) if (s[k] !== undefined) this[k].value = s[k];
    if (s.mode) this.mode.value = s.mode;
  }

  async run() {
    if (!this.ctx.isLoaded()) {
      this.out.replaceChildren(el("div", { class: "status error" }, "Load the weights first (button above)."));
      return;
    }
    this.runBtn.disabled = true;
    this.out.replaceChildren(el("div", { class: "note" }, "Patching… (one batched forward pass per layer)"));
    try {
      const s = this.state();
      this.res = await post("/api/patch", { source: this.ctx.source, ...s, corrupted: s.subject && !s.corrupted ? null : s.corrupted });
      this.render();
    } catch (e) {
      this.out.replaceChildren(el("div", { class: "status error" }, e.message));
    } finally {
      this.runBtn.disabled = false;
    }
  }

  render() {
    const r = this.res;
    const metric = r.metric === "probability"
      ? `P("${show(r.answer)}"): clean ${(r.clean * 100).toFixed(1)}%, corrupted ${(r.corrupted * 100).toFixed(1)}%`
      : `logit("${show(r.answer)}") − logit("${show(r.wrong)}"): clean ${r.clean.toFixed(2)}, corrupted ${r.corrupted.toFixed(2)}`;
    const titles = { residual: "Residual stream after each block", attention: "Attention output", mlp: "MLP output", heads: "Attention heads (all tokens)" };
    const maps = Object.entries(r.grids).map(([name, grid]) => this.heatmap(titles[name] || name, grid, name === "heads"));
    // strongest effects, as text (also the accessible table view)
    const cells = [];
    for (const [name, grid] of Object.entries(r.grids)) {
      grid.forEach((row, L) => row.forEach((v, j) => cells.push({ name, L, j, v })));
    }
    cells.sort((a, b) => b.v - a.v);
    const label = (c) => (c.name === "heads" ? `layer ${c.L} · head ${c.j}` : `layer ${c.L} · token "${show(r.tokens[c.j])}"`) +
      (r.grids.attention ? ` · ${c.name}` : "");
    this.out.replaceChildren(
      el("div", { class: "note" }, `${metric}${r.noised_positions?.length ? ` · noise on tokens ${r.noised_positions.map((i) => `"${show(r.tokens[i])}"`).join(" ")}` : ""} · ${r.seconds}s` +
        (r.edits_active ? ` · ${r.edits_active} weight edit(s) active` : "")),
      el("div", { class: "patch-maps" }, ...maps),
      this.legend(),
      el("div", {}, el("div", { class: "section-title" }, "Strongest effects"),
        el("table", { class: "data" }, el("tbody", {}, cells.slice(0, 8).map((c) =>
          el("tr", {}, el("td", {}, label(c)), el("td", { class: "r num" }, pct(c.v))))))));
  }

  heatmap(title, grid, heads) {
    const r = this.res, dark = this.ctx.isDark();
    const L = grid.length, rows = grid[0].length;
    const g = el("div", { class: "patch-grid", style: `grid-template-columns: 96px repeat(${L}, minmax(14px, 1fr))` });
    g.append(el("div", { class: "lens-h" }, heads ? "head ↓ / layer →" : "token ↓ / layer →"));
    for (let l = 0; l < L; l++) g.append(el("div", { class: "lens-h num patch-x" }, l % Math.max(1, Math.ceil(L / 15)) === 0 ? String(l) : ""));
    for (let j = 0; j < rows; j++) {
      const name = heads ? `head ${j}` : show(r.tokens[j]);
      const noised = !heads && r.noised_positions?.includes(j);
      const changed = !heads && r.corrupted_tokens && r.corrupted_tokens[j] !== r.tokens[j];
      g.append(el("div", { class: "lens-h mono" + (noised || changed ? " patch-mark" : ""), title: changed ? `corrupted: "${show(r.corrupted_tokens[j])}"` : null }, name));
      for (let l = 0; l < L; l++) {
        const v = grid[l][j];
        const cell = el("div", { class: "patch-c", style: `background:${diverging(v, dark)}`, tabindex: 0 });
        const tip = (e) => {
          this.ctx.tip.show(`${title} · layer ${l} · ${heads ? `head ${j}` : `token "${name}"`}`,
            [{ value: pct(v), label: "of the clean answer restored" }]);
          if (e) this.ctx.tip.place(e.clientX, e.clientY);
        };
        cell.addEventListener("pointermove", tip);
        cell.addEventListener("focus", () => { tip(); const b = cell.getBoundingClientRect(); this.ctx.tip.place(b.right, b.top); });
        cell.addEventListener("pointerleave", () => this.ctx.tip.hide());
        cell.addEventListener("blur", () => this.ctx.tip.hide());
        g.append(cell);
      }
    }
    return el("div", {}, el("div", { class: "section-title" }, title), el("div", { class: "lens-wrap" }, g));
  }

  legend() {
    const dark = this.ctx.isDark();
    const stops = [-1, -0.5, 0, 0.5, 1].map((v) => diverging(v, dark)).join(",");
    return el("div", { class: "ramp" }, el("span", { class: "num" }, "−100% (pushes away)"),
      el("span", { class: "bar", style: `background:linear-gradient(90deg, ${stops})` }),
      el("span", { class: "num" }, "+100% (restores the answer)"));
  }
}
