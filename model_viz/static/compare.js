// Compare tab: diff two models tensor by tensor (Rust core streams the weights).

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
const SVGNS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
const svText = (x, y, t, attrs = {}) => { const e = sv("text", { x, y, ...attrs }); e.textContent = t; return e; };
export async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, d);
  return d;
}
/** Poll a background task, calling onProgress(task) until it finishes. */
export async function runTask(task, onProgress) {
  while (task.status === "running") {
    onProgress(task);
    await new Promise((r) => setTimeout(r, 600));
    task = await api(`/api/ops/tasks/${task.id}`);
  }
  if (task.status !== "completed") throw new Error(task.error || "failed");
  return task;
}
export function progressBar(task) {
  return el("div", {}, el("div", { class: "tune-progress" }, el("span", { style: `width:${Math.round(task.progress * 100)}%` })),
    el("div", { class: "note" }, `${task.message} · ${Math.round(task.progress * 100)}% · ${task.backend === "rust" ? "Rust core" : "numpy"}`));
}
export function modelDatalist(id, recent) {
  return el("datalist", { id }, (recent?.models || []).map((m) => el("option", { value: m.path }, `${m.kind}: ${m.name}`)));
}
const pct = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x >= 0.01 ? x.toFixed(2) : x.toExponential(1)) + "%";

export class CompareView {
  /** ctx: { source, fmtCount, heatmap(hm, opts) -> Element, openModel(path), tip } */
  constructor(container, ctx) {
    this.c = container;
    this.ctx = ctx;
    this.render();
    api("/api/ops/recent").then((r) => { this.recent = r; this.dl.replaceWith(this.dl = modelDatalist("cmp-models", r)); }).catch(() => {});
  }

  render() {
    this.a = el("input", { class: "tune-input wide", value: this.ctx.source, list: "cmp-models", spellcheck: "false" });
    this.b = el("input", { class: "tune-input wide", list: "cmp-models", spellcheck: "false", placeholder: "the other model: a tuned / edited / merged folder, or a Hugging Face repo" });
    this.dl = modelDatalist("cmp-models", null);
    this.btn = el("button", { class: "btn primary", onclick: () => this.compare() }, "Compare");
    this.status = el("div");
    this.out = el("div", { style: "display:flex;flex-direction:column;gap:18px" });
    this.c.replaceChildren(el("div", { class: "steer" },
      el("section", { class: "chart-card" },
        el("h3", {}, "Compare two models"),
        el("p", { class: "sub" }, "Reads both models one tensor at a time and measures how much every weight changed: e.g. a base model vs its tuned, edited or merged version. Models must share an architecture."),
        this.dl,
        el("div", { class: "steer-row" }, el("label", {}, "A (reference)"), this.a),
        el("div", { class: "steer-row" }, el("label", {}, "B (changed)"), this.b),
        el("div", { class: "steer-row" }, this.btn), this.status),
      this.out));
  }

  prefill(a, b) {
    this.a.value = a;
    this.b.value = b;
    this.compare();
  }

  async compare() {
    const a = this.a.value.trim(), b = this.b.value.trim();
    if (!a || !b) return this.status.replaceChildren(el("div", { class: "status error" }, "Enter both models"));
    this.btn.disabled = true;
    try {
      const t = await runTask(await api("/api/ops/diff", { a, b }), (t) => this.status.replaceChildren(progressBar(t)));
      this.result = t.result;
      this.status.replaceChildren(el("div", { class: "note" }, `Compared in ${t.result.seconds}s with the ${t.result.backend === "rust" ? "Rust core" : "numpy"}.`));
      this.renderResult();
    } catch (e) {
      this.status.replaceChildren(el("div", { class: "status error" }, e.message));
    } finally {
      this.btn.disabled = false;
    }
  }

  renderResult() {
    const r = this.result, s = r.summary;
    const tile = (label, value) => el("div", { class: "tile" }, el("div", { class: "label" }, label), el("div", { class: "value num" }, value));
    this.detail = el("div");
    this.out.replaceChildren(
      el("div", { class: "tiles", style: "padding:0" },
        tile("Tensors changed", `${s.tensors_changed} / ${s.tensors_compared}`),
        tile("Overall change", pct(s.relative_change * 100)),
        tile("Weights changed", pct(s.params_changed_pct)),
        s.only_in_a.length ? tile("Only in A", s.only_in_a.length) : null,
        s.only_in_b.length ? tile("Only in B", s.only_in_b.length) : null,
        s.shape_mismatch.length ? tile("Shape mismatch", s.shape_mismatch.length) : null),
      el("section", { class: "chart-card" },
        el("h3", {}, "Change per layer"),
        el("p", { class: "sub" }, "‖B − A‖ / ‖A‖ over all of a block's weights. Hover for the share of weights that changed at all."),
        this.layerChart(r.layers.filter((l) => l.layer >= 0))),
      el("section", { class: "chart-card" },
        el("h3", {}, "Tensors, most changed first"),
        el("p", { class: "sub" }, "Click a row for a heatmap of where inside the matrix the change happened."),
        this.table(r.tensors)),
      this.detail);
  }

  layerChart(layers) {
    if (!layers.length) return el("div", { class: "note" }, "No numbered layers.");
    const width = Math.max(420, Math.min(960, this.c.clientWidth - 64)), height = 160;
    const m = { l: 56, r: 8, t: 8, b: 24 }, pw = width - m.l - m.r, ph = height - m.t - m.b;
    const max = Math.max(...layers.map((l) => l.relative_change), 1e-12);
    const slot = pw / layers.length, bw = Math.max(2, Math.min(22, slot - 2));
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Relative change per layer" });
    svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: m.t + ph, y2: m.t + ph, class: "axis-line" }));
    svg.append(svText(m.l - 6, m.t + 9, pct(max * 100), { "text-anchor": "end", class: "num" }));
    layers.forEach((l, i) => {
      const h = (l.relative_change / max) * ph, x = m.l + i * slot + (slot - bw) / 2, y = m.t + ph - h, r = Math.min(4, bw / 2, h);
      const p = sv("path", { d: h > 0 ? `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${y + h}Z` : "" });
      p.style.fill = "var(--accent)";
      svg.append(p);
      if (i % Math.ceil(layers.length / 16) === 0) svg.append(svText(x + bw / 2, height - 6, String(l.layer), { "text-anchor": "middle", class: "num" }));
      const hit = sv("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ph, fill: "transparent", class: "mark" });
      hit.addEventListener("pointermove", (e) => {
        this.ctx.tip.show(`layer ${l.layer}`, [{ value: pct(l.relative_change * 100), label: "relative change" },
          { value: pct(l.changed_pct), label: "of weights changed" }, { value: this.ctx.fmtCount(l.params), label: "parameters" }]);
        this.ctx.tip.place(e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", () => this.ctx.tip.hide());
      svg.append(hit);
    });
    return svg;
  }

  table(rows) {
    const wrap = el("div");
    const draw = (n) => {
      const body = el("tbody", {}, rows.slice(0, n).map((t) => {
        const tr = el("tr", {},
          el("td", { class: "mono" }, t.tensor),
          el("td", { class: "mono" }, t.shape.join(" × ")),
          el("td", { class: "r" }, pct(t.relative_change * 100)),
          el("td", { class: "r" }, pct(t.changed_pct)),
          el("td", { class: "r" }, t.cosine.toFixed(5)),
          el("td", { class: "r" }, t.max_abs_diff.toPrecision(3)),
          el("td", {}, t.dtype_a === t.dtype_b ? t.dtype_a : `${t.dtype_a} → ${t.dtype_b}`));
        tr.addEventListener("click", () => this.showTensor(t));
        return tr;
      }));
      wrap.replaceChildren(el("table", { class: "data" },
        el("thead", {}, el("tr", {}, ["Tensor", "Shape", "Change", "Weights changed", "Cosine", "Max |Δ|", "Dtype"].map((h, i) =>
          el("th", { class: i >= 2 && i <= 5 ? "r" : "" }, h)))), body));
      if (n < rows.length) wrap.append(el("button", { class: "btn small", style: "margin-top:8px", onclick: () => draw(rows.length) }, `Show all ${rows.length}`));
    };
    draw(40);
    return wrap;
  }

  async showTensor(t) {
    this.detail.replaceChildren(el("div", { class: "note" }, `Loading ${t.tensor}…`));
    try {
      const d = await api(`/api/ops/diff_tensor?a=${encodeURIComponent(this.a.value.trim())}&b=${encodeURIComponent(this.b.value.trim())}&name=${encodeURIComponent(t.tensor)}&name_b=${encodeURIComponent(t.tensor_b)}`);
      const hm = d.heatmap;
      const card = el("section", { class: "chart-card" },
        el("h3", { class: "mono" }, t.tensor),
        el("p", { class: "sub" }, `RMS of B − A in ${hm.row_step}×${hm.col_step} blocks · rows = output dim (${hm.src_rows}), cols = input dim (${hm.src_cols}) · ` +
          `change ${pct(d.relative_change * 100)}, ${pct(d.changed_pct)} of weights changed, cosine ${d.cosine.toFixed(5)}`),
        hm.rows > 1 || hm.cols > 1 ? this.ctx.heatmap(hm, { width: Math.min(560, this.c.clientWidth - 80), height: 320 }) : el("div", { class: "note" }, "1-D tensor"));
      this.detail.replaceChildren(card);
      card.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    } catch (e) {
      this.detail.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }
}
