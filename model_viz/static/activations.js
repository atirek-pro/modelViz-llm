import { PatchingView } from "./patching.js";
// Activations tab: tokenizer view, logit lens, confidence across layers, attention maps.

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
async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, d);
  return d;
}
/** visible token text: spaces as ·, newlines as ↵ */
const show = (t) => (t === "" ? "∅" : t.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥"));
const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
function ramp(t, dark) {
  t = Math.min(1, Math.max(0, t));
  if (dark) t = 1 - t;
  return RAMP[Math.min(RAMP.length - 1, Math.round(t * (RAMP.length - 1)))];
}

export class ActivationsView {
  /** ctx: { source, summary, fmtBytes, isDark(), tip:{show,place,hide} } */
  constructor(container, ctx) {
    this.c = container;
    this.ctx = ctx;
    this.pos = null;
    this.render();
    this.refresh();
  }

  async refresh() {
    try {
      const st = await api(`/api/steer/status?source=${encodeURIComponent(this.ctx.source)}`);
      this.loaded = st.loaded;
    } catch (e) { this.statusErr = e.message; }
    this.renderStatus();
  }

  render() {
    this.status = el("div", { class: "steer-status" });
    this.tokText = el("textarea", { class: "steer-text", rows: 2 });
    this.tokText.value = "The quick brown fox jumps over the lazy dog. Tokenizers split words like 'unbelievable' into pieces.";
    this.tokChat = el("input", { type: "checkbox" });
    this.tokOut = el("div");
    this.prompt = el("textarea", { class: "steer-text", rows: 2 });
    this.prompt.value = "The capital of France is";
    this.chat = el("input", { type: "checkbox" });
    this.runBtn = el("button", { class: "btn primary", onclick: () => this.analyze() }, "Analyze");
    this.out = el("div", { style: "display:flex;flex-direction:column;gap:18px" });
    this.c.replaceChildren(el("div", { class: "steer" },
      el("section", { class: "chart-card" },
        el("h3", {}, "Tokenizer"),
        el("p", { class: "sub" }, "How text is split into tokens before the model sees it. Works without loading the weights."),
        this.tokText,
        el("div", { class: "steer-row" }, el("button", { class: "btn small", onclick: () => this.tokenize() }, "Tokenize"),
          el("label", {}, this.tokChat, " wrap in the chat template")),
        this.tokOut),
      this.status,
      el("section", { class: "chart-card" },
        el("h3", {}, "Look inside a forward pass"),
        el("p", { class: "sub" }, "Runs the prompt once and reads every layer: what it would predict next (logit lens), how sure it already is of the final answer, and where each attention head looks. Uses the same loaded model as Steering, so weight edits there show up here."),
        this.prompt,
        el("div", { class: "steer-row" }, this.runBtn, el("label", {}, this.chat, " use chat template")),
        this.out),
      this.patchBox = el("section", { class: "chart-card" })));
    this.patching = new PatchingView(this.patchBox, { ...this.ctx, isLoaded: () => !!this.loaded });
  }

  // experiments: what to save, and restoring it
  getState() {
    return { analysis: { prompt: this.prompt.value, chat: this.chat.checked }, patching: this.patching.state() };
  }

  snapshot() {
    const p = this.patching.res;
    if (!p) return null;
    const cells = [];
    for (const [name, grid] of Object.entries(p.grids)) grid.forEach((row, L) => row.forEach((v, j) => cells.push([name, L, name === "heads" ? `head ${j}` : p.tokens[j], v])));
    cells.sort((a, b) => b[3] - a[3]);
    return { metric: p.metric, clean: p.clean, corrupted: p.corrupted, strongest: cells.slice(0, 10).map(([n, L, at, v]) => ({ part: n, layer: L, at, restored: Math.round(v * 1000) / 1000 })) };
  }

  setState(exp) {
    if (exp.analysis) { this.prompt.value = exp.analysis.prompt ?? this.prompt.value; this.chat.checked = !!exp.analysis.chat; }
    if (exp.patching) this.patching.setState(exp.patching);
    this.loaded = true;
    this.renderStatus();
  }

  renderStatus() {
    if (this.loaded) {
      this.status.replaceChildren(el("span", { class: "steer-dot ok" }), el("span", {}, "Model weights loaded (shared with the Steering tab)."));
    } else {
      this.status.replaceChildren(el("span", { class: "steer-dot" }),
        el("span", {}, `The forward pass needs the real weights (${this.ctx.fmtBytes(this.ctx.summary.total_bytes)}, downloaded to the SSD once).`),
        el("button", { class: "btn primary small", onclick: () => this.load() }, "Load weights"));
    }
    if (this.statusErr) this.status.append(el("div", { class: "status error" }, this.statusErr));
    this.runBtn.disabled = !this.loaded;
  }

  async load() {
    this.status.append(el("div", { class: "note" }, "Loading weights…"));
    try {
      await api("/api/steer/load", { source: this.ctx.source });
      this.loaded = true;
      this.statusErr = null;
    } catch (e) { this.statusErr = e.message; }
    this.renderStatus();
  }

  async tokenize() {
    this.tokOut.replaceChildren(el("div", { class: "note" }, "Tokenizing…"));
    try {
      const d = await api("/api/tokenize", { source: this.ctx.source, text: this.tokText.value, chat: this.tokChat.checked });
      this.tokOut.replaceChildren(
        el("div", { class: "note" }, `${d.count} tokens for ${d.chars} characters (${(d.chars / Math.max(1, d.count)).toFixed(1)} characters per token) · ${d.tokenizer}, vocabulary ${d.vocab_size.toLocaleString()}`),
        el("div", { class: "tok-strip" }, d.tokens.map((t, i) => {
          const chip = el("span", { class: `tok ${i % 2 ? "alt" : ""} ${t.special ? "special" : ""}`, tabindex: 0 }, show(t.text));
          chip.addEventListener("pointermove", (e) => { this.ctx.tip.show(`token ${i}`, [{ value: String(t.id), label: "id" }, t.special ? { value: "special token" } : null].filter(Boolean)); this.ctx.tip.place(e.clientX, e.clientY); });
          chip.addEventListener("pointerleave", () => this.ctx.tip.hide());
          return chip;
        })));
    } catch (e) {
      this.tokOut.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }

  async analyze() {
    this.runBtn.disabled = true;
    this.out.replaceChildren(el("div", { class: "note" }, "Running the forward pass…"));
    try {
      this.res = await api("/api/analyze", { source: this.ctx.source, prompt: this.prompt.value, chat: this.chat.checked });
      this.pos = this.res.tokens.length - 1;
      this.attLayer = Math.floor(this.res.num_attention_layers / 2);
      this.attHead = -1;
      this.renderResult();
    } catch (e) {
      this.out.replaceChildren(el("div", { class: "status error" }, e.message));
    } finally {
      this.runBtn.disabled = !this.loaded;
    }
  }

  renderResult() {
    const r = this.res;
    this.strip = el("div", { class: "tok-strip" });
    this.lens = el("div");
    this.conf = el("div");
    this.att = el("div");
    this.neu = el("div");
    this.neuLayer = this.neuLayer ?? Math.floor(r.neurons.length / 2);
    this.out.replaceChildren(
      el("div", {},
        el("div", { class: "section-title" }, "Tokens: click one to focus the charts on it"),
        this.strip,
        r.edits_active ? el("div", { class: "note" }, `${r.edits_active} weight edit(s) from the Steering tab are active in this run.`) : null,
        r.norm_note ? el("div", { class: "note" }, r.norm_note) : null),
      el("section", { class: "chart-card" },
        el("h3", {}, "Logit lens: what each layer would predict next"),
        el("p", { class: "sub" }, "Each cell is the most likely next token if the model stopped at that layer (final norm + LM head applied early). Darker = more confident. Hover for the top 5."),
        this.lens),
      el("section", { class: "chart-card" }, this.conf),
      r.has_attention ? el("section", { class: "chart-card" }, this.att) : el("div", { class: "note" }, "This model exposes no attention weights."),
      r.neurons?.some((n) => n) ? el("section", { class: "chart-card" }, this.neu) : null,
      r.routing ? el("section", { class: "chart-card" }, this.route = el("div")) : null);
    this.renderStrip();
    this.renderLens();
    this.renderConfidence();
    if (r.has_attention) this.loadAttention();
    if (r.neurons?.some((n) => n)) this.loadNeurons();
    if (r.routing) this.renderRouting();
  }

  // ---------------- MoE expert routing ----------------
  renderRouting() {
    const R = this.res.routing, dark = this.ctx.isDark(), T = this.res.tokens.length;
    const layers = R.layers.map((l, i) => [i, l]).filter(([, l]) => l);
    this.routeLayer = this.routeLayer ?? layers[Math.floor(layers.length / 2)][0];
    const E = R.num_experts;
    // overview: layers x experts, tokens routed to each expert
    const ov = el("div", { class: "patch-grid", style: `grid-template-columns: 70px repeat(${E}, minmax(${E > 64 ? 6 : 12}px, 1fr))` });
    ov.append(el("div", { class: "lens-h" }, "layer ↓ / expert →"));
    for (let e = 0; e < E; e++) ov.append(el("div", { class: "lens-h num patch-x" }, e % Math.max(1, Math.ceil(E / 16)) === 0 ? String(e) : ""));
    for (const [li, l] of layers) {
      ov.append(el("div", { class: "lens-h" + (li === this.routeLayer ? " patch-mark" : "") }, `layer ${li}`));
      l.load.forEach((n, e) => {
        const c = el("div", { class: "patch-c", style: `background:${n ? ramp(n / T, dark) : "transparent"};cursor:pointer`, tabindex: 0 });
        c.addEventListener("pointermove", (ev) => { this.ctx.tip.show(`layer ${li} · expert ${e}`, [{ value: `${n} of ${T}`, label: `tokens routed here (top-${R.top_k})` }]); this.ctx.tip.place(ev.clientX, ev.clientY); });
        c.addEventListener("pointerleave", () => this.ctx.tip.hide());
        c.addEventListener("click", () => { this.routeLayer = li; this.renderRouting(); });
        ov.append(c);
      });
    }
    this.routeDetail = el("div");
    this.routeMsg = el("div", { class: "note" });
    const sel = el("select", { class: "btn small" }, layers.map(([li]) => el("option", { value: li, selected: li === this.routeLayer }, `layer ${li}`)));
    sel.addEventListener("change", () => { this.routeLayer = Number(sel.value); this.renderRouting(); });
    this.route.replaceChildren(
      el("h3", {}, `Expert routing: ${E} experts, ${R.top_k} chosen per token`),
      el("p", { class: "sub" }, "Which experts the router sends each token to (recomputed from the router's input and weights; matches the model's own choice). Top: how many tokens each expert gets per layer (click a row). Bottom: the router's probabilities for one layer, chosen experts outlined."),
      el("div", { class: "lens-wrap" }, ov),
      el("div", { class: "steer-row" }, el("label", {}, "Layer ", sel)),
      this.routeDetail, this.routeMsg);
    this.loadRouting();
  }

  async loadRouting() {
    const li = this.routeLayer, R = this.res.routing, L = R.layers[li], dark = this.ctx.isDark();
    this.routeDetail.replaceChildren(el("div", { class: "note" }, "Loading…"));
    try {
      const d = await api(`/api/analyze/routing?id=${this.res.id}&layer=${li}`);
      const E = d.experts;
      const g = el("div", { class: "patch-grid", style: `grid-template-columns: 96px repeat(${E}, minmax(${E > 64 ? 6 : 14}px, 1fr))` });
      g.append(el("div", { class: "lens-h" }, "token ↓ / expert →"));
      for (let e = 0; e < E; e++) {
        const h = el("div", { class: "lens-h num patch-x", style: "cursor:pointer", title: `Switch expert ${e} off in layer ${li}` }, e % Math.max(1, Math.ceil(E / 16)) === 0 ? String(e) : "");
        g.append(h);
      }
      d.probs.forEach((row, t) => {
        const chosen = new Set(L.top[t].map(([e]) => e));
        g.append(el("div", { class: "lens-h mono" }, show(this.res.tokens[t].text)));
        row.forEach((p, e) => {
          const c = el("div", { class: "patch-c" + (chosen.has(e) ? " route-pick" : ""), style: `background:${ramp(p, dark)}`, tabindex: 0 });
          c.addEventListener("pointermove", (ev) => {
            this.ctx.tip.show(`layer ${li} · "${show(this.res.tokens[t].text)}" · expert ${e}`,
              [{ value: `${(p * 100).toFixed(1)}%`, label: "router probability" }, chosen.has(e) ? { value: "chosen" } : null].filter(Boolean));
            this.ctx.tip.place(ev.clientX, ev.clientY);
          });
          c.addEventListener("pointerleave", () => this.ctx.tip.hide());
          g.append(c);
        });
      });
      const exp = el("input", { class: "tune-num", type: "number", min: 0, max: E - 1, value: L.load.indexOf(Math.max(...L.load)) });
      this.routeDetail.replaceChildren(el("div", { class: "lens-wrap" }, g),
        L.expert_params?.length ? el("div", { class: "steer-row" },
          el("label", {}, "Expert ", exp),
          el("button", { class: "btn small", onclick: () => this.ablateExpert(li, Number(exp.value), L.expert_params) }, `Switch it off in layer ${li}`),
          el("span", { class: "note" }, "Zeroes its weights via the weight editor (undo in Steering → Edit weights); press Analyze again to see the effect.")) : null);
    } catch (e) {
      this.routeDetail.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }

  async ablateExpert(layer, expert, params) {
    try {
      for (const p of params) await api("/api/steer/edits", { source: this.ctx.source, tensor: p, op: "slice_zero", args: { dim: 0, index: String(expert) } });
      this.routeMsg.textContent = `Expert ${expert} in layer ${layer} is switched off. Press Analyze again to see the routing / predictions change; undo it in Steering → Edit weights.`;
    } catch (e) {
      this.routeMsg.textContent = e.message;
    }
  }

  focus(i) {
    this.pos = i;
    this.renderStrip();
    this.renderConfidence();
    this.renderAttention();
    this.highlightLens();
    this.renderNeurons();
  }

  async loadNeurons() {
    this.neuData = null;
    this.renderNeurons();
    try {
      this.neuData = await api(`/api/analyze/neurons?id=${this.res.id}&layer=${this.neuLayer}`);
    } catch (e) {
      this.neu.replaceChildren(el("div", { class: "status error" }, e.message));
      return;
    }
    this.renderNeurons();
  }

  renderNeurons() {
    const r = this.res;
    if (!r?.neurons?.some((n) => n)) return;
    const i = this.pos, dark = this.ctx.isDark();
    const layers = r.neurons.map((n, k) => ({ k, n })).filter((x) => x.n);
    // --- share of near-zero neurons per layer, for the focused token
    const width = Math.max(420, Math.min(900, this.c.clientWidth - 64)), height = 150;
    const m = { l: 44, r: 12, t: 10, b: 24 }, pw = width - m.l - m.r, ph = height - m.t - m.b;
    const N = r.neurons.length, X = (k) => m.l + (k / Math.max(1, N - 1)) * pw, Y = (v) => m.t + ph - v * ph;
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Share of near-zero neurons per layer" });
    for (const t of [0, 0.5, 1]) {
      svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: Y(t), y2: Y(t), class: t ? "grid-line" : "axis-line" }));
      svg.append(svText(m.l - 6, Y(t) + 4, `${t * 100}%`, { "text-anchor": "end", class: "num" }));
    }
    svg.append(svText(m.l, height - 6, "layer 0", { class: "num" }), svText(width - m.r, height - 6, `layer ${N - 1}`, { "text-anchor": "end", class: "num" }));
    const line = sv("polyline", { points: layers.map(({ k, n }) => `${X(k)},${Y(n.near_zero[i])}`).join(" "), fill: "none", "stroke-width": 2 });
    line.style.stroke = "var(--k-activation)";
    svg.append(line);
    layers.forEach(({ k, n }) => {
      const c = sv("circle", { cx: X(k), cy: Y(n.near_zero[i]), r: k === this.neuLayer ? 5 : 3 });
      c.style.fill = k === this.neuLayer ? "var(--accent)" : "var(--k-activation)";
      c.style.stroke = "var(--surface-1)"; c.style.strokeWidth = "2";
      svg.append(c);
      const hit = sv("rect", { x: X(k) - pw / N / 2, y: m.t, width: pw / N, height: ph, fill: "transparent", class: "mark" });
      hit.addEventListener("pointermove", (e) => {
        this.ctx.tip.show(`layer ${k} · "${show(r.tokens[i].text)}"`, [{ value: `${(n.near_zero[i] * 100).toFixed(0)}%`, label: "neurons ≈ 0" },
          { value: n.mean_abs[i].toFixed(3), label: "mean |activation|" }, { value: `#${n.top[i][0][0]} = ${n.top[i][0][1]}`, label: "strongest neuron" }]);
        this.ctx.tip.place(e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", () => this.ctx.tip.hide());
      hit.addEventListener("click", () => { this.neuLayer = k; this.loadNeurons(); });
      svg.append(hit);
    });
    const sel = el("select", { class: "btn small" }, layers.map(({ k }) => el("option", { value: k }, `layer ${k}`)));
    sel.value = String(this.neuLayer);
    sel.addEventListener("change", () => { this.neuLayer = Number(sel.value); this.loadNeurons(); });
    const L = r.neurons[this.neuLayer];
    const parts = [
      el("h3", {}, `MLP neurons, after the activation function${r.activation ? ` (${r.activation})` : ""}`),
      el("p", { class: "sub" }, `${r.neuron_count.toLocaleString()} neurons per layer: the values going into each MLP's output projection (for gated MLPs, act(gate) × up). ` +
        "The line shows how many are ≈ 0 for the focused token (sparser = fewer neurons used); click a point to inspect that layer."),
      svg,
      el("div", { class: "steer-row" }, el("label", {}, "Layer ", sel)),
    ];
    if (L) {
      // value distribution of this layer
      const h = L.hist, hw = Math.min(420, width), hh = 110, bw = hw / h.counts.length, mx = Math.max(...h.counts, 1);
      const hs = sv("svg", { width: hw, height: hh + 18, role: "img", "aria-label": "Distribution of neuron values" });
      h.counts.forEach((cnt, b) => {
        const bh = (cnt / mx) * hh;
        const rect = sv("rect", { x: b * bw + 1, y: hh - bh, width: Math.max(1, bw - 2), height: bh, rx: 1 });
        rect.style.fill = "var(--k-activation)";
        hs.append(rect);
      });
      hs.append(svText(0, hh + 14, h.lo.toFixed(2), { class: "num" }), svText(hw, hh + 14, h.hi.toFixed(2), { "text-anchor": "end", class: "num" }));
      if (h.lo < 0 && h.hi > 0) hs.append(svText(((0 - h.lo) / (h.hi - h.lo)) * hw, hh + 14, "0", { "text-anchor": "middle", class: "num" }));
      const top = L.top[i];
      parts.push(el("div", { class: "neu-row" },
        el("div", {}, el("div", { class: "section-title" }, `Value distribution, layer ${this.neuLayer} (all tokens)`), hs),
        el("div", {}, el("div", { class: "section-title" }, `Strongest neurons for "${show(r.tokens[i].text)}"`),
          el("table", { class: "data" }, el("thead", {}, el("tr", {}, el("th", {}, "Neuron"), el("th", { class: "r" }, "Value"), el("th", {}, ""))),
            el("tbody", {}, top.map(([idx, v]) => el("tr", {}, el("td", { class: "mono" }, `#${idx}`), el("td", { class: "r" }, v.toFixed(3)),
              el("td", {}, L.param && L.dim != null ? el("button", { class: "btn small", title: "Switch this neuron off (undo in the Steering tab)",
                onclick: (e) => this.ablate(L.param, L.dim, idx, this.neuLayer, e.target) }, "Ablate") : null))))),
          this.ablateMsg = el("div", { class: "note" }))));
    }
    // token x neuron heatmap
    if (this.neuData && this.neuData.layer === this.neuLayer) {
      const d = this.neuData, cw = Math.max(2, Math.floor(Math.min(820, width - 100) / d.cols)), chh = 18, lw = 90;
      const all = d.values.flat().sort((a, b) => a - b), vmax = all[Math.floor(all.length * 0.99)] || all[all.length - 1] || 1;
      const hm = sv("svg", { width: lw + d.cols * cw, height: d.tokens * chh + 4, role: "img", "aria-label": "Neuron activations per token" });
      d.values.forEach((row, t) => {
        hm.append(svText(lw - 6, t * chh + 13, show(r.tokens[t].text).slice(0, 12), { "text-anchor": "end", class: t === i ? "value-label mono" : "mono" }));
        row.forEach((v, c) => {
          const rect = sv("rect", { x: lw + c * cw, y: t * chh, width: cw, height: chh - 1 });
          rect.style.fill = ramp(v / vmax, dark);
          rect.addEventListener("pointermove", (e) => {
            this.ctx.tip.show(`"${show(r.tokens[t].text)}" · neurons ${c * d.step}–${Math.min(d.neurons, (c + 1) * d.step) - 1}`, [{ value: v.toFixed(3), label: "max |activation|" }]);
            this.ctx.tip.place(e.clientX, e.clientY);
          });
          rect.addEventListener("pointerleave", () => this.ctx.tip.hide());
          rect.addEventListener("click", () => this.focus(t));
          hm.append(rect);
        });
      });
      parts.push(el("div", {}, el("div", { class: "section-title", style: "margin-top:8px" }, `Neuron activity per token, layer ${this.neuLayer}`),
        el("div", { class: "note" }, `Each cell = max |activation| over ${d.step} neighbouring neurons; columns are neurons 0 → ${d.neurons - 1}. Bright vertical stripes are neurons that fire for every token.`),
        el("div", { class: "lens-wrap" }, hm)));
    } else {
      parts.push(el("div", { class: "note" }, "Loading the neuron heatmap…"));
    }
    this.neu.replaceChildren(...parts);
  }

  async ablate(param, dim, neuron, layer, btn) {
    btn.disabled = true;
    try {
      await api("/api/steer/edits", { source: this.ctx.source, tensor: param, op: "slice_zero", args: { dim, index: String(neuron) } });
      this.ablateMsg.textContent = `Neuron #${neuron} in layer ${layer} is switched off. Press Analyze again to see the effect; undo it in the Steering tab (Edit weights).`;
    } catch (e) {
      this.ablateMsg.textContent = e.message;
      btn.disabled = false;
    }
  }

  renderStrip() {
    this.strip.replaceChildren(...this.res.tokens.map((t, i) => {
      const chip = el("button", { class: `tok ${i % 2 ? "alt" : ""} ${i === this.pos ? "selected" : ""}`, title: `id ${t.id}` }, show(t.text));
      chip.addEventListener("click", () => this.focus(i));
      return chip;
    }));
  }

  renderLens() {
    const r = this.res, dark = this.ctx.isDark();
    const T = r.tokens.length;
    const grid = el("div", { class: "lens", style: `grid-template-columns: 92px repeat(${T}, minmax(64px, 1fr))` });
    grid.append(el("div", { class: "lens-h" }, "layer ↓ / token →"));
    r.tokens.forEach((t, i) => grid.append(el("div", { class: "lens-h mono", "data-col": i }, show(t.text))));
    r.layers.forEach((L, li) => {
      const last = li === r.layers.length - 1;
      grid.append(el("div", { class: "lens-h" }, L.layer === "embeddings" ? "embeddings" : last ? `${r.layers.length - 2} · output` : `layer ${L.layer}`));
      L.top.forEach((top, i) => {
        const [tok, p] = top[0];
        const bg = ramp(p, dark);
        const strong = (dark ? 1 - p : p) > 0.55;
        const cell = el("div", { class: "lens-c mono", "data-col": i, style: `background:${bg};color:${strong ? "#fff" : "#0b0b0b"}`, tabindex: 0 }, show(tok).slice(0, 9));
        const tipFn = (e) => {
          this.ctx.tip.show(`${L.layer === "embeddings" ? "embeddings" : `layer ${L.layer}`} · after "${show(r.tokens[i].text)}"`,
            [...top.map(([t2, p2]) => ({ value: `${(p2 * 100).toFixed(1)}%`, label: show(t2) })),
              { value: `${(L.p_final[i] * 100).toFixed(1)}% (rank ${L.rank_final[i]})`, label: `final answer "${show(r.prediction[i])}"` }]);
          if (e) this.ctx.tip.place(e.clientX, e.clientY);
        };
        cell.addEventListener("pointermove", tipFn);
        cell.addEventListener("pointerleave", () => this.ctx.tip.hide());
        cell.addEventListener("click", () => this.focus(i));
        grid.append(cell);
      });
    });
    this.lens.replaceChildren(el("div", { class: "lens-wrap" }, grid),
      el("div", { class: "ramp" }, el("span", { class: "num" }, "0%"),
        el("span", { class: "bar", style: `background:linear-gradient(90deg, ${(dark ? [...RAMP].reverse() : RAMP).join(",")})` }),
        el("span", { class: "num" }, "100% probability")));
    this.highlightLens();
  }

  highlightLens() {
    this.lens.querySelectorAll?.("[data-col]").forEach((c) => c.classList.toggle("col-sel", Number(c.dataset.col) === this.pos));
  }

  renderConfidence() {
    const r = this.res, i = this.pos;
    const ys = r.layers.map((L) => L.p_final[i]);
    const width = Math.max(420, Math.min(900, this.c.clientWidth - 64)), height = 170;
    const m = { l: 44, r: 12, t: 10, b: 26 }, pw = width - m.l - m.r, ph = height - m.t - m.b;
    const n = ys.length, x = (k) => m.l + (k / Math.max(1, n - 1)) * pw, y = (v) => m.t + ph - v * ph;
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Probability of the final answer per layer" });
    for (const t of [0, 0.5, 1]) {
      svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: y(t), y2: y(t), class: t ? "grid-line" : "axis-line" }));
      svg.append(svText(m.l - 6, y(t) + 4, `${t * 100}%`, { "text-anchor": "end", class: "num" }));
    }
    svg.append(svText(m.l, height - 6, "embeddings", { class: "num" }), svText(width - m.r, height - 6, "output", { "text-anchor": "end", class: "num" }));
    const line = sv("polyline", { points: ys.map((v, k) => `${x(k)},${y(v)}`).join(" "), fill: "none", "stroke-width": 2, "stroke-linejoin": "round" });
    line.style.stroke = "var(--accent)";
    svg.append(line);
    const cross = sv("line", { y1: m.t, y2: m.t + ph, class: "axis-line", visibility: "hidden" });
    const dot = sv("circle", { r: 4, visibility: "hidden" });
    dot.style.fill = "var(--accent)"; dot.style.stroke = "var(--surface-1)"; dot.style.strokeWidth = "2";
    svg.append(cross, dot);
    const hit = sv("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect();
      const k = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - b.left - m.l) / pw) * (n - 1))));
      cross.setAttribute("x1", x(k)); cross.setAttribute("x2", x(k)); cross.setAttribute("visibility", "visible");
      dot.setAttribute("cx", x(k)); dot.setAttribute("cy", y(ys[k])); dot.setAttribute("visibility", "visible");
      const L = r.layers[k];
      this.ctx.tip.show(L.layer === "embeddings" ? "embeddings" : k === n - 1 ? "output" : `layer ${L.layer}`,
        [{ value: `${(ys[k] * 100).toFixed(1)}%`, label: `P("${show(r.prediction[i])}")` }, { value: String(L.rank_final[i]), label: "rank among all tokens" },
          { value: show(L.top[i][0][0]), label: "top guess here" }]);
      this.ctx.tip.place(e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); this.ctx.tip.hide(); });
    svg.append(hit);
    const firstTop = r.layers.findIndex((L) => L.rank_final[i] === 0);
    this.conf.replaceChildren(
      el("h3", {}, `How sure each layer is of the final answer after "${show(r.tokens[i].text)}"`),
      el("p", { class: "sub" }, `The model finally predicts "${show(r.prediction[i])}". ` +
        (firstTop >= 0 ? `It first becomes the top guess at ${r.layers[firstTop].layer === "embeddings" ? "the embeddings" : firstTop === n - 1 ? "the output" : `layer ${r.layers[firstTop].layer}`}.` : "")),
      svg);
  }

  async loadAttention() {
    this.attData = null;
    this.renderAttention();
    try {
      this.attData = await api(`/api/analyze/attention?id=${this.res.id}&layer=${this.attLayer}`);
    } catch (e) {
      this.att.replaceChildren(el("div", { class: "status error" }, e.message));
      return;
    }
    this.renderAttention();
  }

  renderAttention() {
    if (!this.res?.has_attention) return;
    const r = this.res;
    const layerSel = el("select", { class: "btn small" }, Array.from({ length: r.num_attention_layers }, (_, k) => el("option", { value: k }, `layer ${k}`)));
    layerSel.value = String(this.attLayer);
    layerSel.addEventListener("change", () => { this.attLayer = Number(layerSel.value); this.loadAttention(); });
    const headSel = el("select", { class: "btn small" }, el("option", { value: -1 }, "average of all heads"),
      Array.from({ length: r.num_heads }, (_, k) => el("option", { value: k }, `head ${k}`)));
    headSel.value = String(this.attHead);
    headSel.addEventListener("change", () => { this.attHead = Number(headSel.value); this.renderAttention(); });
    const head = [el("h3", {}, "Attention: which earlier tokens each token looks at"),
      el("p", { class: "sub" }, "Rows = the token doing the looking, columns = the token being looked at. Each row sums to 100%."),
      el("div", { class: "steer-row" }, el("label", {}, "Layer ", layerSel), el("label", {}, "Head ", headSel))];
    if (!this.attData) return this.att.replaceChildren(...head, el("div", { class: "note" }, "Loading attention…"));
    const W = this.attData.weights, T = this.attData.size;
    const mat = this.attHead >= 0 ? W[this.attHead] : W[0].map((row, a) => row.map((_, b) => W.reduce((s, h) => s + h[a][b], 0) / W.length));
    const label = T <= 48, lw = label ? 90 : 0, cell = Math.max(6, Math.min(26, Math.floor((Math.min(820, this.c.clientWidth - 80) - lw) / T)));
    const size = T * cell;
    const svg = sv("svg", { width: lw + size + 8, height: (label ? 70 : 0) + size + 8, role: "img", "aria-label": "Attention weights" });
    const g = sv("g", { transform: `translate(${lw},${label ? 70 : 0})` });
    const dark = this.ctx.isDark();
    for (let a = 0; a < T; a++) {
      for (let b = 0; b < T; b++) {
        const v = mat[a][b];
        const rect = sv("rect", { x: b * cell, y: a * cell, width: cell, height: cell });
        rect.style.fill = ramp(v, dark);
        if (a === this.pos) rect.setAttribute("class", "att-sel");
        rect.addEventListener("pointermove", (e) => {
          this.ctx.tip.show(`"${show(r.tokens[a].text)}" → "${show(r.tokens[b].text)}"`, [{ value: `${(v * 100).toFixed(1)}%`, label: "attention" }]);
          this.ctx.tip.place(e.clientX, e.clientY);
        });
        rect.addEventListener("pointerleave", () => this.ctx.tip.hide());
        rect.addEventListener("click", () => this.focus(a));
        g.append(rect);
      }
    }
    if (label) {
      r.tokens.forEach((t, k) => {
        svg.append(svText(lw - 6, 70 + k * cell + cell / 2 + 4, show(t.text).slice(0, 12), { "text-anchor": "end", class: k === this.pos ? "value-label mono" : "mono" }));
        svg.append(svText(0, 0, show(t.text).slice(0, 10), { class: "mono", transform: `translate(${lw + k * cell + cell / 2 + 4},64) rotate(-60)` }));
      });
    }
    svg.append(g);
    this.att.replaceChildren(...head, el("div", { class: "lens-wrap" }, svg));
  }
}
