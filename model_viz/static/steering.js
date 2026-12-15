// Activation-steering panel: build a concept vector from contrasting examples,
// pick a layer, and compare generations with and without steering.

const PRESETS = {
  sentiment: {
    label: "Positive ↔ negative sentiment",
    pos: ["I absolutely love this, it's wonderful!", "What a fantastic, joyful day.", "This is the best thing ever, I'm so happy.",
      "Everything is going beautifully and I feel great.", "Thank you, this is amazing and delightful."],
    neg: ["I absolutely hate this, it's awful.", "What a terrible, miserable day.", "This is the worst thing ever, I'm so upset.",
      "Everything is going horribly and I feel awful.", "Ugh, this is disgusting and depressing."],
    prompt: "Describe your morning commute in two sentences.",
  },
  formality: {
    label: "Formal ↔ casual",
    pos: ["I would be grateful if you could kindly review the attached document.", "Please accept my sincere apologies for the inconvenience caused.",
      "We hereby confirm receipt of your correspondence.", "It is with great pleasure that I accept your invitation.", "Kindly advise at your earliest convenience."],
    neg: ["hey can u check this out real quick", "my bad, sorry about that lol", "got ur message, cool", "yeah sure I'm totally in!", "lmk whenever"],
    prompt: "Write a short note telling a colleague the meeting moved to Friday.",
  },
  confidence: {
    label: "Confident ↔ uncertain",
    pos: ["I am certain this is the right answer.", "Without a doubt, this will work.", "I know exactly what to do here.",
      "This is definitely correct.", "I'm completely sure about it."],
    neg: ["I'm not sure, maybe this could be right?", "I think it might work, but I don't know.", "I have no idea what to do here.",
      "This could possibly be correct, perhaps.", "I'm really unsure about it."],
    prompt: "Will it rain tomorrow in London?",
  },
};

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
function sv(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
export function apiError(r, data) {
  if ((r.status === 404 || r.status === 405) && !(data && data.detail && data.detail !== "Not Found" && data.detail !== "Method Not Allowed")) {
    return new Error("The server is older than this page (this feature's endpoint is missing). Restart it: stop `python -m model_viz` and start it again, or `docker compose up --build`.");
  }
  return new Error((data && data.detail) || r.statusText);
}
async function get(url) {
  const r = await fetch(url);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, data);
  return data;
}
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, data);
  return data;
}
const lines = (t) => t.split("\n").map((s) => s.trim()).filter(Boolean);

export class SteeringView {
  /** ctx: { source, summary, fmtBytes, tensorNames: string[], openModel(path), tip:{show,place,hide} } */
  constructor(container, ctx) {
    this.c = container;
    this.ctx = ctx;
    this.info = null;
    this.vector = null;
    this.edits = [];
    this.ops = {};
    this.layer = null;
    this.busy = false;
    this.render();
    this.refreshStatus();
  }

  async refreshStatus() {
    try {
      const [st, storage, ed] = await Promise.all([
        get(`/api/steer/status?source=${encodeURIComponent(this.ctx.source)}`), get("/api/storage"),
        get(`/api/steer/edits?source=${encodeURIComponent(this.ctx.source)}`)]);
      this.storage = storage;
      this.info = st.loaded ? st : null;
      this.edits = ed.edits || [];
      this.ops = ed.ops || {};
      this.statusError = null;
    } catch (e) {
      this.statusError = e.message;
    }
    this.renderStatus();
    this.renderEditForm();
    this.loadTargets();
    this.renderEdits();
    this.refreshSaved();
  }

  async refreshSaved() {
    if (!this.info) return;
    try {
      const [v, ed] = await Promise.all([
        fetch(`/api/steer/vectors?source=${encodeURIComponent(this.ctx.source)}`).then((r) => r.json()),
        fetch(`/api/steer/edits/saved?source=${encodeURIComponent(this.ctx.source)}`).then((r) => r.json())]);
      this.vecList.replaceChildren(...(v.vectors.length ? v.vectors.map((x) => el("option", { value: x.name }, `${x.name} (${x.saved})`))
        : [el("option", { value: "" }, "none yet")]));
      const n = (ed.edits || []).length;
      this.restoreBox.replaceChildren(...(n && !this.edits.length ? [el("div", { class: "steer-row" },
        el("span", { class: "note" }, `${n} weight edit(s) from your last session are saved.`),
        el("button", { class: "btn small", onclick: () => this.restoreEdits() }, "Restore them"))] : []));
    } catch { /* optional */ }
  }

  async saveVector() {
    if (!this.vector) return this.vecMsg.replaceChildren(el("div", { class: "status error" }, "Compute a steering vector first"));
    const r = await this.run("Saving vector…", () => post("/api/steer/vectors/save", { source: this.ctx.source, vector_id: this.vector.id, name: this.vecName.value }));
    if (r) { this.vecMsg.replaceChildren(el("div", { class: "note mono" }, `saved: ${r.path}`)); this.refreshSaved(); }
  }

  async loadVector() {
    if (!this.vecList.value) return;
    const v = await this.run("Loading vector…", () => post("/api/steer/vectors/load", { source: this.ctx.source, name: this.vecList.value }));
    if (!v) return;
    this.vector = v;
    if (v.examples?.positive) this.posBox.value = v.examples.positive.join("\n");
    if (v.examples?.negative) this.negBox.value = v.examples.negative.join("\n");
    this.vecMsg.replaceChildren(el("div", { class: "note" }, `Loaded vector "${v.loaded}".`));
    this.setLayer(v.suggested_layer);
  }

  async restoreEdits() {
    const r = await this.run("Re-applying saved edits…", () => post("/api/steer/edits/restore", { source: this.ctx.source }));
    if (r) { this.edits = r.edits; this.renderEdits(); this.restoreBox.replaceChildren(); }
  }

  render() {
    const preset = PRESETS.sentiment;
    this.statusBox = el("div", { class: "steer-status" });
    this.presetSel = el("select", { class: "btn small" },
      Object.entries(PRESETS).map(([k, p]) => el("option", { value: k }, p.label)), el("option", { value: "" }, "Custom…"));
    this.posBox = el("textarea", { class: "steer-text", rows: 6, spellcheck: "false" });
    this.negBox = el("textarea", { class: "steer-text", rows: 6, spellcheck: "false" });
    this.posBox.value = preset.pos.join("\n");
    this.negBox.value = preset.neg.join("\n");
    this.presetSel.addEventListener("change", () => {
      const p = PRESETS[this.presetSel.value];
      if (!p) return;
      this.posBox.value = p.pos.join("\n");
      this.negBox.value = p.neg.join("\n");
      this.promptBox.value = p.prompt;
    });
    this.computeBtn = el("button", { class: "btn primary", onclick: () => this.compute() }, "Compute steering vector");
    this.chartBox = el("div", { class: "steer-chart" }, el("div", { class: "note" }, "Compute a vector to see how strongly each layer separates the two concepts."));

    // one layer ("6") or several ("6-8", "4,6,8"): each layer gets its own direction
    this.layerInput = el("input", { type: "text", value: "0", class: "steer-num", style: "width:90px", title: "One layer (6) or several (6-8 or 4,6,8)" });
    this.layerInput.addEventListener("change", () => {
      const v = this.layerInput.value.trim();
      if (/^\d+$/.test(v)) this.setLayer(Number(v)); else { this.layerSpec = v; this.drawChart?.(); }
    });
    this.vecName = el("input", { class: "tune-input", placeholder: "name", value: "my-concept", spellcheck: "false" });
    this.vecList = el("select", { class: "btn small" });
    this.vecMsg = el("div");
    this.restoreBox = el("div");
    this.strength = el("input", { type: "range", min: -2, max: 2, step: 0.1, value: 1 });
    this.strengthOut = el("span", { class: "num steer-strength" }, "+1.0");
    this.strength.addEventListener("input", () => { this.strengthOut.textContent = fmtStrength(this.strength.value); });
    this.maxTok = el("input", { type: "number", min: 10, max: 200, value: 60, class: "steer-num" });
    this.chat = el("input", { type: "checkbox", checked: true });
    this.promptBox = el("textarea", { class: "steer-text", rows: 3 });
    this.promptBox.value = preset.prompt;
    this.genBtn = el("button", { class: "btn primary", onclick: () => this.generate() }, "Generate: original vs modified");
    this.useVec = el("input", { type: "checkbox", checked: true });
    this.useVec.addEventListener("change", () => this.setEnabled());
    this.out = el("div", { class: "steer-out" });

    // --- weight editing ---
    const dl = el("datalist", { id: "steer-tensors" },
      (this.ctx.tensorNames || []).map((n) => el("option", { value: n })));
    this.editTensor = el("input", { class: "tune-input wide", list: "steer-tensors", spellcheck: "false",
      placeholder: "any parameter, or a module to edit all its parameters" });
    this.targetList = dl;
    this.editOp = el("select", { class: "btn small" });
    this.editTensor.addEventListener("change", () => this.loadEditOptions());
    this.editOp.addEventListener("change", () => this.renderEditArgs());
    this.editArgs = el("span", { class: "steer-row", style: "margin:0" });
    this.editOpNote = el("div", { class: "note" });
    this.editBtn = el("button", { class: "btn primary small", onclick: () => this.applyEdit() }, "Apply edit");
    this.editMsg = el("div");
    this.editList = el("div", { class: "edit-list" });
    this.saveName = el("input", { class: "tune-input", value: "edited", spellcheck: "false" });
    this.saveOut = el("div");
    this.editSection = el("section", { class: "chart-card", id: "steer-edit" },
      el("h3", {}, "3 · Edit weights (optional)"),
      el("p", { class: "sub" }, "Changes the loaded model's weights in memory. Each edit is rebuilt from the original values, so you can switch it off or undo it exactly. Combine with a steering vector, or use edits alone."),
      dl,
      el("div", { class: "steer-row" }, this.editTensor),
      el("div", { class: "steer-row" }, el("label", {}, "Edit ", this.editOp), this.editArgs, this.editBtn),
      this.editOpNote, this.editMsg, this.restoreBox, this.editList,
      el("div", { class: "steer-row" },
        el("button", { class: "btn small", onclick: () => this.resetEdits() }, "Undo all edits"),
        el("span", { class: "muted" }, "|"),
        el("label", {}, "Save as ", this.saveName),
        el("button", { class: "btn small", onclick: () => this.saveEdited() }, "Save edited model to SSD")),
      this.saveOut);

    this.c.replaceChildren(el("div", { class: "steer" },
      this.statusBox,
      el("section", { class: "chart-card" },
        el("h3", {}, "1 · Define a concept"),
        el("p", { class: "sub" }, "One example per line. The steering vector is the average activation of the first list minus the second, at every layer."),
        el("div", { class: "steer-row" }, el("label", {}, "Preset ", this.presetSel)),
        el("div", { class: "steer-cols" },
          el("label", { class: "steer-col" }, el("span", { class: "section-title" }, "Toward (+)"), this.posBox),
          el("label", { class: "steer-col" }, el("span", { class: "section-title" }, "Away from (−)"), this.negBox)),
        el("div", { class: "steer-row" }, this.computeBtn,
          el("span", { class: "muted" }, "|"), el("label", {}, "Save as ", this.vecName),
          el("button", { class: "btn small", onclick: () => this.saveVector() }, "Save vector"),
          el("span", { class: "muted" }, "|"), el("label", {}, "Saved ", this.vecList),
          el("button", { class: "btn small", onclick: () => this.loadVector() }, "Load")),
        this.vecMsg),
      el("section", { class: "chart-card" },
        el("h3", {}, "2 · Choose a layer"),
        el("p", { class: "sub" }, "Size of the concept difference relative to typical activations, per block. Early-middle layers usually steer most cleanly; click a column to pick it."),
        this.chartBox),
      this.editSection,
      el("section", { class: "chart-card" },
        el("h3", {}, "4 · Generate"),
        el("p", { class: "sub" }, "Left: the original model (no steering, no edits). Right: with the steering vector (if ticked) and every active weight edit."),
        el("div", { class: "steer-row" },
          el("label", {}, this.useVec, " Apply steering vector"),
          el("label", {}, "Layer ", this.layerInput),
          el("label", { class: "steer-slider" }, "Strength ", this.strength, this.strengthOut),
          el("label", {}, "Max tokens ", this.maxTok),
          el("label", {}, this.chat, " Use chat template")),
        el("div", { class: "note" }, "Strength 1.0 adds one typical activation's worth of the concept direction. Negative values push away from it; beyond ±2 text usually breaks."),
        this.promptBox,
        el("div", { class: "steer-row" }, this.genBtn),
        this.out)));
    this.setEnabled();
  }

  renderStatus() {
    const s = this.ctx.summary;
    const where = this.storage ? this.storage.models_root : "the external SSD";
    if (this.info) {
      this.statusBox.replaceChildren(
        el("span", { class: "steer-dot ok" }), el("span", {}, `Loaded for steering · ${this.info.device.toUpperCase()} · ${this.info.dtype} · ${this.info.num_layers} layers`),
        el("span", { class: "note" }, `weights cached in ${where}`));
      this.layerInput.title = `One layer (0–${this.info.num_layers - 1}) or several, e.g. 6-8 or 4,6,8`;
    } else {
      const btn = el("button", { class: "btn primary small", onclick: () => this.load() }, "Load weights for steering");
      this.statusBox.replaceChildren(
        el("span", { class: "steer-dot" }),
        el("span", {}, `Steering runs the real model. Loading downloads ${this.ctx.fmtBytes(s.total_bytes)} of weights to ${where} (once).`),
        btn);
    }
    if (this.statusError) this.statusBox.append(el("div", { class: "status error" }, this.statusError));
    this.setEnabled();
  }

  setEnabled() {
    const ready = !!this.info && !this.busy;
    this.computeBtn.disabled = !ready;
    this.editBtn.disabled = !ready;
    const activeEdits = this.edits.some((e) => e.enabled);
    this.useVec.disabled = !this.vector;
    this.genBtn.disabled = !ready || !((this.vector && this.useVec.checked) || activeEdits);
    if (this.info) this.chat.disabled = !this.info.chat_template;
    if (this.info && !this.info.chat_template) this.chat.checked = false;
  }

  async run(label, fn) {
    this.busy = true;
    this.setEnabled();
    const note = el("div", { class: "note" }, label);
    this.statusBox.append(note);
    try {
      return await fn();
    } catch (e) {
      this.statusBox.append(el("div", { class: "status error" }, e.message));
      return null;
    } finally {
      note.remove();
      this.busy = false;
      this.setEnabled();
    }
  }

  async load() {
    const info = await this.run("Downloading and loading weights… (the first time can take a few minutes)",
      () => post("/api/steer/load", { source: this.ctx.source }));
    if (info) {
      this.info = info;
      this.renderStatus();
      this.loadTargets();
    }
  }

  async compute() {
    const v = await this.run("Running the examples through the model…",
      () => post("/api/steer/vector", { source: this.ctx.source, positive: lines(this.posBox.value), negative: lines(this.negBox.value) }));
    if (!v) return;
    this.vector = v;
    this.setLayer(v.suggested_layer);
  }

  setLayer(i) {
    if (!this.vector) return;
    const n = this.vector.layers.length;
    this.layer = Math.max(0, Math.min(n - 1, Number.isFinite(i) ? i : 0));
    this.layerInput.value = this.layer;
    this.drawChart();
    this.setEnabled();
  }

  drawChart() {
    const data = this.vector.layers;
    const width = Math.max(420, this.chartBox.clientWidth || 640), height = 170;
    const m = { l: 40, r: 8, t: 10, b: 26 };
    const pw = width - m.l - m.r, ph = height - m.t - m.b;
    const max = Math.max(...data.map((d) => d.relative_norm), 1e-6);
    const slot = pw / data.length, bw = Math.max(2, Math.min(24, slot - 2));
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Concept strength by layer" });
    for (const t of [0, max / 2, max]) {
      const y = m.t + ph - (t / max) * ph;
      svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: y, y2: y, class: t ? "grid-line" : "axis-line" }));
      const tx = sv("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", class: "num" });
      tx.textContent = t.toFixed(2);
      svg.append(tx);
    }
    const every = Math.ceil(data.length / Math.max(1, Math.floor(pw / 26)));
    data.forEach((d, i) => {
      const h = (d.relative_norm / max) * ph;
      const x = m.l + i * slot + (slot - bw) / 2, y = m.t + ph - h;
      const r = Math.min(4, bw / 2, h);
      const bar = sv("path", { d: `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${y + h}Z` });
      bar.style.fill = i === this.layer ? "var(--accent)" : "var(--axis)";
      svg.append(bar);
      if (i === this.layer || i % every === 0) {
        const t = sv("text", { x: x + bw / 2, y: height - m.b + 15, "text-anchor": "middle", class: i === this.layer ? "value-label" : "num" });
        t.textContent = String(i);
        svg.append(t);
      }
      const hit = sv("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ph, fill: "transparent", class: "mark", tabindex: 0 });
      hit.addEventListener("click", () => this.setLayer(i));
      hit.addEventListener("keydown", (e) => { if (e.key === "Enter") this.setLayer(i); });
      hit.addEventListener("pointermove", (e) => {
        this.ctx.tip.show(`layer ${i}${i === this.vector.suggested_layer ? " · suggested" : ""}`,
          [{ value: d.relative_norm.toFixed(3), label: "relative difference" }, { value: d.norm.toFixed(2), label: "vector norm" }]);
        this.ctx.tip.place(e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", () => this.ctx.tip.hide());
      svg.append(hit);
    });
    const xl = sv("text", { x: m.l + pw / 2, y: height - 2, "text-anchor": "middle", class: "muted" });
    xl.textContent = "layer (transformer block)";
    svg.append(xl);
    this.chartBox.replaceChildren(svg,
      el("div", { class: "note" }, `Selected layer ${this.layer}${this.layer === this.vector.suggested_layer ? " (suggested)" : ""} · ${this.vector.n_positive} + ${this.vector.n_negative} examples`));
  }

  async generate() {
    const vec = this.vector && this.useVec.checked;
    const strength = vec ? Number(this.strength.value) : 0;
    const res = await this.run("Generating with the original and the modified model…", () => post("/api/steer/generate", {
      source: this.ctx.source, vector_id: vec ? this.vector.id : null, prompt: this.promptBox.value,
      layer: this.layerInput.value.trim() || String(this.layer ?? 0), strength, max_new_tokens: Number(this.maxTok.value), chat: this.chat.checked,
    }));
    if (!res) return;
    this.lastGen = { baseline: res.baseline, steered: res.steered, layer: res.layer, strength: res.strength };
    const edits = res.edits || [];
    const what = [res.layer !== null && res.layer !== undefined ? `steering layer${String(res.layer).includes(",") ? "s" : ""} ${res.layer} · ${fmtStrength(res.strength)}` : null,
      edits.length ? `${edits.length} weight edit${edits.length > 1 ? "s" : ""}` : null].filter(Boolean).join(" + ");
    this.out.replaceChildren(
      el("div", { class: "steer-card" }, el("div", { class: "section-title" }, "Original model"), el("div", { class: "steer-gen" }, res.baseline)),
      el("div", { class: "steer-card steered" },
        el("div", { class: "section-title" }, `Modified · ${what}`),
        el("div", { class: "steer-gen" }, res.steered)));
  }

  // ---------------- experiments: what to save, and restoring it ----------------
  getState() {
    return {
      positive: lines(this.posBox.value), negative: lines(this.negBox.value),
      layers: this.layerInput.value.trim() || String(this.layer ?? 0), strength: Number(this.strength.value),
      prompt: this.promptBox.value, max_new_tokens: Number(this.maxTok.value), chat: this.chat.checked,
      use_vector: !!(this.vector && this.useVec.checked),
    };
  }

  /** st: the experiment's steering part; applied: the server's {edits, vector} after re-applying it. */
  setState(st, applied) {
    if (st) {
      this.posBox.value = (st.positive || []).join("\n");
      this.negBox.value = (st.negative || []).join("\n");
      this.promptBox.value = st.prompt ?? this.promptBox.value;
      if (st.strength !== undefined) { this.strength.value = st.strength; this.strengthOut.textContent = fmtStrength(st.strength); }
      if (st.max_new_tokens) this.maxTok.value = st.max_new_tokens;
      if (st.chat !== undefined) this.chat.checked = st.chat;
      if (st.use_vector !== undefined) this.useVec.checked = st.use_vector;
    }
    if (applied?.vector) {
      this.vector = applied.vector;
      this.setLayer(/^\d+$/.test(String(st?.layers ?? "")) ? Number(st.layers) : applied.vector.suggested_layer);
      if (st?.layers !== undefined) { this.layerInput.value = st.layers; this.layerSpec = String(st.layers); }
    }
    if (applied?.edits) { this.edits = applied.edits; this.renderEdits(); }
    this.refresh?.();
  }

  // ---------------- weight editing ----------------
  renderEditForm() {
    if (this.editOp.options.length || !Object.keys(this.ops).length) return;
    for (const [k, d] of Object.entries(this.ops)) this.editOp.append(el("option", { value: k, title: d.label }, k.replace(/_/g, " ")));
    this.editOp.value = "scale";
    this.renderEditArgs();
  }

  /** Every parameter and every module that owns parameters, read from the loaded model itself. */
  async loadTargets() {
    if (!this.info || this.targetsLoaded) return;
    try {
      const t = await get(`/api/steer/targets?source=${encodeURIComponent(this.ctx.source)}`);
      this.targetList.replaceChildren(...t.params.map((n) => el("option", { value: n })),
        ...t.modules.map((n) => el("option", { value: n, label: "module: all its parameters" })));
      this.targetsLoaded = true;
    } catch { /* keep the tree's names */ }
  }

  /** Ask the loaded model what the chosen parameter is: shape and what each dimension means. */
  async loadEditOptions() {
    const t = this.editTensor.value.trim();
    if (t === this.targetName && this.target) return;      // same parameter: keep the form (and typed values)
    this.targetName = t;
    this.target = null;
    if (t && this.info) {
      try {
        this.target = await get(`/api/steer/target?source=${encodeURIComponent(this.ctx.source)}&target=${encodeURIComponent(t)}`);
      } catch (e) {
        this.targetError = e.message;
      }
    }
    // a whole module only takes whole-tensor edits; a 0-/1-D tensor has no slices beyond dim 0
    for (const o of this.editOp.options) {
      const scope = this.ops[o.value]?.scope;
      o.disabled = this.target?.kind === "module" && scope !== "tensor";
    }
    if (this.editOp.selectedOptions[0]?.disabled) this.editOp.value = "scale";
    this.renderEditArgs();
  }

  renderEditArgs() {
    const op = this.editOp.value;
    // keep what the user already typed for arguments the new form also has
    const typed = {};
    this.editArgs.querySelectorAll?.("input, select").forEach((i) => { typed[i.dataset.arg] = i.value; });
    const spec = this.ops[op] || { args: [] };
    const T = this.target;
    const dims = T?.kind === "param" ? T.dims : null;
    let dimSel = null;
    const fields = spec.args.map(([name, type, def]) => {
      if (type === "dim") {
        dimSel = el("select", { class: "btn small", "data-arg": name },
          (dims || [{ dim: 0, size: "?", meaning: "dim 0" }]).map((d) => el("option", { value: d.dim }, `${d.dim}: ${d.meaning} (${d.size})`)));
        if (typed[name] != null && dimSel.querySelector(`option[value="${typed[name]}"]`)) dimSel.value = typed[name];
        dimSel.addEventListener("change", () => this.renderIndexHint());
        return el("label", {}, "along ", dimSel);
      }
      const i = el("input", { class: "tune-num", value: typed[name] ?? def, "data-arg": name, type: type === "number" ? "number" : "text",
        step: "any", style: type === "number" ? "" : "width:140px" });
      return el("label", {}, name.replace(/_/g, " "), " ", i);
    });
    this.editArgs.replaceChildren(...fields);
    this.dimSel = dimSel;
    const head = T == null ? (this.targetError && this.editTensor.value.trim() ? this.targetError : "")
      : T.kind === "module" ? `${T.module} (${T.module_class}) · ${T.count} parameters: whole-tensor edits apply to each`
      : `${T.param} · ${T.module_class} · shape ${T.shape.join(" × ")}` + (T.tied_with.length ? ` · shared with ${T.tied_with.join(", ")} (edits change both)` : "");
    this.editOpNote.replaceChildren(
      ...(head ? [el("div", { class: "section-title", style: "margin:0" }, head)] : []),
      el("div", {}, spec.label || ""), this.indexHint = el("div"));
    this.renderIndexHint();
  }

  /** What can be typed as an index along the chosen dimension. */
  renderIndexHint() {
    if (!this.indexHint) return;
    const d = this.target?.dims?.[Number(this.dimSel?.value ?? -1)];
    if (!d) return this.indexHint.replaceChildren();
    const ways = [`numbers 0–${d.size - 1} (e.g. 0,3,10-15)`];
    if (d.heads) ways.push(`heads h0–h${d.heads.count - 1} (${d.heads.count} ${d.heads.label} × ${d.heads.size})`);
    if (d.words) ways.push("words or #token-id (this dimension is the vocabulary)");
    this.indexHint.textContent = "Index by " + ways.join(" · ");
  }

  prefillTensor(name) {
    this.editTensor.value = name;
    this.loadEditOptions();
    this.editSection.scrollIntoView?.({ behavior: "smooth", block: "start" });
  }

  async applyEdit() {
    const args = {};
    this.editArgs.querySelectorAll?.("input, select").forEach((i) => { args[i.dataset.arg] = i.value; });
    const res = await this.run("Applying edit…", () => post("/api/steer/edits", {
      source: this.ctx.source, tensor: this.editTensor.value.trim(), op: this.editOp.value, args }));
    if (!res) return;
    this.edits = res.edits;
    this.editMsg.replaceChildren(el("div", { class: "note" }, `Applied: ${res.edit.summary}`));
    this.renderEdits();
  }

  async changeEdit(e, body) {
    const res = await this.run("Updating…", () => post(`/api/steer/edits/${e.id}`, { source: this.ctx.source, ...body }));
    if (res) { this.edits = res.edits; this.renderEdits(); }
  }

  async resetEdits() {
    const res = await this.run("Restoring original weights…", () => post("/api/steer/edits-reset", { source: this.ctx.source }));
    if (res) { this.edits = []; this.renderEdits(); this.editMsg.replaceChildren(); }
  }

  async saveEdited() {
    const res = await this.run("Saving edited model to the SSD…", () => post("/api/steer/save", { source: this.ctx.source, name: this.saveName.value }));
    if (!res) return;
    this.saveOut.replaceChildren(el("div", { class: "note mono" }, res.path),
      el("button", { class: "btn small primary", onclick: () => this.ctx.openModel(res.path) }, "Open edited model"),
      this.ctx.compare ? el("button", { class: "btn small", onclick: () => this.ctx.compare(this.ctx.source, res.path) }, "Compare with original") : null);
  }

  renderEdits() {
    if (!this.edits.length) {
      this.editList.replaceChildren(el("div", { class: "note" }, "No weight edits."));
      this.setEnabled();
      return;
    }
    const rows = this.edits.map((e) => {
      const cb = el("input", { type: "checkbox", checked: e.enabled, title: "Switch this edit on/off" });
      cb.addEventListener("change", () => this.changeEdit(e, { enabled: cb.checked }));
      return el("tr", { class: e.enabled ? "" : "muted" },
        el("td", {}, cb),
        el("td", { class: "mono" }, e.summary),
        el("td", { class: "r" }, e.tensor_change !== undefined ? `${(e.tensor_change * 100).toFixed(1)}%` : ""),
        el("td", {}, e.tied_with && e.tied_with.length ? el("span", { class: "note" }, `shared with ${e.tied_with.join(", ")}`) : ""),
        el("td", {}, el("button", { class: "btn small", title: "Remove edit", onclick: () => this.changeEdit(e, { remove: true }) }, "×")));
    });
    this.editList.replaceChildren(el("table", { class: "data" },
      el("thead", {}, el("tr", {}, el("th", {}, "On"), el("th", {}, "Edit"), el("th", { class: "r" }, "Tensor change"), el("th", {}, ""), el("th", {}, ""))),
      el("tbody", {}, rows)));
    this.setEnabled();
  }
}

const fmtStrength = (v) => (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(1);
