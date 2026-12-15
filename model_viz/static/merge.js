// Merge & export tab: LoRA merge, model blending, GGUF export (all streamed tensor by tensor).

import { api, modelDatalist, progressBar, runTask } from "./compare.js";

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
const input = (attrs = {}) => el("input", { class: "tune-input wide", spellcheck: "false", list: "ops-models", ...attrs });
const num = (value, attrs = {}) => el("input", { type: "number", class: "tune-num", value, ...attrs });
const fmtMB = (b) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : `${(b / 2 ** 20).toFixed(0)} MB`);

export class MergeView {
  /** ctx: { source, openModel(path), compare(a, b) } */
  constructor(container, ctx) {
    this.c = container;
    this.ctx = ctx;
    this.render();
    Promise.all([api("/api/ops/info"), api("/api/ops/recent")]).then(([info, recent]) => {
      this.info = info;
      this.recent = recent;
      this.dl.replaceWith(this.dl = modelDatalist("ops-models", recent));
      this.adl.replaceWith(this.adl = el("datalist", { id: "ops-adapters" },
        recent.models.filter((m) => m.adapter).map((m) => el("option", { value: m.adapter }, m.name))));
      this.backendNote.textContent = `Heavy lifting: ${info.backend === "rust" ? "Rust core (parallel, memory-mapped)" : "numpy (install the Rust core for speed)"} · outputs on the SSD: ${info.merged_root}, ${info.gguf_root}`;
      this.syncMethod();
      this.runBox.style.display = info.llama_cpp ? "" : "none";
      const labels = { Q8_0: "Q8_0 · 8-bit, near-lossless (recommended)", F16: "F16 · 16-bit", BF16: "BF16 · 16-bit (bfloat)",
        F32: "F32 · full precision", Q4_K_M: "Q4_K_M · 4-bit K-quant, best size/quality", Q5_K_M: "Q5_K_M · 5-bit K-quant",
        Q6_K: "Q6_K · 6-bit K-quant, near-lossless", Q4_0: "Q4_0 · 4-bit, simple", IQ4_XS: "IQ4_XS · 4.25-bit, smallest good quality" };
      this.quant.replaceChildren(...info.quants.map((q) => el("option", { value: q }, labels[q] || q)));
      this.convBox.replaceChildren(info.converter
        ? el("div", { class: "note" }, `Converter: llama.cpp's convert_hf_to_gguf (${info.converter})`)
        : el("div", { class: "steer-row" },
            el("span", { class: "note" }, "GGUF export uses llama.cpp's own converter (supports every architecture llama.cpp runs)."),
            el("button", { class: "btn small", onclick: async (e) => {
              e.target.disabled = true; e.target.textContent = "Getting it…";
              try { await api("/api/ops/llama_converter", {}); this.init?.(); location.reload(); }
              catch (err) { this.convBox.append(el("div", { class: "status error" }, err.message)); e.target.disabled = false; }
            } }, "Get llama.cpp's converter")));
    }).catch(() => {});
  }

  render() {
    this.dl = modelDatalist("ops-models", null);
    this.adl = el("datalist", { id: "ops-adapters" });
    this.backendNote = el("div", { class: "note" });

    // LoRA merge
    this.mBase = input({ placeholder: "base model (repo id or folder)" });
    this.mAdapter = el("input", { class: "tune-input wide", spellcheck: "false", list: "ops-adapters", placeholder: "adapter folder (…/checkpoints/final/adapter)" });
    this.mOut = el("div");
    const mBtn = el("button", { class: "btn primary small", onclick: () => this.go(mBtn, this.mOut, "/api/ops/merge_lora",
      { base: this.mBase.value.trim(), adapter: this.mAdapter.value.trim() },
      (r) => [el("div", {}, `Merged ${r.merged_modules} adapter modules into ${r.tensors} tensors in ${r.seconds}s.`), this.actions(r.path, this.mBase.value.trim())]) }, "Merge adapter");

    // Blend
    this.rows = el("div", { class: "blend-rows" });
    this.addRow(this.ctx.source, 0.5);
    this.addRow("", 0.5);
    this.method = el("select", { class: "btn small" });
    this.method.addEventListener("change", () => this.syncMethod());
    this.methodNote = el("div", { class: "note" });
    this.bBase = input({ placeholder: "base model the others were fine-tuned from" });
    this.baseRow = el("div", { class: "steer-row" }, el("label", {}, "Base"), this.bBase);
    this.density = num(0.2, { min: 0.01, max: 1, step: 0.05 });
    this.t = num(0.5, { min: 0, max: 1, step: 0.05 });
    this.dtype = el("select", { class: "btn small" }, ["BF16", "F16", "F32"].map((d) => el("option", { value: d }, d)));
    this.bName = el("input", { class: "tune-input", value: "blend", spellcheck: "false" });
    this.densityL = el("label", {}, "Density ", this.density);
    this.tL = el("label", {}, "t ", this.t);
    this.bOut = el("div");
    const bBtn = el("button", { class: "btn primary small", onclick: () => {
      const models = [...this.rows.querySelectorAll("input.blend-model")].map((i) => i.value.trim()).filter(Boolean);
      const weights = [...this.rows.querySelectorAll("input.blend-weight")].slice(0, models.length).map((i) => +i.value);
      const m = this.method.value;
      return this.go(bBtn, this.bOut, "/api/ops/blend", {
        models, weights, method: m, base: ["ties", "task_arithmetic"].includes(m) ? this.bBase.value.trim() : null,
        density: +this.density.value, t: +this.t.value, out_dtype: this.dtype.value, label: this.bName.value,
      }, (r) => [el("div", {}, `Blended ${r.tensors} tensors in ${r.seconds}s.`), this.actions(r.path, models[0])]);
    } }, "Blend models");

    // GGUF
    this.gSrc = input({ value: this.ctx.source });
    this.quant = el("select", { class: "btn small" });
    this.convBox = el("div");
    this.gName = el("input", { class: "tune-input", placeholder: "name (optional)", spellcheck: "false" });
    this.gOut = el("div");
    this.runPrompt = el("input", { class: "tune-input wide", value: "Tell me about bicycles.", spellcheck: "false" });
    this.runOut = el("div");
    this.runBox = el("div", { style: "display:none" });
    const gBtn = el("button", { class: "btn primary small", onclick: () => this.go(gBtn, this.gOut, "/api/ops/gguf",
      { source: this.gSrc.value.trim(), quant: this.quant.value, label: this.gName.value.trim() || null }, (r) => {
        this.gguf = r;
        return [el("div", {}, `${r.quant} ${r.arch}: ${r.tensors} tensors, ${fmtMB(r.size_bytes)}, ${r.seconds}s.`),
          el("div", { class: "note mono" }, r.path),
          el("div", { class: "section-title", style: "margin-top:6px" }, "Run it"),
          el("pre", { class: "tune-sample mono" }, `${r.run}\n\n# Ollama\n${r.ollama}`)];
      }) }, "Export GGUF");
    const runBtn = el("button", { class: "btn small", onclick: async () => {
      if (!this.gguf) return this.runOut.replaceChildren(el("div", { class: "status error" }, "Export a GGUF file first"));
      runBtn.disabled = true;
      this.runOut.replaceChildren(el("div", { class: "note" }, "Running llama.cpp…"));
      try {
        const r = await api("/api/ops/gguf_run", { path: this.gguf.path, prompt: this.runPrompt.value, n_tokens: 60, source_dir: this.gguf.source_dir });
        this.runOut.replaceChildren(el("div", { class: "steer-card steered" }, el("div", { class: "section-title" }, `llama.cpp (${r.binary}) output`), el("div", { class: "steer-gen" }, r.output)));
      } catch (e) {
        this.runOut.replaceChildren(el("div", { class: "status error" }, e.message));
      } finally { runBtn.disabled = false; }
    } }, "Generate with llama.cpp");
    this.runBox.append(el("div", { class: "section-title" }, "Test the exported file"), el("div", { class: "steer-row" }, this.runPrompt, runBtn), this.runOut);

    this.c.replaceChildren(el("div", { class: "steer" }, this.dl, this.adl, this.backendNote,
      el("section", { class: "chart-card" },
        el("h3", {}, "Merge a LoRA / QLoRA adapter"),
        el("p", { class: "sub" }, "Bakes an adapter into its base model, one tensor at a time from the original full-precision weights, so memory stays around one tensor even for multi-GB models."),
        el("div", { class: "steer-row" }, el("label", {}, "Base"), this.mBase),
        el("div", { class: "steer-row" }, el("label", {}, "Adapter"), this.mAdapter),
        el("div", { class: "steer-row" }, mBtn), this.mOut),
      el("section", { class: "chart-card" },
        el("h3", {}, "Blend models"),
        el("p", { class: "sub" }, "Combine fine-tuned versions of the same architecture into one model."),
        this.rows,
        el("div", { class: "steer-row" }, el("button", { class: "btn small", onclick: () => this.addRow("", 0.5) }, "+ Add model")),
        el("div", { class: "steer-row" }, el("label", {}, "Method ", this.method), this.densityL, this.tL,
          el("label", {}, "Output ", this.dtype), el("label", {}, "Name ", this.bName)),
        this.methodNote, this.baseRow,
        el("div", { class: "steer-row" }, bBtn), this.bOut),
      el("section", { class: "chart-card" },
        el("h3", {}, "Export to GGUF (llama.cpp / Ollama)"),
        el("p", { class: "sub" }, "Writes a single .gguf file for llama.cpp / Ollama with llama.cpp's own converter (weights, tokenizer and chat template), for any architecture llama.cpp supports; other quantisation types via llama-quantize."),
        this.convBox,
        el("div", { class: "steer-row" }, el("label", {}, "Model"), this.gSrc),
        el("div", { class: "steer-row" }, el("label", {}, "Quantisation ", this.quant), el("label", {}, "Name ", this.gName), gBtn),
        this.gOut, this.runBox)));
    this.syncMethod();
  }

  addRow(value, weight) {
    const row = el("div", { class: "steer-row" },
      el("input", { class: "tune-input wide blend-model", list: "ops-models", value, spellcheck: "false", placeholder: "model (folder or repo id)" }),
      el("label", {}, "weight ", el("input", { type: "number", class: "tune-num blend-weight", value: weight, step: 0.1 })),
      el("button", { class: "btn small", title: "Remove", onclick: () => { if (this.rows.children.length > 2) row.remove(); } }, "×"));
    this.rows.append(row);
  }

  syncMethod() {
    const methods = this.info?.methods || { linear: "", task_arithmetic: "", slerp: "", ties: "" };
    if (!this.method.options.length || this.method.options.length !== Object.keys(methods).length) {
      const keep = this.method.value || "linear";
      this.method.replaceChildren(...Object.keys(methods).map((k) => el("option", { value: k }, k.replace("_", " "))));
      this.method.value = keep;
    }
    const m = this.method.value;
    this.methodNote.textContent = methods[m] || "";
    this.baseRow.style.display = ["ties", "task_arithmetic"].includes(m) ? "" : "none";
    this.densityL.style.display = m === "ties" ? "" : "none";
    this.tL.style.display = m === "slerp" ? "" : "none";
  }

  actions(path, compareWith) {
    return el("div", { class: "steer-row" },
      el("span", { class: "note mono" }, path),
      el("button", { class: "btn small primary", onclick: () => this.ctx.openModel(path) }, "Open"),
      compareWith ? el("button", { class: "btn small", onclick: () => this.ctx.compare(compareWith, path) }, "Compare with input") : null);
  }

  async go(btn, out, url, body, render) {
    btn.disabled = true;
    try {
      const t = await runTask(await api(url, body), (t) => out.replaceChildren(progressBar(t)));
      out.replaceChildren(...render(t.result));
    } catch (e) {
      out.replaceChildren(el("div", { class: "status error" }, e.message));
    } finally {
      btn.disabled = false;
    }
  }
}
