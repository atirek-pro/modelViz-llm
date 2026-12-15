// Tuning panel: local "managed tuning" (SFT with full / LoRA / QLoRA), modelled on
// Google's open-model tuning: JSONL datasets, epochs, checkpoints/final on the SSD.

const SAMPLES = {
  "prompt-completion": { prompt: "Summarize: The cat sat on the mat all day.", completion: "A cat spent the day on a mat." },
  messages: { messages: [
    { role: "system", content: "You are a concise assistant." },
    { role: "user", content: "Summarize the paper in one paragraph." },
    { role: "assistant", content: "The paper shows that ..." }] },
  preference: { prompt: "Tell me about the moon.", chosen: "Arrr, the moon be a fine treasure…", rejected: "The moon is a natural satellite." },
  contents: { systemInstruction: { parts: [{ text: "You are a concise assistant." }] },
    contents: [{ role: "user", parts: [{ text: "What is LoRA?" }] }, { role: "assistant", parts: [{ text: "A low-rank adapter ..." }] }] },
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
function svText(x, y, t, attrs = {}) {
  const e = sv("text", { x, y, ...attrs });
  e.textContent = t;
  return e;
}
import { apiError } from "./steering.js";

async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw apiError(r, d);
  return d;
}
const fmtDur = (s) => (s < 90 ? `${Math.round(s)}s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
const STATUS = { queued: "Queued", running: "Running", completed: "Completed", failed: "Failed", cancelled: "Cancelled" };

export class TuningView {
  /** ctx: { source, fmtCount, openModel(path), tip:{show,place,hide} } */
  constructor(container, ctx) {
    this.c = container;
    this.ctx = ctx;
    this.train = null;
    this.val = null;
    this.jobs = [];
    this.compareOut = new Map();
    this.render();
    this.init();
  }

  async init() {
    try { this.info = await api("/api/tuning/info"); } catch { this.info = null; }
    this.renderInfo();
    await this.refreshJobs();
  }

  destroy() { clearTimeout(this.timer); }

  render() {
    this.base = el("input", { class: "tune-input wide", value: this.ctx.source, spellcheck: "false" });
    this.infoBox = el("div", { class: "note" });
    this.trainResult = el("div", { class: "tune-ds" });
    this.valResult = el("div", { class: "tune-ds" });
    const fileInput = (onload) => {
      const f = el("input", { type: "file", accept: ".jsonl,.json,.txt" });
      f.addEventListener("change", async () => {
        const file = f.files[0];
        if (file) onload(file.name, await file.text());
      });
      return f;
    };
    this.method = el("select", { class: "btn small" },
      el("option", { value: "lora" }, "LoRA (parameter-efficient)"),
      el("option", { value: "full" }, "Full fine-tuning"),
      el("option", { value: "qlora" }, "QLoRA (4-bit base + LoRA)"));
    this.method.addEventListener("change", () => this.syncMethod());
    const num = (v, attrs = {}) => el("input", { type: "number", class: "tune-num", value: v, ...attrs });
    this.f = {
      epochs: num(3, { min: 1, max: 20 }), learning_rate: num("", { step: "any", placeholder: "auto" }),
      batch_size: num(4, { min: 1, max: 64 }), grad_accum: num(1, { min: 1, max: 64 }), max_seq_len: num(1024, { min: 32, max: 8192, step: 32 }),
      lora_r: num(16, { min: 1, max: 256 }), lora_alpha: num(32, { min: 1, max: 512 }), lora_dropout: num(0.05, { min: 0, max: 0.5, step: 0.01 }),
      target_modules: el("input", { class: "tune-input", value: "all-linear", spellcheck: "false" }),
      // advanced (all optional; defaults match the previous fixed behaviour)
      warmup_ratio: num(0.03, { min: 0, max: 0.5, step: 0.01 }), weight_decay: num(0, { min: 0, max: 1, step: 0.01 }),
      max_grad_norm: num(1, { min: 0, max: 100, step: 0.1 }), max_steps: num(0, { min: 0, step: 1 }), seed: num(42, { min: 0, step: 1 }),
      neftune_alpha: num(0, { min: 0, max: 50, step: 1 }),
      adam_beta1: num(0.9, { min: 0, max: 0.999, step: 0.01 }), adam_beta2: num(0.999, { min: 0, max: 0.9999, step: 0.001 }),
      eval_steps: num(0, { min: 0, step: 1 }), early_stopping_patience: num(0, { min: 0, max: 1000, step: 1 }),
      early_stopping_min_delta: num(0, { min: 0, step: "any" }),
      modules_to_save: el("input", { class: "tune-input", value: "", placeholder: "e.g. embed_tokens,lm_head", spellcheck: "false" }),
    };
    const sel = (opts) => el("select", { class: "btn small" }, opts.map(([v, t]) => el("option", { value: v }, t)));
    this.lrScheduler = sel([["cosine", "cosine"], ["linear", "linear"], ["constant", "constant"]]);
    this.gradCkpt = sel([["auto", "auto (models > 1B)"], ["on", "on (less memory, slower)"], ["off", "off"]]);
    this.trainOnPrompt = el("input", { type: "checkbox" });
    this.packing = el("input", { type: "checkbox" });
    this.optimizer = sel([["adamw", "AdamW"], ["adafactor", "Adafactor (low memory)"], ["sgd", "SGD + momentum"], ["adamw_8bit", "8-bit AdamW (NVIDIA)"]]);
    this.loadBest = el("input", { type: "checkbox" });
    this.qQuant = sel([["nf4", "NF4"], ["fp4", "FP4"]]);
    this.qDouble = el("input", { type: "checkbox", checked: true });
    this.qCompute = sel([["auto", "auto"], ["bf16", "bf16"], ["fp16", "fp16"], ["fp32", "fp32"]]);
    this.qloraNvidia = el("div", { class: "steer-row" },
      el("span", { class: "muted" }, "QLoRA on NVIDIA (bitsandbytes):"),
      el("label", {}, "quantisation ", this.qQuant),
      el("label", { title: "Also quantise the quantisation constants: saves ~0.4 bits per weight" }, this.qDouble, " double quantisation"),
      el("label", {}, "compute ", this.qCompute));
    this.rslora = el("input", { type: "checkbox" });
    this.dora = el("input", { type: "checkbox" });
    this.loraExtra = el("div", { class: "steer-row" },
      el("label", { title: "Rank-stabilised LoRA: scales updates by alpha/√r instead of alpha/r, so higher ranks keep learning" }, this.rslora, " rsLoRA"),
      el("label", { title: "Weight-decomposed LoRA: learns each column's magnitude as well as its direction (plain LoRA only)" }, this.dora, " DoRA"),
      el("label", { title: "Modules trained in full next to the adapters, e.g. when the tokenizer gained new tokens (plain LoRA only)" }, "also train ", this.f.modules_to_save));
    this.advanced = el("details", { class: "tune-adv" }, el("summary", {}, "Advanced settings"),
      el("div", { class: "steer-row" },
        el("label", {}, "LR schedule ", this.lrScheduler), el("label", {}, "Warm-up ", this.f.warmup_ratio),
        el("label", {}, "Weight decay ", this.f.weight_decay), el("label", { title: "0 = no clipping" }, "Grad. clip ", this.f.max_grad_norm)),
      el("div", { class: "steer-row" },
        el("label", { title: "0 = run all epochs" }, "Max steps ", this.f.max_steps), el("label", {}, "Gradient checkpointing ", this.gradCkpt),
        el("label", {}, "Seed ", this.f.seed)),
      el("div", { class: "steer-row" },
        el("label", {}, "Optimizer ", this.optimizer), el("label", {}, "β₁ ", this.f.adam_beta1), el("label", {}, "β₂ ", this.f.adam_beta2)),
      el("div", { class: "steer-row" },
        el("label", { title: "Validation loss every N optimizer steps (0 = once per epoch)" }, "Evaluate every ", this.f.eval_steps, " steps"),
        el("label", { title: "Stop after N evaluations without improvement (0 = off); needs validation data" }, "Early stopping patience ", this.f.early_stopping_patience),
        el("label", { title: "An improvement must lower the validation loss by more than this" }, "min. improvement ", this.f.early_stopping_min_delta),
        el("label", { title: "Finish with the adapter from the best evaluation (LoRA / QLoRA; needs validation data)" }, this.loadBest, " keep the best")),
      el("div", { class: "steer-row" },
        el("label", { title: "Put several short examples into one sequence: fewer, fuller batches (SFT / distillation)" }, this.packing, " pack short examples"),
        el("label", { title: "Loss on every token (system + prompt too), not only the answers" }, this.trainOnPrompt, " train on prompt tokens too"),
        el("label", { title: "NEFTune: random noise on the input embeddings while training; often improves instruction tuning. 0 = off, 5 is typical" }, "NEFTune α ", this.f.neftune_alpha)),
      this.qloraNvidia,
      el("div", { class: "note" }, "Defaults reproduce the earlier fixed behaviour: AdamW, cosine schedule, 3% warm-up, no weight decay, clipping at 1.0, checkpointing for models over 1B, one evaluation per epoch, no packing. On Apple / CPU the built-in QLoRA always uses NF4."));
    this.loraRow = el("div", { class: "steer-row" },
      el("label", {}, "LoRA rank ", this.f.lora_r), el("label", {}, "alpha ", this.f.lora_alpha),
      el("label", {}, "dropout ", this.f.lora_dropout), el("label", {}, "target modules ", this.f.target_modules));
    this.methodNote = el("div", { class: "note" });
    // distillation
    this.task = el("select", { class: "btn small" },
      el("option", { value: "sft" }, "Supervised fine-tuning (SFT)"),
      el("option", { value: "distill" }, "Distillation (teacher → student)"),
      el("option", { value: "dpo" }, "Preference tuning (DPO)"));
    this.f.dpo_beta = el("input", { type: "number", class: "tune-num", value: 0.1, min: 0.01, max: 1, step: 0.05 });
    this.dpoBox = el("div", { class: "distill-box" },
      el("div", { class: "steer-row" }, el("label", {}, "β ", this.f.dpo_beta)),
      el("div", { class: "note" }, "Needs a preference dataset: {\"prompt\", \"chosen\", \"rejected\"} per line. The model learns to prefer the chosen answer; the base model (adapters off) is the reference, so it uses LoRA or QLoRA. Smaller β lets it move further from the base."));
    this.resume = el("select", { class: "btn small" }, el("option", { value: "" }, "fresh (from the base model)"));
    this.task.addEventListener("change", () => this.syncMethod());
    this.teacher = el("input", { class: "tune-input wide", spellcheck: "false", placeholder: "teacher model, e.g. Qwen/Qwen2.5-1.5B-Instruct" });
    this.distillMode = el("select", { class: "btn small" },
      el("option", { value: "sequence" }, "Teacher writes the answers (any two models)"),
      el("option", { value: "logits" }, "Match the teacher's probabilities (same tokenizer)"));
    this.distillMode.addEventListener("change", () => this.syncMethod());
    this.f.temperature = el("input", { type: "number", class: "tune-num", value: 2, min: 0.5, max: 10, step: 0.5 });
    this.f.kd_alpha = el("input", { type: "number", class: "tune-num", value: 0.5, min: 0, max: 1, step: 0.1 });
    this.f.teacher_max_new_tokens = el("input", { type: "number", class: "tune-num", value: 256, min: 16, max: 2048, step: 16 });
    this.logitRow = el("span", { class: "steer-row", style: "margin:0" },
      el("label", {}, "Temperature ", this.f.temperature), el("label", {}, "KL weight ", this.f.kd_alpha));
    this.distillBox = el("div", { class: "distill-box" },
      el("div", { class: "steer-row" }, el("label", {}, "Teacher "), this.teacher),
      el("div", { class: "steer-row" }, el("label", {}, "Mode ", this.distillMode),
        el("label", {}, "Teacher answer length ", this.f.teacher_max_new_tokens), this.logitRow),
      this.distillNote = el("div", { class: "note" }));
    this.startBtn = el("button", { class: "btn primary", onclick: () => this.start() }, "Start tuning");
    this.startMsg = el("div");
    this.jobsBox = el("div", { class: "tune-jobs" }, el("div", { class: "note" }, "No tuning jobs yet."));

    const sample = el("pre", { class: "tune-sample mono" });
    const fmtSel = el("select", { class: "btn small" }, Object.keys(SAMPLES).map((k) => el("option", { value: k }, k)));
    const showSample = () => { sample.textContent = JSON.stringify(SAMPLES[fmtSel.value]); };
    fmtSel.addEventListener("change", showSample);
    showSample();

    this.c.replaceChildren(el("div", { class: "steer" },
      el("section", { class: "chart-card" },
        el("h3", {}, "Base model (the student, for distillation)"),
        el("div", { class: "steer-row" }, this.base),
        this.infoBox),
      el("section", { class: "chart-card" },
        el("h3", {}, "1 · Dataset (JSONL, one example per line)"),
        el("p", { class: "sub" }, "Same formats as Google's open-model tuning. Loss is computed on the completion / assistant turns only. For distillation, examples may be prompts only ({\"prompt\": …}); the teacher writes the answers."),
        el("div", { class: "steer-row" }, el("span", { class: "muted" }, "Format example:"), fmtSel), sample,
        el("div", { class: "steer-cols" },
          el("div", { class: "steer-col" }, el("span", { class: "section-title" }, "Training data (required)"),
            fileInput((n, t) => this.upload("train", n, t)), this.trainResult),
          el("div", { class: "steer-col" }, el("span", { class: "section-title" }, "Validation data (optional)"),
            fileInput((n, t) => this.upload("val", n, t)), this.valResult)),
        this.explorer = el("div")),
      el("section", { class: "chart-card" },
        el("h3", {}, "2 · Method & hyperparameters"),
        el("div", { class: "steer-row" }, el("label", {}, "Task ", this.task), el("label", {}, "Start from ", this.resume)),
        this.distillBox, this.dpoBox,
        el("div", { class: "steer-row" }, el("label", {}, "Tuning mode ", this.method)),
        this.methodNote,
        el("div", { class: "steer-row" },
          el("label", {}, "Epochs ", this.f.epochs), el("label", {}, "Learning rate ", this.f.learning_rate),
          el("label", {}, "Batch size ", this.f.batch_size), el("label", {}, "Grad. accumulation ", this.f.grad_accum),
          el("label", {}, "Max sequence length ", this.f.max_seq_len)),
        this.loraRow, this.loraExtra, this.advanced,
        el("div", { class: "steer-row" }, this.startBtn), this.startMsg),
      el("section", { class: "chart-card" },
        el("h3", {}, "3 · Tuning jobs"),
        el("p", { class: "sub" }, "One checkpoint per epoch (newest 10 kept) and a merged final model, all on the external SSD. Archive finished jobs to hide them, or delete them to free the space."),
        el("div", { class: "steer-row" }, el("label", {}, this.showArchived = el("input", { type: "checkbox", onchange: () => this.refreshJobs() }), " show archived jobs")),
        this.jobsBox)));
    this.syncMethod();
  }

  renderInfo() {
    if (!this.info) return;
    const mp = this.info.max_params || {};
    const b = (k) => (mp[k] ? `${(mp[k] / 1e9).toFixed(1)}B` : "?");
    this.infoBox.textContent = `Runs on ${this.info.device_name || this.info.device.toUpperCase()} (${this.info.memory_gb ?? "?"} GB). ` +
      `Largest model here: full ${b("full")} · LoRA ${b("lora")} · QLoRA ${b("qlora")} parameters. Outputs: ${this.info.output_root}`;
    this.syncMethod();
  }

  syncMethod() {
    const distill = this.task?.value === "distill";
    const dpo = this.task?.value === "dpo";
    if (this.dpoBox) this.dpoBox.style.display = dpo ? "" : "none";
    const fullOpt = this.method.querySelector?.('option[value="full"]');
    if (fullOpt) {
      fullOpt.disabled = dpo;
      if (dpo && this.method.value === "full") this.method.value = "lora";
    }
    if (this.distillBox) {
      this.distillBox.style.display = distill ? "" : "none";
      const logits = this.distillMode.value === "logits";
      this.logitRow.style.display = logits ? "" : "none";
      this.distillNote.textContent = logits
        ? "The teacher answers any prompt-only examples, then the student learns to match the teacher's full next-token probabilities (KL divergence at the temperature) mixed with the normal loss. Both models stay in memory, and they must share a tokenizer (e.g. SmolLM2-360M → SmolLM2-135M, Qwen2.5-1.5B → Qwen2.5-0.5B)."
        : "Like Google's distillation: the teacher answers every prompt-only example (saved as distillation_labelled_dataset.jsonl), then the student is fine-tuned on those answers. Works between any two models. Examples that already have answers are used as they are.";
    }
    const m = this.method.value;
    this.loraRow.style.display = m === "full" ? "none" : "";
    this.loraExtra.style.display = m === "full" ? "none" : "";
    if (this.qloraNvidia) this.qloraNvidia.style.display = m === "qlora" ? "" : "none";
    if (this.loadBest) { this.loadBest.disabled = m === "full"; if (m === "full") this.loadBest.checked = false; }
    // DoRA / extra modules: plain LoRA only (their merge isn't a low-rank update)
    for (const x of [this.dora, this.f.modules_to_save]) x.disabled = m !== "lora";
    if (m !== "lora") { this.dora.checked = false; this.f.modules_to_save.value = ""; }
    const notes = {
      lora: "Trains small low-rank adapters on every linear layer; the base weights stay frozen. Default learning rate 2e-4.",
      full: `Updates every weight. Needs ~16 bytes of memory per parameter, so it's limited to ~${((this.info?.full_ft_max_params || 1.2e9) / 1e9).toFixed(1)}B parameters here. Default learning rate 2e-5.`,
      qlora: `LoRA on a base model stored in 4-bit NF4 (~0.56 bytes per weight), so much larger models fit. Backend here: ${this.info?.qlora?.backend || "built-in NF4"}` +
        (this.info?.qlora?.backend === "bitsandbytes" ? " (NVIDIA kernels)." : " (plain PyTorch: works on Apple GPUs, CPU and NVIDIA). Default learning rate 2e-4."),
    };
    this.methodNote.textContent = notes[m];
  }

  async upload(which, name, text) {
    const box = which === "train" ? this.trainResult : this.valResult;
    box.replaceChildren(el("div", { class: "note" }, `Checking ${name}…`));
    try {
      const d = await api("/api/tuning/datasets", { name, content: text });
      this[which] = d;
      box.replaceChildren(
        el("div", {}, el("strong", {}, `${d.num_examples.toLocaleString()} valid examples`), ` · ${d.formats.join(", ")}`,
          d.num_prompt_only ? ` · ${d.num_prompt_only} prompt-only (need Distillation)` : "",
          d.num_preference ? ` · ${d.num_preference} preference pairs (for DPO)` : ""),
        d.errors.length ? el("div", { class: "tune-errors" },
          el("div", { class: "section-title" }, `${d.errors.length} line(s) skipped`),
          d.errors.slice(0, 5).map((e) => el("div", { class: "mono" }, `line ${e.line}: ${e.error}`))) : null,
        el("details", {}, el("summary", { class: "muted" }, "Preview first example"),
          d.preview[0].map((m) => el("div", { class: "tune-msg" }, el("span", { class: "tune-role" }, m.role), m.content))),
        el("button", { class: "btn small", onclick: () => this.explore(d, name) }, "Explore data (SQL)"));
    } catch (e) {
      this[which] = null;
      box.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }

  async start() {
    if (!this.train) return this.startMsg.replaceChildren(el("div", { class: "status error" }, "Upload a training dataset first"));
    const v = (k) => this.f[k].value;
    const body = {
      base_model: this.base.value.trim(), train_dataset: this.train.id, validation_dataset: this.val?.id ?? null,
      method: this.method.value, epochs: +v("epochs"), batch_size: +v("batch_size"), grad_accum: +v("grad_accum"),
      max_seq_len: +v("max_seq_len"), lora_r: +v("lora_r"), lora_alpha: +v("lora_alpha"), lora_dropout: +v("lora_dropout"),
      target_modules: v("target_modules") || "all-linear",
      warmup_ratio: +v("warmup_ratio"), weight_decay: +v("weight_decay"), max_grad_norm: +v("max_grad_norm"),
      max_steps: +v("max_steps") || 0, seed: +v("seed"), neftune_alpha: +v("neftune_alpha"),
      lr_scheduler: this.lrScheduler.value, gradient_checkpointing: this.gradCkpt.value, train_on_prompt: this.trainOnPrompt.checked,
      use_rslora: this.rslora.checked, use_dora: this.dora.checked, modules_to_save: v("modules_to_save").trim(),
      packing: this.packing.checked, optimizer: this.optimizer.value, adam_beta1: +v("adam_beta1"), adam_beta2: +v("adam_beta2"),
      eval_steps: +v("eval_steps") || 0, early_stopping_patience: +v("early_stopping_patience") || 0,
      early_stopping_min_delta: +v("early_stopping_min_delta") || 0, load_best_at_end: this.loadBest.checked,
      qlora_quant_type: this.qQuant.value, qlora_double_quant: this.qDouble.checked, qlora_compute_dtype: this.qCompute.value,
    };
    if (v("learning_rate") !== "") body.learning_rate = +v("learning_rate");
    if (this.resume.value) body.resume_from = this.resume.value;
    if (this.task.value === "dpo") Object.assign(body, { task: "dpo", dpo_beta: +v("dpo_beta") });
    if (this.task.value === "distill") {
      Object.assign(body, { task: "distill", teacher_model: this.teacher.value.trim(), distill_mode: this.distillMode.value,
        temperature: +v("temperature"), kd_alpha: +v("kd_alpha"), teacher_max_new_tokens: +v("teacher_max_new_tokens") });
    }
    this.startBtn.disabled = true;
    try {
      const job = await api("/api/tuning/jobs", body);
      this.startMsg.replaceChildren(el("div", { class: "note" }, `Started job ${job.id}`));
      await this.refreshJobs();
    } catch (e) {
      this.startMsg.replaceChildren(el("div", { class: "status error" }, e.message));
    } finally {
      this.startBtn.disabled = false;
    }
  }

  async refreshJobs() {
    clearTimeout(this.timer);
    try { this.jobs = await api(`/api/tuning/jobs${this.showArchived?.checked ? "?archived=true" : ""}`); } catch { /* keep the last list */ }
    this.renderJobs();
    if (this.jobs.some((j) => j.status === "running" || j.status === "queued")) {
      this.timer = setTimeout(() => this.refreshJobs(), 2500);
    }
  }

  renderJobs() {
    if (!this.jobs.length) {
      this.jobsBox.replaceChildren(el("div", { class: "note" }, this.showArchived?.checked ? "No archived jobs." : "No tuning jobs yet."));
      return;
    }
    // "Start from" choices: checkpoints of finished jobs
    const keep = this.resume.value;
    this.resume.replaceChildren(el("option", { value: "" }, "fresh (from the base model)"),
      ...this.jobs.filter((j) => j.status === "completed" && j.checkpoints?.length).flatMap((j) =>
        j.checkpoints.map((cp) => el("option", { value: `${j.output_dir}/checkpoints/${cp}` }, `${j.id} · ${cp} (${j.config.method})`))));
    this.resume.value = keep;
    this.jobsBox.replaceChildren(...this.jobs.map((j) => this.jobCard(j)));
  }

  jobCard(j) {
    const c = j.config;
    const teaching = j.status === "running" && j.phase === "teacher";
    const pct = teaching ? Math.round((100 * j.teacher_done) / Math.max(1, j.teacher_total))
      : j.total_steps ? Math.round((100 * j.step) / j.total_steps) : 0;
    const distill = c.task === "distill";
    const elapsed = (j.finished || Date.now() / 1000) - (j.started || j.created);
    const eta = j.status === "running" && j.step > 0 ? (elapsed / j.step) * (j.total_steps - j.step) : null;
    const actions = el("div", { class: "steer-row" });
    if (j.status === "running" || j.status === "queued") {
      actions.append(el("button", { class: "btn small", onclick: async () => { await api(`/api/tuning/jobs/${j.id}/cancel`, {}); this.refreshJobs(); } }, "Cancel"));
    }
    if (j.status !== "running" && j.status !== "queued") {
      actions.append(
        el("button", { class: "btn small", onclick: async () => { await api(`/api/tuning/jobs/${j.id}/archive`, { archived: !j.archived }); this.refreshJobs(); } },
          j.archived ? "Unarchive" : "Archive"),
        el("button", { class: "btn small", onclick: () => this.deleteJob(j) }, "Delete…"));
    }
    if (j.final_model) {
      actions.append(el("button", { class: "btn small primary", onclick: () => this.ctx.openModel(j.final_model) }, "Open tuned model"));
      if (this.ctx.compare) actions.append(el("button", { class: "btn small", onclick: () => this.ctx.compare(c.base_model, j.final_model) }, "Compare with base"));
    }
    const card = el("div", { class: "tune-job" },
      el("div", { class: "tune-job-head" },
        el("span", { class: `tune-chip ${j.status}` }, STATUS[j.status] || j.status),
        el("strong", { class: "mono" }, j.id),
        el("span", { class: "muted" }, distill
          ? `${c.teacher_model} → ${c.base_model} · distillation (${c.distill_mode === "logits" ? "logit matching" : "teacher answers"}) · ${c.method.toUpperCase()} · ${c.epochs} epoch(s)`
          : `${c.base_model} · ${c.method.toUpperCase()} · ${c.epochs} epoch(s)`)),
      teaching ? el("div", { class: "note" }, `Teacher answering prompts: ${j.teacher_done}/${j.teacher_total}`) : null,
      el("div", { class: "tune-progress" }, el("span", { style: `width:${pct}%` })),
      el("div", { class: "note" }, [
        `step ${j.step}/${j.total_steps || "?"}`, j.epoch ? `epoch ${j.epoch.toFixed(2)}` : null,
        j.tokens_per_s ? `${j.tokens_per_s.toLocaleString()} tokens/s` : null, j.device ? j.device.toUpperCase() : null,
        j.trainable_params ? `${this.ctx.fmtCount(j.trainable_params)} trainable of ${this.ctx.fmtCount(j.total_params)}` : null,
        j.qlora_backend ? `QLoRA: ${j.qlora_backend}` : null,
        j.memory_mb ? `${j.memory_mb.toLocaleString()} MB of weights in memory` : null,
        j.num_train ? `${j.num_train} examples${j.num_packed ? ` packed into ${j.num_packed} sequence${j.num_packed === 1 ? "" : "s"}` : ""}${j.num_skipped ? ` (${j.num_skipped} skipped: too long)` : ""}` : null,
        c.optimizer && c.optimizer !== "adamw" ? c.optimizer : null,
        eta ? `about ${fmtDur(eta)} left` : j.finished ? `took ${fmtDur(elapsed)}` : null,
      ].filter(Boolean).join(" · ")),
      j.error ? el("div", { class: "status error" }, j.error) : null,
      j.stopped_early ? el("div", { class: "note" }, `⏹ ${j.stopped_early}`) : null,
      j.final_from_step != null ? el("div", { class: "note" }, `Final model = the adapter from step ${j.final_from_step} (best validation loss ${j.best_val}).`) : null,
      j.status === "running" && j.phase && j.phase !== "teacher" && j.phase !== "training" ? el("div", { class: "note" }, `${j.phase}…`) : null,
      c.resume_from ? el("div", { class: "note mono" }, `resumed from ${c.resume_from.split("/").slice(-3).join("/")}`) : null,
      j.train_loss.length ? this.lossChart(j) : null,
      j.delta && j.delta.length ? this.deltaChart(j) : null,
      j.eval ? this.evalBox(j) : null,
      j.labelled_path ? el("div", { class: "note mono" }, `teacher answers: ${j.labelled_path}`) : null,
      j.final_model ? el("div", { class: "note mono" }, `final model: ${j.final_model}`) : null,
      actions);
    if (j.status === "completed" && c.method === "lora") card.append(this.compareBox(j));
    return card;
  }

  async deleteJob(j) {
    let size = "";
    try { const s = await api(`/api/tuning/jobs/${j.id}/size`); size = ` (${(s.bytes / 2 ** 20).toFixed(0)} MB)`; } catch { /* unknown */ }
    if (!confirm(`Delete job ${j.id} and all its files${size}: checkpoints, the final model and logs? This can't be undone.`)) return;
    try {
      const r = await fetch(`/api/tuning/jobs/${j.id}`, { method: "DELETE" });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || r.statusText);
      this.startMsg.replaceChildren(el("div", { class: "note" }, `Deleted ${j.id}, freed ${(d.freed_bytes / 2 ** 20).toFixed(0)} MB.`));
    } catch (e) {
      this.startMsg.replaceChildren(el("div", { class: "status error" }, e.message));
    }
    this.refreshJobs();
  }

  // ---------------- dataset explorer (DuckDB) ----------------
  async explore(d, name) {
    const box = this.explorer;
    box.replaceChildren(el("div", { class: "note" }, "Opening the dataset in DuckDB…"));
    try {
      const x = await api(`/api/tuning/datasets/${d.id}/explore?max_seq_len=${+this.f.max_seq_len.value || 1024}`);
      const sql = el("textarea", { class: "steer-text mono", rows: 3, spellcheck: "false" });
      sql.value = x.presets["First rows"];
      const out = el("div");
      const run = async () => {
        out.replaceChildren(el("div", { class: "note" }, "Running…"));
        try {
          const r = await api(`/api/tuning/datasets/${d.id}/query`, { sql: sql.value });
          out.replaceChildren(this.sqlTable(r));
        } catch (e) { out.replaceChildren(el("div", { class: "status error" }, e.message)); }
      };
      sql.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); });
      const cols = (t) => x.tables[t].map(([c, ty]) => `${c} ${ty.toLowerCase()}`).join(", ");
      box.replaceChildren(el("div", { class: "tune-sql" },
        el("div", { class: "section-title" }, `Explore ${name} with SQL (DuckDB) · ${x.examples.toLocaleString()} examples`),
        this.sqlTable(x.summary),
        el("div", { class: "note mono" }, `examples(${cols("examples")})`),
        el("div", { class: "note mono" }, `raw(${cols("raw")})`),
        el("div", { class: "steer-row" }, Object.entries(x.presets).map(([k, q]) =>
          el("button", { class: "chip", onclick: () => { sql.value = q; run(); } }, k))),
        sql,
        el("div", { class: "steer-row" }, el("button", { class: "btn primary small", onclick: run }, "Run query"),
          el("span", { class: "note" }, "⌘/Ctrl+Enter · read-only: only this dataset is visible · up to 500 rows")),
        out));
      run();
    } catch (e) {
      box.replaceChildren(el("div", { class: "status error" }, e.message));
    }
  }

  sqlTable(r) {
    const fmt = (v) => (v === null ? "∅" : typeof v === "string" && v.length > 160 ? v.slice(0, 160) + "…" : String(v));
    return el("div", { class: "lens-wrap tune-sql-res" },
      el("table", { class: "data" },
        el("thead", {}, el("tr", {}, r.columns.map((c) => el("th", {}, c)))),
        el("tbody", {}, r.rows.map((row) => el("tr", {}, row.map((v) => el("td", { class: typeof v === "number" ? "r num" : "", title: typeof v === "string" && v.length > 160 ? v.slice(0, 2000) : null }, fmt(v))))))),
      el("div", { class: "note" }, `${r.rows.length} row(s)${r.truncated ? " (first 500)" : ""} · ${r.seconds}s`));
  }

  lossChart(j) {
    const width = Math.max(420, Math.min(900, this.c.clientWidth - 80)), height = 170;
    const m = { l: 46, r: 12, t: 10, b: 24 };
    const pw = width - m.l - m.r, ph = height - m.t - m.b;
    const tr = j.train_loss, va = j.val_loss;
    const maxStep = Math.max(j.total_steps || 1, ...tr.map((d) => d[0]));
    const all = tr.map((d) => d[1]).concat(va.map((d) => d[1]));
    const lo = Math.min(...all) * 0.95, hi = Math.max(...all) * 1.02;
    const x = (s) => m.l + (s / maxStep) * pw, y = (v) => m.t + ph - ((v - lo) / (hi - lo || 1)) * ph;
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Training and validation loss" });
    for (const t of [lo, (lo + hi) / 2, hi]) {
      svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: y(t), y2: y(t), class: "grid-line" }));
      svg.append(svText(m.l - 6, y(t) + 4, t.toFixed(2), { "text-anchor": "end", class: "num" }));
    }
    svg.append(svText(m.l, height - 6, "0", { class: "num" }), svText(width - m.r, height - 6, `step ${maxStep}`, { "text-anchor": "end", class: "num" }));
    const line = (pts, color) => {
      const p = sv("polyline", { points: pts.map((d) => `${x(d[0])},${y(d[1])}`).join(" "), fill: "none", "stroke-width": 2, "stroke-linejoin": "round" });
      p.style.stroke = color;
      return p;
    };
    svg.append(line(tr, "var(--k-embedding)"));
    if (va.length) {
      svg.append(line(va, "var(--k-attention)"));
      for (const d of va) {
        const c = sv("circle", { cx: x(d[0]), cy: y(d[1]), r: 4 });
        c.style.fill = "var(--k-attention)";
        c.style.stroke = "var(--surface-1)";
        c.style.strokeWidth = "2";
        svg.append(c);
      }
    }
    const cross = sv("line", { y1: m.t, y2: m.t + ph, class: "axis-line", visibility: "hidden" });
    svg.append(cross);
    const hit = sv("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect();
      const step = ((e.clientX - b.left - m.l) / pw) * maxStep;
      const near = tr.reduce((a, d) => (Math.abs(d[0] - step) < Math.abs(a[0] - step) ? d : a), tr[0]);
      cross.setAttribute("x1", x(near[0])); cross.setAttribute("x2", x(near[0])); cross.setAttribute("visibility", "visible");
      const rows = [{ color: "var(--k-embedding)", value: near[1].toFixed(4), label: j.kd_loss?.length ? "training loss (KL + CE mix)" : c.task === "dpo" ? "DPO loss" : "training loss" }];
      const ra = (j.reward_acc || []).find((d) => d[0] === near[0]);
      if (ra) rows.push({ value: `${(ra[1] * 100).toFixed(0)}%`, label: "pairs where chosen beats rejected" });
      const kd = (j.kd_loss || []).find((d) => d[0] === near[0]);
      if (kd) rows.push({ value: kd[1].toFixed(4), label: "KL to teacher" });
      const v = va.filter((d) => d[0] <= near[0]).pop();
      if (v) rows.push({ color: "var(--k-attention)", value: v[1].toFixed(4), label: `validation (epoch ${v[2]})` });
      this.ctx.tip.show(`step ${near[0]}`, rows);
      this.ctx.tip.place(e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); this.ctx.tip.hide(); });
    svg.append(hit);
    const legend = el("div", { class: "legend", style: "justify-content:flex-start;margin:6px 0 2px" },
      el("span", { class: "legend-item" }, el("span", { style: "width:14px;height:0;border-top:2px solid var(--k-embedding)" }), j.kd_loss?.length ? "training loss (KL + CE mix)" : "training loss"),
      va.length ? el("span", { class: "legend-item" }, el("span", { style: "width:14px;height:0;border-top:2px solid var(--k-attention)" }), "validation loss (per epoch)") : null);
    return el("div", {}, legend, svg);
  }

  evalBox(j) {
    const e = j.eval;
    const lines = [];
    if (e.base_perplexity != null && e.final_perplexity != null) {
      lines.push(el("div", {}, el("strong", {}, `Validation perplexity ${e.base_perplexity} → ${e.final_perplexity}`),
        el("span", { class: "muted" }, " (base → tuned, lower is better)")));
    }
    if (j.reward_acc?.length) {
      const last = j.reward_acc[j.reward_acc.length - 1][1];
      lines.push(el("div", {}, el("strong", {}, `Chosen answer preferred in ${(last * 100).toFixed(0)}% of training pairs`), el("span", { class: "muted" }, " (starts at 50%)")));
    }
    const rows = (e.samples || []).map((s) => el("tr", {},
      el("td", {}, s.prompt), el("td", {}, s.reference ?? "–"), el("td", {}, s.base), el("td", {}, s.tuned)));
    return el("div", { class: "tune-eval" },
      el("div", { class: "section-title", style: "margin-top:8px" }, "Evaluation"), ...lines,
      rows.length ? el("table", { class: "data eval-table" },
        el("thead", {}, el("tr", {}, ["Prompt", "Reference", "Base model", "Tuned model"].map((h) => el("th", {}, h)))),
        el("tbody", {}, rows)) : null);
  }

  deltaChart(j) {
    // average relative LoRA change per transformer block
    const byLayer = new Map();
    for (const d of j.delta) {
      const mm = d.module.match(/\.(\d+)\./);
      const k = mm ? +mm[1] : -1;
      if (!byLayer.has(k)) byLayer.set(k, []);
      byLayer.get(k).push(d);
    }
    const layers = [...byLayer.keys()].filter((k) => k >= 0).sort((a, b) => a - b);
    if (!layers.length) return null;
    const vals = layers.map((k) => byLayer.get(k).reduce((s, d) => s + d.relative_change, 0) / byLayer.get(k).length);
    const width = Math.max(420, Math.min(900, this.c.clientWidth - 80)), height = 140;
    const m = { l: 52, r: 8, t: 8, b: 22 };
    const pw = width - m.l - m.r, ph = height - m.t - m.b;
    const max = Math.max(...vals, 1e-9);
    const slot = pw / layers.length, bw = Math.max(2, Math.min(22, slot - 2));
    const svg = sv("svg", { width, height, role: "img", "aria-label": "Weight change per layer" });
    svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: m.t + ph, y2: m.t + ph, class: "axis-line" }));
    svg.append(svText(m.l - 6, m.t + 8, (max * 100).toFixed(2) + "%", { "text-anchor": "end", class: "num" }));
    layers.forEach((k, i) => {
      const h = (vals[i] / max) * ph, x = m.l + i * slot + (slot - bw) / 2, yy = m.t + ph - h, r = Math.min(4, bw / 2, h);
      const p = sv("path", { d: `M${x},${yy + h}V${yy + r}Q${x},${yy} ${x + r},${yy}H${x + bw - r}Q${x + bw},${yy} ${x + bw},${yy + r}V${yy + h}Z` });
      p.style.fill = "var(--accent)";
      svg.append(p);
      if (i % Math.ceil(layers.length / 16) === 0) svg.append(svText(x + bw / 2, height - 6, String(k), { "text-anchor": "middle", class: "num" }));
      const hit = sv("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ph, fill: "transparent", class: "mark" });
      hit.addEventListener("pointermove", (e) => {
        const top = [...byLayer.get(k)].sort((a, b) => b.relative_change - a.relative_change).slice(0, 4);
        this.ctx.tip.show(`layer ${k} · average ${(vals[i] * 100).toFixed(3)}%`,
          top.map((d) => ({ value: `${(d.relative_change * 100).toFixed(3)}%`, label: d.module.split(".").slice(-2).join(".") })));
        this.ctx.tip.place(e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", () => this.ctx.tip.hide());
      svg.append(hit);
    });
    return el("div", {}, el("div", { class: "section-title", style: "margin-top:8px" }, "How much tuning changed each layer"),
      el("div", { class: "note" }, "Size of the LoRA update relative to the original weights (‖B·A·scale‖ / ‖W‖), averaged per layer."), svg);
  }

  compareBox(j) {
    const prompt = el("input", { class: "tune-input wide", placeholder: "Ask both models the same question…" });
    const out = el("div", { class: "steer-out" });
    const prev = this.compareOut.get(j.id);
    if (prev) out.replaceChildren(...prev);
    const btn = el("button", { class: "btn small", onclick: async () => {
      btn.disabled = true;
      try {
        const r = await api(`/api/tuning/jobs/${j.id}/compare`, { prompt: prompt.value, max_new_tokens: 80 });
        const cards = [
          el("div", { class: "steer-card" }, el("div", { class: "section-title" }, "Base model"), el("div", { class: "steer-gen" }, r.base)),
          el("div", { class: "steer-card steered" }, el("div", { class: "section-title" }, "Tuned model"), el("div", { class: "steer-gen" }, r.tuned))];
        this.compareOut.set(j.id, cards);
        out.replaceChildren(...cards);
      } catch (e) {
        out.replaceChildren(el("div", { class: "status error" }, e.message));
      } finally { btn.disabled = false; }
    } }, "Compare base vs tuned");
    return el("div", { class: "tune-compare" }, el("div", { class: "steer-row" }, prompt, btn), out);
  }
}
