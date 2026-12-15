// modelViz-llm frontend: plain ES module, no build step.
// Draws the module graph (HTML boxes), the traced data-flow graph (SVG, dataflow.js),
// the parameter charts (SVG) and weight heatmaps (canvas).

import { DataflowView } from "./dataflow.js";
import { SteeringView } from "./steering.js";
import { TuningView } from "./tuning.js";
import { CompareView } from "./compare.js";
import { MergeView } from "./merge.js";
import { FileBrowser } from "./filebrowser.js";
import { ActivationsView } from "./activations.js";
import { ExperimentsDialog } from "./experiments.js";
import { getRemote, showRemoteDialog } from "./remote.js";

const KINDS = ["embedding", "attention", "mlp", "norm", "head", "other", "ssm", "activation"];
const KIND_LABEL = {
  embedding: "Embedding", attention: "Attention", mlp: "MLP / FFN", norm: "Norm",
  head: "Head / output", other: "Other", ssm: "State space (SSM)", activation: "Activation", block: "Block", mixed: "Group",
};
// Sequential blue ramp, steps 100 -> 700 (low -> high magnitude on light surfaces).
const SEQ_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
  "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
// Output projections are drawn below the parallel input projections (q,k,v -> o; gate,up -> down).
const OUT_PROJ = /^(o_proj|out_proj|c_proj|down_proj|wo|w2|dense_4h_to_h|attn_output|ffn_down)$/i;

const $ = (sel) => document.querySelector(sel);
const enc = encodeURIComponent;

const state = {
  source: null, tree: null, summary: null,
  byPath: new Map(), parent: new Map(),
  selected: null, expanded: new Set(), treeOpen: new Set(),
  zoom: 1, tensorCache: new Map(), detailToken: 0, tab: "graph",
  flow: null, flowView: null, flowLoading: false, steerView: null, tuneView: null, compareView: null, mergeView: null, actView: null,
};

// ---------------------------------------------------------------------------
// DOM helpers (all text goes through textContent - names come from model files)
// ---------------------------------------------------------------------------
function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}
const SVGNS = "http://www.w3.org/2000/svg";
function sv(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function svgText(x, y, text, attrs = {}) {
  const t = sv("text", { x, y, ...attrs });
  t.textContent = text;
  return t;
}
const kindColor = (k) => `var(--k-${k || "other"})`;
const isDark = () => {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
};

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
function fmtCount(n) {
  if (n === null || n === undefined) return "—";
  const a = Math.abs(n);
  if (a >= 1e12) return (n / 1e12).toFixed(2) + "T";
  if (a >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e8 ? 0 : 1) + "M";
  if (a >= 1e3) return (n / 1e3).toFixed(a >= 1e5 ? 0 : 1) + "K";
  return String(n);
}
function fmtBytes(b) {
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(b >= 100 || i === 0 ? 0 : 1)} ${u[i]}`;
}
const fmtShape = (sh) => (sh.length ? sh.join(" × ") : "scalar");
function fmtFloat(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}
const pct = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toFixed(2)) + "%";

// ---------------------------------------------------------------------------
// Tree helpers
// ---------------------------------------------------------------------------
const isTensor = (n) => !!n.tensor;
const isWeightless = (n) => !!n.weightless;            // activation functions, rotary embeddings, ...
const isModuleLeaf = (n) => !!n.children && n.children.length > 0 && n.children.every(isTensor);
const compCache = new WeakMap();
function composition(n) {
  if (compCache.has(n)) return compCache.get(n);
  const acc = {};
  const walk = (x) => {
    if (isTensor(x)) acc[x.kind] = (acc[x.kind] || 0) + x.params;
    else if (x.children) x.children.forEach(walk);
  };
  walk(n);
  compCache.set(n, acc);
  return acc;
}
function tensorsOf(n) {
  const out = [];
  const walk = (x) => (isTensor(x) ? out.push(x) : (x.children || []).forEach(walk));
  walk(n);
  return out;
}
/** The main stack of repeated blocks: among the outermost repeated lists, the one holding the most
 *  parameters (a multimodal model's language model, not a small projector list higher up the tree). */
function findRepeated(n) {
  let best = null;
  const queue = [n];
  while (queue.length) {
    const x = queue.shift();
    if (x.repeated && x.path !== "") {
      if (!best || x.params > best.params) best = x;
      continue;                       // lists inside a repeated block (T5 sub-layers, MoE experts) don't count
    }
    if (x.children) queue.push(...x.children);
  }
  return best;
}
function index(node, parent = null) {
  state.byPath.set(node.path, node);
  if (parent) state.parent.set(node.path, parent.path);
  (node.children || []).forEach((c) => index(c, node));
}

// ---------------------------------------------------------------------------
// Tooltip
// ---------------------------------------------------------------------------
const tip = $("#tooltip");
function showTip(title, rows) {
  tip.replaceChildren();
  if (title) tip.append(el("div", { class: "tt-label" }, title));
  for (const r of rows) {
    tip.append(el("div", { class: "tt-row" },
      r.color ? el("span", { class: "tt-key", style: `background:${r.color}` }) : null,
      el("span", { class: "tt-value" }, r.value),
      r.label ? el("span", { class: "tt-label" }, r.label) : null));
  }
  tip.style.display = "block";
}
function placeTip(x, y) {
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let left = x + 14, top = y + 14;
  if (left + w > innerWidth - 8) left = x - w - 14;
  if (top + h > innerHeight - 8) top = y - h - 14;
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top = `${Math.max(4, top)}px`;
}
const hideTip = () => (tip.style.display = "none");
/** fn(event|null) -> [title, rows] */
function bindTip(target, fn) {
  target.addEventListener("pointermove", (e) => {
    const res = fn(e);
    if (!res) return hideTip();
    showTip(...res);
    placeTip(e.clientX, e.clientY);
  });
  target.addEventListener("pointerleave", hideTip);
  target.addEventListener("focus", () => {
    const res = fn(null);
    if (!res) return;
    showTip(...res);
    const b = target.getBoundingClientRect();
    placeTip(b.right, b.top);
  });
  target.addEventListener("blur", hideTip);
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
function setStatus(msg, error = false) {
  const s = $("#status");
  s.textContent = msg || "";
  s.classList.toggle("error", error);
}

async function loadModel(src) {
  src = src.trim();
  if (!src) return;
  $("#source-input").value = src;
  document.getElementById("hub-results")?.replaceChildren();
  setStatus(`Loading ${src} … (reading weight headers only)`);
  document.querySelector(".layout").classList.add("loading");
  let data;
  try {
    const r = await fetch(`/api/model?source=${enc(src)}`);
    data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
  } catch (e) {
    setStatus(e.message, true);
    document.querySelector(".layout").classList.remove("loading");
    return;
  }
  document.querySelector(".layout").classList.remove("loading");
  Object.assign(state, {
    source: src, tree: data.tree, summary: data.summary,
    byPath: new Map(), parent: new Map(), selected: null,
    expanded: new Set(), treeOpen: new Set(), tensorCache: new Map(),
    flow: null, flowView: null, flowLoading: false, steerView: null,
  });
  state.tuneView?.destroy();
  state.tuneView = null;
  state.compareView = null;
  state.mergeView = null;
  state.actView = null;
  index(state.tree);
  // open the tree down to the first level of interest
  state.tree.children.forEach((c) => state.treeOpen.add(c.path));
  history.replaceState(null, "", `?source=${enc(src)}`);
  setStatus(`${data.summary.num_tensors} tensors in ${data.summary.files.length} file(s) · ${data.summary.source_kind}`);

  renderSummary();
  renderLegend();
  renderTree();
  renderGraph();
  $("#charts").replaceChildren();
  $("#flow").replaceChildren();
  $("#steer").replaceChildren();
  $("#tune").replaceChildren();
  $("#compare").replaceChildren();
  $("#merge").replaceChildren();
  $("#act").replaceChildren();
  if (state.tab === "params") renderCharts();
  if (state.tab === "act") renderAct();
  if (state.tab === "compare") renderCompare();
  if (state.tab === "merge") renderMerge();
  if (state.tab === "tune") renderTune();
  if (state.tab === "steer") renderSteer();
  if (state.tab === "flow") renderFlow();
  select("", { from: "load" });
}

// ---------------------------------------------------------------------------
// Summary tiles + legend
// ---------------------------------------------------------------------------
function renderSummary() {
  const s = state.summary, c = s.config;
  const rep = findRepeated(state.tree);
  const comp = composition(state.tree);
  const heads = c.num_heads
    ? (c.num_kv_heads && c.num_kv_heads !== c.num_heads ? `${c.num_heads} (KV ${c.num_kv_heads})` : c.num_heads)
    : null;
  const tiles = [
    ["Parameters", fmtCount(s.total_params)],
    ...(s.quantization ? [["Stored as", `${s.quantization.label}`]] : []),
    ...(s.breakdown?.buffers ? [["Buffers (non-trainable)", fmtCount(s.breakdown.buffers)]] : []),
    ...(s.breakdown?.quantization ? [["Quantisation data (scales…)", fmtCount(s.breakdown.quantization)]] : []),
    ...(s.breakdown?.unused ? [["Not used by this architecture", `${fmtCount(s.breakdown.unused)} (${s.breakdown.unused_count} tensors)`]] : []),
    ["Layers", c.num_layers ?? (rep ? rep.children.length : null)],
    ["Hidden size", c.hidden_size?.toLocaleString()],
    ["Attention heads", heads],
    ["FFN size", c.intermediate_size?.toLocaleString()],
    ["Vocab", c.vocab_size?.toLocaleString()],
    ["Context", c.context_length?.toLocaleString()],
    ["Weights", `${fmtBytes(s.total_bytes)}`],
    ["Dtype", Object.keys(s.params_by_dtype).join(", ")],
    ["Activation", c.activation],
    ["Pooling", c.pooling],
    ["Embedding size", c.embedding_dim?.toLocaleString()],
  ];
  if (c.tie_word_embeddings && !comp.head) tiles.push(["LM head", "tied to embedding"]);
  const box = $("#summary");
  box.replaceChildren(
    ...tiles.filter(([, v]) => v !== null && v !== undefined && v !== "").map(([l, v]) =>
      el("div", { class: "tile" }, el("div", { class: "label" }, l), el("div", { class: "value num" }, v))),
    el("div", { class: "tile wide" },
      el("div", { class: "label" }, "Architecture"),
      el("div", { class: "value" }, (c.architectures || []).join(", ") || c.model_type || "unknown (no config.json)")),
  );
}

function renderLegend() {
  const comp = composition(state.tree);
  $("#legend").replaceChildren(...KINDS.filter((k) => comp[k]).map((k) =>
    el("span", { class: "legend-item" }, el("span", { class: "swatch", style: `background:${kindColor(k)}` }), KIND_LABEL[k])));
}

// ---------------------------------------------------------------------------
// Module tree (left panel)
// ---------------------------------------------------------------------------
function renderTree() {
  const box = $("#tree");
  if (!state.tree) return;
  const q = $("#tree-filter").value.trim().toLowerCase();
  let matches = null;
  if (q) {
    matches = new Set();
    for (const p of state.byPath.keys()) {
      if (!p.toLowerCase().includes(q)) continue;
      for (let cur = p; cur !== undefined; cur = state.parent.get(cur)) matches.add(cur);
    }
  }
  const frag = document.createDocumentFragment();
  const walk = (node, depth) => {
    for (const c of node.children || []) {
      if (matches && !matches.has(c.path)) continue;
      const hasKids = !!c.children && c.children.length > 0;
      const open = matches ? true : state.treeOpen.has(c.path);
      const caret = el("span", { class: "caret" }, hasKids ? (open ? "▾" : "▸") : "");
      const row = el("div", {
        class: "tree-row" + (state.selected === c.path ? " selected" : ""),
        style: `padding-left:${depth * 12 + 4}px`, "data-path": c.path,
      },
        caret,
        el("span", { class: "swatch", style: `background:${kindColor(c.kind)}` }),
        el("span", { class: "tree-name mono" }, c.name),
        el("span", { class: "tree-params num" }, c.weightless ? "–" : fmtCount(c.params)));
      row.addEventListener("click", (e) => {
        if (hasKids && e.target === caret) {
          state.treeOpen.has(c.path) ? state.treeOpen.delete(c.path) : state.treeOpen.add(c.path);
          renderTree();
          return;
        }
        if (hasKids) state.treeOpen.add(c.path);
        select(c.path, { from: "tree" });
      });
      frag.append(row);
      if (hasKids && open) walk(c, depth + 1);
    }
  };
  walk(state.tree, 0);
  if (!frag.childNodes.length) frag.append(el("div", { class: "empty" }, "No matches"));
  box.replaceChildren(frag);
}

// ---------------------------------------------------------------------------
// Architecture graph (centre)
// ---------------------------------------------------------------------------
const edge = () => el("div", { class: "edge" });

function renderGraph() {
  const g = $("#graph");
  g.style.zoom = state.zoom;
  g.replaceChildren(flowOf(state.tree.children));
  markSelected();
}
function flowOf(children) {
  const flow = el("div", { class: "flow" });
  children.forEach((c, i) => { if (i) flow.append(edge()); flow.append(renderNode(c)); });
  return flow;
}
function renderNode(n) {
  if (isTensor(n)) return tensorBox(n);
  if (isWeightless(n)) return weightlessBox(n);
  if (isModuleLeaf(n)) return moduleBox(n);
  if (n.repeated) return repeatedGroup(n);
  return groupBox(n);
}
function clickSelect(elm, path) {
  elm.addEventListener("click", (e) => { e.stopPropagation(); select(path, { from: "graph" }); });
  elm.addEventListener("keydown", (e) => { if (e.key === "Enter") select(path, { from: "graph" }); });
}
function moduleBox(n) {
  const box = el("div", { class: "node", "data-path": n.path, tabindex: 0, style: `--kc:${kindColor(n.kind)}` },
    el("div", { class: "title" }, el("span", { class: "mono" }, n.name), el("span", { class: "kind" }, n.cls || KIND_LABEL[n.kind] || n.kind)),
    n.children.map((t) => el("div", { class: "tensor-line mono" }, `${t.name}  ${fmtShape(t.tensor.shape)}`)),
    el("div", { class: "params num" }, `${fmtCount(n.params)} params`));
  clickSelect(box, n.path);
  return box;
}
function weightlessBox(n) {
  const box = el("div", { class: "node weightless", "data-path": n.path, tabindex: 0, style: `--kc:${kindColor(n.kind)}` },
    el("div", { class: "title" }, el("span", { class: "mono" }, n.name), el("span", { class: "kind" }, n.cls)),
    el("div", { class: "tensor-line" }, n.kind === "activation" ? "activation function · no weights" : "no weights"));
  clickSelect(box, n.path);
  return box;
}

function tensorBox(t) {
  const box = el("div", { class: "node", "data-path": t.path, tabindex: 0, style: `--kc:${kindColor(t.kind)}` },
    el("div", { class: "title" }, el("span", { class: "mono" }, t.name), el("span", { class: "kind" }, t.tensor.dtype)),
    el("div", { class: "tensor-line mono" }, fmtShape(t.tensor.shape)),
    el("div", { class: "params num" }, `${fmtCount(t.params)} params`));
  clickSelect(box, t.path);
  return box;
}
function groupHead(n, label, caretChar, onClick) {
  const head = el("div", { class: "group-head", tabindex: 0 },
    caretChar ? el("span", { class: "caret" }, caretChar) : null,
    el("span", { class: "swatch", style: `background:${kindColor(n.kind)}` }),
    el("span", { class: "mono" }, label),
    el("span", { class: "kind muted" }, n.cls || KIND_LABEL[n.kind] || n.kind),
    el("span", { class: "params num" }, `${fmtCount(n.params)} params`));
  head.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
  head.addEventListener("keydown", (e) => { if (e.key === "Enter") onClick(); });
  return head;
}
function groupBody(n) {
  const kids = n.children;
  if (kids.length > 1 && kids.every((c) => isModuleLeaf(c) || isTensor(c) || isWeightless(c))) {
    const outs = kids.filter((c) => OUT_PROJ.test(c.name));
    const ins = kids.filter((c) => !OUT_PROJ.test(c.name));
    const wrap = el("div", { class: "flow" });
    if (ins.length) wrap.append(el("div", { class: "row" }, ins.map(renderNode)));
    if (ins.length && outs.length) wrap.append(edge());
    if (outs.length) wrap.append(el("div", { class: "row" }, outs.map(renderNode)));
    return wrap;
  }
  return flowOf(kids);
}
function groupBox(n) {
  return el("div", { class: "group", "data-path": n.path },
    groupHead(n, n.name, null, () => select(n.path, { from: "graph" })), groupBody(n));
}
function repeatedGroup(n) {
  const flow = el("div", { class: "flow" });
  n.children.forEach((b, i) => {
    if (i) flow.append(edge());
    flow.append(state.expanded.has(b.path) ? expandedBlock(b) : blockRow(b));
  });
  return el("div", { class: "group", "data-path": n.path },
    groupHead(n, `${n.name}  ×${n.children.length}`, null, () => select(n.path, { from: "graph" })), flow);
}
function blockRow(b) {
  const comp = composition(b);
  const kinds = KINDS.filter((k) => comp[k]);
  const row = el("div", { class: "block-row", "data-path": b.path, tabindex: 0 },
    el("span", { class: "caret" }, "▸"),
    el("span", { class: "bname mono" }, `block ${b.name}`),
    el("span", { class: "minibar" }, kinds.map((k) => el("span", { style: `flex:${comp[k]};background:${kindColor(k)}` }))),
    el("span", { class: "params num" }, fmtCount(b.params)));
  const open = () => { state.expanded.add(b.path); select(b.path, { from: "graph" }); renderGraph(); };
  row.addEventListener("click", (e) => { e.stopPropagation(); open(); });
  row.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
  bindTip(row, () => [`block ${b.name} — click to expand`,
    kinds.map((k) => ({ color: kindColor(k), value: fmtCount(comp[k]), label: `${KIND_LABEL[k]} · ${pct(comp[k] / b.params * 100)}` }))]);
  return row;
}
function expandedBlock(b) {
  const close = () => { state.expanded.delete(b.path); renderGraph(); };
  return el("div", { class: "group", "data-path": b.path },
    groupHead(b, `block ${b.name}`, "▾", close), groupBody(b));
}
function graphElFor(path) {
  for (let cur = path; cur !== undefined; cur = state.parent.get(cur)) {
    const found = document.querySelector(`#graph [data-path="${CSS.escape(cur)}"]`);
    if (found) return found;
  }
  return null;
}
function markSelected() {
  document.querySelectorAll("#graph .selected").forEach((e) => e.classList.remove("selected"));
  if (state.selected) graphElFor(state.selected)?.classList.add("selected");
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------
function select(path, { from } = {}) {
  state.selected = path;
  let graphDirty = false;
  for (let cur = path; cur !== undefined; cur = state.parent.get(cur)) {
    const p = state.parent.get(cur);
    if (p === undefined) break;
    state.treeOpen.add(p);
    const pn = state.byPath.get(p);
    if (pn.repeated && pn.path !== "" && cur !== path && !state.expanded.has(cur)) {
      state.expanded.add(cur);
      graphDirty = true;
    }
  }
  if (graphDirty) renderGraph(); else markSelected();
  renderTree();
  if (from !== "tree") {
    document.querySelector(`#tree [data-path="${CSS.escape(path)}"]`)?.scrollIntoView({ block: "nearest" });
  }
  if (from !== "graph" && from !== "load") {
    graphElFor(path)?.scrollIntoView({ block: "center", inline: "center", behavior: "smooth" });
  }
  state.flowView?.highlight(path);
  renderDetails(path);
}

// ---------------------------------------------------------------------------
// Details panel (right)
// ---------------------------------------------------------------------------
function kvList(pairs) {
  return el("dl", { class: "kv" }, pairs.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
}
const DETAIL_W = 350;

function renderDetails(path) {
  const n = state.byPath.get(path);
  const box = $("#details");
  const token = ++state.detailToken;
  if (!n) return box.replaceChildren(el("div", { class: "empty" }, "Select a layer or tensor"));
  const total = state.summary.total_params;
  const body = el("div", { class: "details-body" });
  body.append(
    el("div", {}, el("h2", { class: "mono" }, n.name || "model"), el("div", { class: "path mono" }, path || state.source)),
    el("div", { class: "kind-chip" }, el("span", { class: "swatch", style: `background:${kindColor(n.kind)}` }), KIND_LABEL[n.kind] || n.kind),
  );
  const pairs = isWeightless(n) ? [] : [
    ["Parameters", n.params.toLocaleString()],
    ["Share of model", pct((n.params / total) * 100)],
    ["Size", fmtBytes(n.bytes)],
  ];
  if (n.cls && !isWeightless(n)) pairs.push(["Class", n.cls]);
  if (isWeightless(n)) {
    /* activationInfo() lists class / weights / config */
  } else if (n.tensor) {
    pairs.push(["Shape", fmtShape(n.tensor.shape)], ["Dtype", n.tensor.dtype], ["Type detected by", n.kind_by]);
    if (n.tensor.key !== n.path) pairs.push(["Checkpoint key", n.tensor.key]);
  } else pairs.push(["Tensors", tensorsOf(n).length.toLocaleString()]);
  body.append(kvList(pairs));
  box.replaceChildren(body);

  if (isWeightless(n)) {
    body.append(activationInfo(n));
    return;
  }
  if (n.tensor || isModuleLeaf(n)) {
    const tensors = n.tensor ? [n] : n.children;
    const holder = el("div", {}, el("div", { class: "note" }, "Loading tensor data…"));
    if (tensors.length > 1) {
      const sel = el("select", { class: "btn small" },
        tensors.map((t) => el("option", { value: t.path }, `${t.name} — ${fmtShape(t.tensor.shape)}`)));
      sel.addEventListener("change", () => showTensor(sel.value, holder, token));
      body.append(el("div", {}, el("div", { class: "section-title" }, "Tensor"), sel));
    }
    body.append(holder);
    showTensor(tensors[0].path, holder, token);
    const steerable = ["huggingface", "local-safetensors"].includes(state.summary.source_kind) && state.summary.raw_config && Object.keys(state.summary.raw_config).length;
    if (steerable) {
      const t = n.tensor ? n : tensors.find((x) => x.name === "weight") || tensors[0];
      body.append(el("button", { class: "btn small", onclick: () => {
        document.querySelector('.tab-btn[data-tab="steer"]').click();
        state.steerView?.prefillTensor(t.tensor.key);
      } }, "Edit this tensor (Steering tab)"));
    }
  } else {
    const items = n.children.map((c) => ({
      label: c.name, value: c.params, color: kindColor(c.kind), path: c.path,
      sub: pct((c.params / n.params) * 100),
    }));
    body.append(el("div", {},
      el("div", { class: "section-title" }, "Parameters by child"),
      hbarChart(items, { width: DETAIL_W, labelW: 120, maxItems: 40 })));
  }
}

// ---------------------------------------------------------------------------
// Activation functions: what they compute, with a plot of the curve
// ---------------------------------------------------------------------------
const erf = (x) => {   // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
};
const ACT_FNS = {
  silu: { label: "SiLU / Swish", formula: "x · sigmoid(x)", f: (x) => x / (1 + Math.exp(-x)) },
  gelu: { label: "GELU", formula: "x · Φ(x)  (Φ = standard normal CDF)", f: (x) => 0.5 * x * (1 + erf(x / Math.SQRT2)) },
  gelu_tanh: { label: "GELU (tanh approximation)", formula: "0.5x · (1 + tanh(√(2/π)(x + 0.044715x³)))",
    f: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))) },
  relu: { label: "ReLU", formula: "max(0, x)", f: (x) => Math.max(0, x) },
  tanh: { label: "tanh", formula: "tanh(x)", f: Math.tanh },
  sigmoid: { label: "Sigmoid", formula: "1 / (1 + e^−x)", f: (x) => 1 / (1 + Math.exp(-x)) },
  quick_gelu: { label: "Quick GELU", formula: "x · sigmoid(1.702x)", f: (x) => x / (1 + Math.exp(-1.702 * x)) },
};
function actKey(name) {
  const s = (name || "").toLowerCase();
  if (/quick/.test(s)) return "quick_gelu";
  if (/gelu.*(tanh|new|fast|pytorch_tanh)|newgelu|fastgelu|geluTanh/i.test(name || "")) return "gelu_tanh";
  if (/gelu/.test(s)) return "gelu";
  if (/silu|swish|swiglu/.test(s)) return "silu";
  if (/relu/.test(s)) return "relu";
  if (/sigmoid/.test(s)) return "sigmoid";
  if (/tanh/.test(s)) return "tanh";
  return null;
}
function activationInfo(n) {
  const cfgAct = state.summary.config.activation;
  const key = actKey(n.cls) || (n.kind === "activation" ? actKey(cfgAct) : null);
  const box = el("div", { style: "display:flex;flex-direction:column;gap:10px" },
    kvList([["Class", n.cls], ["Weights", "none (computed on the fly)"], ...(cfgAct && n.kind === "activation" ? [["Config", `activation = ${cfgAct}`]] : [])]));
  if (n.info && Object.keys(n.info).length) {
    const what = {
      Pooling: "Turns the per-token vectors into ONE sentence vector (e.g. mean = average of all token vectors, cls = the first token's vector).",
      Normalize: "Scales the sentence vector to length 1, so cosine similarity becomes a plain dot product.",
      Dense: "A linear layer (with weights) that projects the pooled vector to the final embedding size.",
    }[n.cls];
    if (what) box.append(el("div", { class: "note" }, `Sentence-embedding stage: ${what}`));
    const shown = Object.entries(n.info).filter(([, v]) => v !== false && v !== null);
    if (shown.length) box.append(kvList(shown.map(([k, v]) => [k, String(v)])));
  }
  if (/rotary/i.test(n.cls)) {
    box.append(el("div", { class: "note" }, "Rotary position embedding: rotates each query / key vector by an angle that depends on the token's position, so attention can tell tokens' relative distance. It has no trainable weights (see the Data flow tab for where it's applied)."));
  }
  if (!key) return box;
  const A = ACT_FNS[key];
  const width = DETAIL_W, height = 180, m = { l: 46, r: 8, t: 8, b: 22 }, pw = width - m.l - m.r, ph = height - m.t - m.b;
  const xs = Array.from({ length: 161 }, (_, i) => -4 + (8 * i) / 160), ys = xs.map(A.f);
  const lo = Math.min(-1, ...ys), hi = Math.max(1, ...ys);
  const X = (x) => m.l + ((x + 4) / 8) * pw, Y = (y) => m.t + ph - ((y - lo) / (hi - lo)) * ph;
  const svg = sv("svg", { width, height, role: "img", "aria-label": `${A.label} curve` });
  svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: Y(0), y2: Y(0), class: "axis-line" }), sv("line", { x1: X(0), x2: X(0), y1: m.t, y2: m.t + ph, class: "axis-line" }));
  for (const t of [lo, hi]) svg.append(svgText(m.l - 6, Y(t) + 4, fmtFloat(t), { "text-anchor": "end", class: "num" }));
  svg.append(svgText(m.l, height - 6, "−4", { class: "num" }), svgText(width - m.r, height - 6, "4", { "text-anchor": "end", class: "num" }));
  const line = sv("polyline", { points: xs.map((x, i) => `${X(x)},${Y(ys[i])}`).join(" "), fill: "none", "stroke-width": 2 });
  line.style.stroke = `var(--k-activation)`;
  svg.append(line);
  const hit = sv("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
  bindTip(hit, (e) => {
    if (!e) return null;
    const b = svg.getBoundingClientRect();
    const x = -4 + ((e.clientX - b.left - m.l) / pw) * 8;
    return [`x = ${x.toFixed(2)}`, [{ value: fmtFloat(A.f(x)), label: A.label }]];
  });
  svg.append(hit);
  box.append(el("div", {}, el("div", { class: "section-title" }, `${A.label}: ${A.formula}`), svg,
    el("div", { class: "note" }, n.kind === "activation" && /mlp|ffn|feed_forward/i.test(n.path)
      ? "Applied inside the MLP between the projections (for gated MLPs: act(gate) × up). See its outputs per token in the Activations tab → MLP neurons."
      : "Applied element-wise to its input.")));
  return box;
}

// ---------- Download bar: every running Hub download (steering load, tuning, merge / compare / GGUF) ----------
const downloadBar = (() => {
  const box = el("div", { class: "dl-bar", role: "status", "aria-live": "polite", hidden: true });
  document.body.append(box);
  const last = new Map();      // spec -> {bytes, t} for the speed
  async function poll() {
    let list = [];
    try { list = (await (await fetch("/api/downloads")).json()).downloads || []; } catch { /* server restarting */ }
    box.hidden = !list.length;
    box.replaceChildren(...list.map((d) => {
      const prev = last.get(d.spec), now = Date.now();
      const speed = prev && now > prev.t ? (d.bytes - prev.bytes) / ((now - prev.t) / 1000) : 0;
      last.set(d.spec, { bytes: d.bytes, t: now });
      const pctTxt = d.fraction != null ? ` · ${Math.round(d.fraction * 100)}%` : "";
      const bar = el("div", { class: "dl-track" }, el("div", { class: "dl-fill", style: `width:${Math.round((d.fraction ?? 0) * 100)}%` }));
      const btn = el("button", { class: "btn small", onclick: async () => {
        btn.disabled = true;
        btn.textContent = "Cancelling…";
        await fetch("/api/downloads/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ spec: d.spec }) });
      } }, "Cancel");
      return el("div", { class: "dl-item" },
        el("div", { class: "dl-head" }, el("strong", {}, d.label), btn),
        el("div", { class: "mono dl-spec" }, d.spec),
        bar,
        el("div", { class: "note" }, `${fmtBytes(d.bytes)}${d.total ? ` of ${fmtBytes(d.total)}` : ""}${pctTxt}` +
          `${speed > 0 ? ` · ${fmtBytes(speed)}/s` : ""} · ${Math.round(d.seconds)}s · partial files are kept, so a restart resumes`));
    }));
    setTimeout(poll, list.length ? 1000 : 3000);
  }
  poll();
  return box;
})();

async function showTensor(path, holder, token, full = false) {
  const node = state.byPath.get(path);
  const cacheKey = `${path}|${full ? "full" : "preview"}`;
  let st = state.tensorCache.get(cacheKey) || (!full && state.tensorCache.get(`${path}|full`));
  if (!st) {
    // tell the user what is happening while it downloads (big tensors over a slow connection)
    const remote = state.summary.source_kind === "huggingface";
    const total = node?.bytes || 0;
    const fetching = remote ? Math.min(total, full ? 128 * 2 ** 20 : 8 * 2 ** 20) : total;
    const msg = el("span", { class: "note" });
    const ctrl = new AbortController();
    const cancelBtn = el("button", { class: "btn small", onclick: () => ctrl.abort() }, "Cancel");
    const t0 = Date.now();
    const tick = () => {
      const secs = Math.round((Date.now() - t0) / 1000);
      msg.textContent = remote
        ? `Downloading ${fmtBytes(fetching)}${fetching < total ? ` of ${fmtBytes(total)}` : ""} from Hugging Face… ${secs}s`
        : `Reading ${fmtBytes(total)} from disk… ${secs}s`;
    };
    tick();
    const timer = setInterval(tick, 1000);
    holder.replaceChildren(el("div", { class: "steer-row", style: "margin:0" }, msg, cancelBtn));
    try {
      const key = node?.tensor?.key ?? path;
      const r = await fetch(`/api/tensor?source=${enc(state.source)}&name=${enc(key)}${full ? "&full=true" : ""}`, { signal: ctrl.signal });
      st = await r.json();
      if (!r.ok) throw new Error(st.detail || r.statusText);
      state.tensorCache.set(cacheKey, st);
    } catch (e) {
      if (token !== state.detailToken) return;
      if (e.name === "AbortError") {
        holder.replaceChildren(el("div", { class: "steer-row", style: "margin:0" },
          el("span", { class: "note" }, "Download cancelled."),
          el("button", { class: "btn small", onclick: () => showTensor(path, holder, token, full) }, "Try again")));
      } else {
        holder.replaceChildren(el("div", { class: "status error" }, e.message));
      }
      return;
    } finally {
      clearInterval(timer);
    }
  }
  if (token !== state.detailToken) return;
  holder.classList.remove("loading");
  const view = tensorView(st);
  if (st.can_load_more) {
    view.prepend(el("div", { class: "steer-row", style: "margin:0" },
      el("span", { class: "note" }, `Quick preview: the first ${st.loaded_shape[0].toLocaleString()} of ${st.shape[0].toLocaleString()} rows.`),
      el("button", { class: "btn small", onclick: () => showTensor(path, holder, token, true) },
        `Load all rows (${fmtBytes(Math.min(st.total_bytes, 128 * 2 ** 20))})`)));
  }
  holder.replaceChildren(view);
}

function tensorView(st) {
  const wrap = el("div", { style: "display:flex;flex-direction:column;gap:14px" });
  if (st.count === undefined || st.mean === undefined) {
    wrap.append(el("div", { class: "note" }, "No finite values in this tensor."));
    return wrap;
  }
  const pairs = [
    ["Mean", fmtFloat(st.mean)], ["Std", fmtFloat(st.std)],
    ["Min", fmtFloat(st.min)], ["Max", fmtFloat(st.max)],
    ["Mean |w|", fmtFloat(st.abs_mean)], ["Zeros", pct(st.zeros_pct)],
  ];
  if (st.nonfinite) pairs.push(["NaN / Inf", st.nonfinite.toLocaleString()]);
  wrap.append(el("div", {}, el("div", { class: "section-title" }, `Statistics · ${st.dtype}`), kvList(pairs)));
  if (st.decoded) wrap.append(el("div", { class: "note" }, st.decoded));
  wrap.append(el("div", { class: "note" }, st.backend === "rust"
    ? `Computed in Rust (parallel, ${st.sampled ? "row sample" : "every element"}).`
    : "Computed with numpy."));
  if (st.sampled) {
    wrap.append(el("div", { class: "note" },
      `Large tensor: statistics use the first ${st.loaded_shape[0].toLocaleString()} of ${st.shape[0].toLocaleString()} rows.`));
  }
  const h = st.histogram;
  const out = h.below + h.above;
  wrap.append(el("div", {},
    el("div", { class: "section-title" }, "Value distribution"),
    el("div", { class: "note" }, `${h.counts.length} bins over the 0.1–99.9 percentile range` +
      (out ? ` · ${out.toLocaleString()} outliers outside it` : "")),
    histogramChart(h, st.count - st.nonfinite, { width: DETAIL_W })));
  if (st.heatmap) {
    const hm = st.heatmap;
    const ds = hm.row_step > 1 || hm.col_step > 1;
    wrap.append(el("div", {},
      el("div", { class: "section-title" }, "Weight magnitude map"),
      el("div", { class: "note" }, ds
        ? `RMS of ${hm.row_step}×${hm.col_step} blocks · rows = dim 0 (${hm.src_rows.toLocaleString()}), cols = remaining dims (${hm.src_cols.toLocaleString()})`
        : `|w| per element · rows = dim 0, cols = remaining dims`),
      heatmapCanvas(hm, { width: DETAIL_W, height: 260 })));
  }
  if (st.profile) {
    wrap.append(el("div", {},
      el("div", { class: "section-title" }, "Values by index"),
      el("div", { class: "note" }, st.profile.step > 1 ? `Mean with min–max band per ${st.profile.step} elements` : "Value of each element"),
      profileChart(st.profile, { width: DETAIL_W, height: 150 })));
  }
  return wrap;
}

// ---------------------------------------------------------------------------
// Charts
// ---------------------------------------------------------------------------
function hbarPath(x, y, w, h, r) {
  if (w <= 0) return "";
  r = Math.min(r, w, h / 2);
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}
function vbarPath(x, y, w, h, r) {
  if (h <= 0 || w <= 0) return "";
  r = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}
function niceTicks(max, count = 4) {
  if (max <= 0) return [0];
  const raw = max / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = 0; v <= max + step * 1e-9; v += step) ticks.push(v);
  return ticks;
}
const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

/** Horizontal bars: items = [{label, value, color, sub?, path?}] */
function hbarChart(items, { width = 500, labelW = 140, maxItems = 30 } = {}) {
  let rows = items;
  if (rows.length > maxItems) {
    const sorted = [...rows].sort((a, b) => b.value - a.value);
    const rest = sorted.slice(maxItems - 1);
    rows = [...sorted.slice(0, maxItems - 1), {
      label: `${rest.length} others`, value: rest.reduce((s, r) => s + r.value, 0), color: "var(--axis)",
    }];
  }
  const rowH = 22, barH = 12, valueW = 96, top = 4;
  const plotW = Math.max(60, width - labelW - valueW);
  const max = Math.max(...rows.map((r) => r.value), 1);
  const height = top + rows.length * rowH + 4;
  const svg = sv("svg", { width, height, role: "img", "aria-label": "Parameter count per item" });
  svg.append(sv("line", { x1: labelW, x2: labelW, y1: 0, y2: height, class: "axis-line" }));
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    const w = (r.value / max) * plotW;
    // monospace 11px is ~6.7px per character; keep a margin so the first letter is never clipped
    svg.append(svgText(labelW - 8, y + rowH / 2 + 4, truncate(r.label, Math.floor((labelW - 12) / 6.8)), { "text-anchor": "end", class: "mono" }));
    const bar = sv("path", { d: hbarPath(labelW, y + (rowH - barH) / 2, Math.max(w, 1), barH, 4) });
    bar.style.fill = r.color;
    svg.append(bar);
    svg.append(svgText(labelW + w + 6, y + rowH / 2 + 4, `${fmtCount(r.value)}${r.sub ? " · " + r.sub : ""}`, { class: "value-label" }));
    // hit target = the whole row, bigger than the bar
    const hit = sv("rect", { x: 0, y, width, height: rowH, fill: "transparent", class: "mark", tabindex: 0 });
    bindTip(hit, () => [r.label, [{ color: r.color, value: r.value.toLocaleString(), label: r.sub ? `params · ${r.sub}` : "params" }]]);
    if (r.path !== undefined) hit.addEventListener("click", () => select(r.path, { from: "chart" }));
    svg.append(hit);
  });
  return svg;
}

/** Stacked columns per block: cols = [{label, path, comp:{kind:value}, total}] */
function stackedColumns(cols, { width = 700, height = 220 } = {}) {
  const kinds = KINDS.filter((k) => cols.some((c) => c.comp[k]));
  const m = { l: 52, r: 8, t: 8, b: 40 };   // room for tick labels + the axis title below them
  const pw = width - m.l - m.r, ph = height - m.t - m.b;
  const max = Math.max(...cols.map((c) => c.total), 1);
  const ticks = niceTicks(max);
  const yMax = ticks[ticks.length - 1] || max;
  const y = (v) => m.t + ph - (v / yMax) * ph;
  const slot = pw / cols.length;
  const bw = Math.max(2, Math.min(28, slot - 2));
  const svg = sv("svg", { width, height, role: "img", "aria-label": "Parameters per block by component" });
  for (const t of ticks) {
    svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: y(t), y2: y(t), class: t ? "grid-line" : "axis-line" }));
    svg.append(svgText(m.l - 6, y(t) + 4, fmtCount(t), { "text-anchor": "end", class: "num" }));
  }
  const labelEvery = Math.ceil(cols.length / Math.max(1, Math.floor(pw / 28)));
  cols.forEach((c, i) => {
    const x = m.l + i * slot + (slot - bw) / 2;
    let acc = 0;
    const present = kinds.filter((k) => c.comp[k]);
    present.forEach((k, j) => {
      const v = c.comp[k];
      const y0 = y(acc), y1 = y(acc + v);
      acc += v;
      const hgt = Math.max(0, y0 - y1 - (j > 0 ? 2 : 0)); // 2px surface gap between segments
      const isTop = j === present.length - 1;
      const p = sv("path", { d: isTop ? vbarPath(x, y1, bw, hgt, 4) : `M${x},${y1}h${bw}v${hgt}h${-bw}Z` });
      p.style.fill = kindColor(k);
      svg.append(p);
    });
    if (i % labelEvery === 0) svg.append(svgText(x + bw / 2, height - m.b + 16, c.label, { "text-anchor": "middle", class: "num" }));
    const hit = sv("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ph, fill: "transparent", class: "mark", tabindex: 0 });
    bindTip(hit, () => [`block ${c.label} · ${fmtCount(c.total)} params`,
      [...present].reverse().map((k) => ({ color: kindColor(k), value: fmtCount(c.comp[k]), label: KIND_LABEL[k] }))]);
    hit.addEventListener("click", () => select(c.path, { from: "chart" }));
    svg.append(hit);
  });
  svg.append(svgText(m.l + pw / 2, height - 2, "block index", { "text-anchor": "middle", class: "muted" }));
  const legend = el("div", { class: "legend", style: "margin:0 0 6px;justify-content:flex-start" },
    kinds.map((k) => el("span", { class: "legend-item" }, el("span", { class: "swatch", style: `background:${kindColor(k)}` }), KIND_LABEL[k])));
  return el("div", {}, legend, svg);
}

function histogramChart(h, total, { width = 350, height = 140 } = {}) {
  const m = { l: 8, r: 8, t: 8, b: 22 };
  const pw = width - m.l - m.r, ph = height - m.t - m.b;
  const n = h.counts.length;
  const max = Math.max(...h.counts, 1);
  const lo = h.edges[0], hi = h.edges[n];
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * pw;
  const slot = pw / n;
  const svg = sv("svg", { width, height, role: "img", "aria-label": "Histogram of weight values" });
  svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: m.t + ph, y2: m.t + ph, class: "axis-line" }));
  if (lo < 0 && hi > 0) {
    svg.append(sv("line", { x1: x(0), x2: x(0), y1: m.t, y2: m.t + ph, class: "axis-line", "stroke-dasharray": "3 3" }));
    svg.append(svgText(x(0), height - 6, "0", { "text-anchor": "middle" }));
  }
  svg.append(svgText(m.l, height - 6, fmtFloat(lo), { "text-anchor": "start", class: "num" }));
  svg.append(svgText(width - m.r, height - 6, fmtFloat(hi), { "text-anchor": "end", class: "num" }));
  h.counts.forEach((c, i) => {
    const bh = (c / max) * ph;
    const bar = sv("path", { d: vbarPath(m.l + i * slot + 1, m.t + ph - bh, Math.max(1, slot - 2), bh, Math.min(4, (slot - 2) / 2)) });
    bar.style.fill = "var(--accent)";
    svg.append(bar);
    const hit = sv("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ph, fill: "transparent", class: "mark" });
    bindTip(hit, () => [`[${fmtFloat(h.edges[i])}, ${fmtFloat(h.edges[i + 1])})`,
      [{ value: c.toLocaleString(), label: `values · ${pct((c / total) * 100)}` }]]);
    svg.append(hit);
  });
  return svg;
}

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
const RAMP_RGB = SEQ_RAMP.map(hexToRgb);
function rampColor(t, dark) {
  t = Math.min(1, Math.max(0, t));
  if (dark) t = 1 - t;   // on dark surfaces low magnitude recedes into the dark end
  const pos = t * (RAMP_RGB.length - 1), i = Math.min(RAMP_RGB.length - 2, Math.floor(pos)), f = pos - i;
  const a = RAMP_RGB[i], b = RAMP_RGB[i + 1];
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
}

function heatmapCanvas(hm, { width = 350, height = 260 } = {}) {
  const { rows, cols, values } = hm;
  const scale = Math.min(width / cols, height / rows);
  const canvas = el("canvas", { class: "heatmap", width: cols, height: rows, role: "img", "aria-label": "Heatmap of weight magnitudes" });
  canvas.style.width = `${Math.max(1, cols * scale)}px`;
  canvas.style.height = `${Math.max(1, rows * scale)}px`;
  const sorted = Float32Array.from(values).sort();
  const vmax = sorted[Math.floor(sorted.length * 0.99)] || sorted[sorted.length - 1] || 1;
  const dark = isDark();
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(cols, rows);
  values.forEach((v, i) => {
    const [r, g, b] = rampColor(v / vmax, dark);
    img.data.set([r, g, b, 255], i * 4);
  });
  ctx.putImageData(img, 0, 0);
  bindTip(canvas, (e) => {
    if (!e) return null;
    const b = canvas.getBoundingClientRect();
    const c = Math.floor(((e.clientX - b.left) / b.width) * cols), r = Math.floor(((e.clientY - b.top) / b.height) * rows);
    if (c < 0 || r < 0 || c >= cols || r >= rows) return null;
    const r0 = r * hm.row_step, c0 = c * hm.col_step;
    const r1 = Math.min(hm.src_rows, r0 + hm.row_step) - 1, c1 = Math.min(hm.src_cols, c0 + hm.col_step) - 1;
    const where = `rows ${r0}${r1 > r0 ? "–" + r1 : ""}, cols ${c0}${c1 > c0 ? "–" + c1 : ""}`;
    return [where, [{ value: fmtFloat(values[r * cols + c]), label: hm.row_step * hm.col_step > 1 ? "RMS" : "|w|" }]];
  });
  const stops = SEQ_RAMP.slice();
  if (dark) stops.reverse();
  const ramp = el("div", { class: "ramp" }, el("span", { class: "num" }, "0"),
    el("span", { class: "bar", style: `background:linear-gradient(90deg, ${stops.join(",")})` }),
    el("span", { class: "num" }, `≥ ${fmtFloat(vmax)}`));
  return el("div", {}, canvas, ramp);
}

function profileChart(p, { width = 350, height = 150 } = {}) {
  const m = { l: 44, r: 8, t: 8, b: 22 };
  const pw = width - m.l - m.r, ph = height - m.t - m.b;
  const n = p.mean.length;
  const lo = Math.min(...p.min), hi = Math.max(...p.max);
  const pad = (hi - lo) * 0.05 || 0.5;
  const y0 = lo - pad, y1 = hi + pad;
  const x = (i) => m.l + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
  const y = (v) => m.t + ph - ((v - y0) / (y1 - y0)) * ph;
  const svg = sv("svg", { width, height, role: "img", "aria-label": "Values by index" });
  for (const t of [lo, (lo + hi) / 2, hi]) {
    svg.append(sv("line", { x1: m.l, x2: width - m.r, y1: y(t), y2: y(t), class: "grid-line" }));
    svg.append(svgText(m.l - 6, y(t) + 4, fmtFloat(t), { "text-anchor": "end", class: "num" }));
  }
  svg.append(svgText(m.l, height - 6, "0", { class: "num" }));
  svg.append(svgText(width - m.r, height - 6, String(p.n - 1), { "text-anchor": "end", class: "num" }));
  if (p.step > 1) {
    const band = p.max.map((v, i) => `${x(i)},${y(v)}`).concat(p.min.map((v, i) => `${x(i)},${y(v)}`).reverse());
    const poly = sv("polygon", { points: band.join(" ") });
    poly.style.fill = "var(--accent)";
    poly.style.opacity = "0.18";
    svg.append(poly);
  }
  const line = sv("polyline", { points: p.mean.map((v, i) => `${x(i)},${y(v)}`).join(" "), fill: "none", "stroke-width": 2, "stroke-linejoin": "round" });
  line.style.stroke = "var(--accent)";
  svg.append(line);
  const cross = sv("line", { y1: m.t, y2: m.t + ph, class: "axis-line", visibility: "hidden" });
  const dot = sv("circle", { r: 4, visibility: "hidden" });
  dot.style.fill = "var(--accent)";
  dot.style.stroke = "var(--surface-1)";
  dot.style.strokeWidth = "2";
  svg.append(cross, dot);
  const hit = sv("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" });
  bindTip(hit, (e) => {
    if (!e) return null;
    const b = svg.getBoundingClientRect();
    const i = Math.round(((e.clientX - b.left - m.l) / pw) * (n - 1));
    if (i < 0 || i >= n) return null;
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(p.mean[i])); dot.setAttribute("visibility", "visible");
    const a = i * p.step, z = Math.min(p.n, a + p.step) - 1;
    const rows = p.step > 1
      ? [{ value: fmtFloat(p.mean[i]), label: "mean" }, { value: fmtFloat(p.min[i]), label: "min" }, { value: fmtFloat(p.max[i]), label: "max" }]
      : [{ value: fmtFloat(p.mean[i]), label: "value" }];
    return [p.step > 1 ? `index ${a}–${z}` : `index ${a}`, rows];
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  svg.append(hit);
  return svg;
}

// ---------------------------------------------------------------------------
// Parameters tab
// ---------------------------------------------------------------------------
function card(title, sub, content) {
  return el("div", { class: "chart-card" }, el("h3", {}, title), sub ? el("p", { class: "sub" }, sub) : null, content);
}

function tensorTable(limit = 50) {
  const total = state.summary.total_params;
  const all = tensorsOf(state.tree).sort((a, b) => b.params - a.params);
  const wrap = el("div");
  const draw = (n) => {
    const tbody = el("tbody", {}, all.slice(0, n).map((t) => {
      const tr = el("tr", {},
        el("td", { class: "mono" }, t.path),
        el("td", {}, el("span", { class: "kind-chip" }, el("span", { class: "swatch", style: `background:${kindColor(t.kind)}` }), KIND_LABEL[t.kind])),
        el("td", { class: "mono" }, fmtShape(t.tensor.shape)),
        el("td", {}, t.tensor.dtype),
        el("td", { class: "r" }, t.params.toLocaleString()),
        el("td", { class: "r" }, pct((t.params / total) * 100)));
      tr.addEventListener("click", () => select(t.path, { from: "chart" }));
      return tr;
    }));
    const table = el("table", { class: "data" },
      el("thead", {}, el("tr", {}, ["Tensor", "Type", "Shape", "Dtype", "Params", "Share"].map((h, i) =>
        el("th", { class: i >= 4 ? "r" : "" }, h)))), tbody);
    wrap.replaceChildren(table);
    if (n < all.length) {
      wrap.append(el("button", { class: "btn small", style: "margin-top:8px", onclick: () => draw(all.length) },
        `Show all ${all.length.toLocaleString()} tensors`));
    }
  };
  draw(limit);
  return wrap;
}

function renderCharts() {
  const box = $("#charts");
  if (!state.tree) return;
  const width = Math.max(480, box.clientWidth - 32);
  const total = state.summary.total_params;
  const comp = composition(state.tree);
  const kindItems = KINDS.filter((k) => comp[k])
    .map((k) => ({ label: KIND_LABEL[k], value: comp[k], color: kindColor(k), sub: pct((comp[k] / total) * 100) }))
    .sort((a, b) => b.value - a.value);
  box.replaceChildren(card("Where the parameters are", "Total parameters per component type, summed over all layers",
    hbarChart(kindItems, { width: Math.min(width, 720), labelW: 110 })));

  const rep = findRepeated(state.tree);
  if (rep) {
    const cols = rep.children.map((b) => ({ label: b.name, path: b.path, comp: composition(b), total: b.params }));
    box.append(card(`Parameters per block · ${rep.path}`,
      "Each column is one block, split by component type. Equal heights mean every block has the same structure. Click a column to inspect it.",
      stackedColumns(cols, { width })));
  }
  box.append(card("All tensors by size", "Click a row to inspect its weights", tensorTable()));
}

// ---------------------------------------------------------------------------
// Data-flow tab (traced graph)
// ---------------------------------------------------------------------------
async function renderFlow() {
  const box = $("#flow");
  if (!state.tree || state.flowView || state.flowLoading) return;
  const src = state.source;
  if (!state.flow) {
    if (!state.summary.arch.available) {
      box.replaceChildren(flowUnavailable(state.summary.arch.reason));
      return;
    }
    state.flowLoading = true;
    box.replaceChildren(el("div", { class: "empty" }, "Tracing the model with torch.export … (a few seconds, no weights are loaded)"));
    let g;
    try {
      const r = await fetch(`/api/graph?source=${enc(src)}`);
      g = await r.json();
      if (!r.ok) throw new Error(g.detail || r.statusText);
    } catch (e) {
      g = { error: e.message };
    } finally {
      state.flowLoading = false;
    }
    if (state.source !== src) return;   // another model was loaded meanwhile
    state.flow = g;
  }
  if (state.flow.error) return box.replaceChildren(flowUnavailable(state.flow.error));
  state.flowView = new DataflowView(box, state.flow, {
    storageKey: state.source,          // remembers moved nodes / expanded blocks per model
    kindOf: (p) => state.byPath.get(p)?.kind,
    paramsOf: (p) => state.byPath.get(p)?.params ?? null,
    fmtCount,
    tip: { show: showTip, place: placeTip, hide: hideTip },
    onSelect: (node, isBlock) => {
      if (isBlock || (node.type === "module" && state.byPath.has(node.tree_path))) select(node.tree_path, { from: "flow" });
      else renderOpDetails(node);
    },
  });
  state.flowView.highlight(state.selected);
}

function openCompare(a, b) {
  document.querySelector('.tab-btn[data-tab="compare"]').click();
  state.compareView?.prefill(a, b);
}

function renderCompare() {
  if (!state.tree || state.compareView) return;
  state.compareView = new CompareView($("#compare"), {
    source: state.source, fmtCount, heatmap: heatmapCanvas, openModel: (p) => loadModel(p),
    tip: { show: showTip, place: placeTip, hide: hideTip },
  });
}

function renderAct() {
  if (!state.tree || state.actView) return;
  state.actView = new ActivationsView($("#act"), {
    source: state.source, summary: state.summary, fmtBytes, isDark,
    tip: { show: showTip, place: placeTip, hide: hideTip },
  });
}

function renderMerge() {
  if (!state.tree || state.mergeView) return;
  state.mergeView = new MergeView($("#merge"), { source: state.source, openModel: (p) => loadModel(p), compare: openCompare });
}

function renderTune() {
  if (!state.tree || state.tuneView) return;
  state.tuneView = new TuningView($("#tune"), {
    source: state.source, fmtCount,
    tip: { show: showTip, place: placeTip, hide: hideTip },
    openModel: (path) => loadModel(path),
    compare: openCompare,
  });
}

function renderSteer() {
  if (!state.tree || state.steerView) return;
  state.steerView = new SteeringView($("#steer"), {
    source: state.source, summary: state.summary, fmtBytes,
    tensorNames: tensorsOf(state.tree).map((t) => t.tensor.key),
    openModel: (path) => loadModel(path),
    compare: openCompare,
    tip: { show: showTip, place: placeTip, hide: hideTip },
  });
}

function flowUnavailable(reason) {
  const rc = state.summary.remote_code || {};
  let action = null;
  if (rc.needed && rc.server_allows) {
    const btn = el("button", { class: "btn primary small" }, "Run this repo's own model code");
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const r = await fetch("/api/remote_code", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source: state.source }) });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || r.statusText);
        setStatus(`Custom code enabled for ${d.repo}, pinned to commit ${d.commit.slice(0, 10)}`);
        const tab = state.tab;
        await loadModel(state.source);
        state.tab = tab;
      } catch (e) { setStatus(e.message, true); btn.disabled = false; }
    });
    action = el("div", { style: "margin-top:10px" }, btn,
      el("div", { class: "note" }, "This runs Python code from the model repository inside the Docker container, pinned to its current commit. Only enable it for repos you trust."));
  } else if (rc.needed) {
    action = el("div", { class: "note", style: "margin-top:10px" },
      "This model ships its own modelling code. Running it is only allowed when the app runs in Docker (docker compose up), so the code stays isolated in the container.");
  }
  // any checkpoint: borrow the architecture of another model (its config.json), e.g. the model a JAX / .pt /
  // GGUF checkpoint was trained or converted from
  const from = el("input", { class: "tune-input wide", spellcheck: "false", placeholder: "Hugging Face repo (org/name) or a folder with config.json" });
  const fromMsg = el("div");
  const useFrom = el("button", { class: "btn small", onclick: async () => {
    useFrom.disabled = true;
    fromMsg.replaceChildren(el("div", { class: "note" }, "Rebuilding with that architecture…"));
    try {
      const r = await fetch("/api/architecture_from", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: state.source, from_model: from.value.trim() }) });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || r.statusText);
      const tab = state.tab;
      await loadModel(state.source);
      state.tab = tab;
      document.querySelector('.tab-btn[data-tab="flow"]').click();
    } catch (e) {
      fromMsg.replaceChildren(el("div", { class: "status error" }, e.message));
      useFrom.disabled = false;
    }
  } }, "Use this architecture");
  return el("div", { class: "empty", style: "max-width:560px;margin:40px auto;text-align:left;line-height:1.6" },
    el("div", { style: "font-weight:600;color:var(--text-primary)" }, "Data flow isn't available for this model"),
    el("div", {}, reason),
    action,
    el("div", { style: "margin-top:12px" },
      el("div", { class: "note" }, "If you know which model this checkpoint is (e.g. what it was trained or converted from), use that model's architecture:"),
      el("div", { class: "steer-row" }, from, useFrom), fromMsg),
    el("div", { class: "note", style: "margin-top:8px" },
      "Graphs come from: a config.json (built-in transformers architectures), shapes of JAX Gemma checkpoints, " +
      "or a graph stored in the file (.pt2 from torch.export, .onnx). The Modules and Parameters tabs still work."));
}

function renderOpDetails(node) {
  state.detailToken++;
  const owner = node.tree_path != null ? state.byPath.get(node.tree_path) : null;
  const DESCR = {
    add: node.residual ? "Residual (skip) connection: adds the block's input back to the sub-layer output." : "Element-wise addition.",
    mul: "Element-wise multiplication (gating, scaling, or rotary embedding).",
    matmul: "Matrix multiplication (in attention: Q·Kᵀ scores, or scores·V).",
    softmax: "Softmax over the attention scores.",
    neg: "Negation (part of the rotary position embedding).",
    cat: "Concatenation (part of the rotary position embedding).",
    silu: "SiLU activation.", gelu: "GELU activation.", div: "Division (attention score scaling).",
  };
  const body = el("div", { class: "details-body" },
    el("div", {}, el("h2", { class: "mono" }, node.residual ? "residual add" : node.label),
      el("div", { class: "path mono" }, node.module || "(model input/output)")),
    el("div", { class: "kind-chip" }, node.type === "op" ? "Traced operation" : node.type === "io" ? "Graph input / output" : "Module without weights"),
    kvList([
      ...(node.type === "op" ? [["Operation", `aten.${node.label}`]] : []),
      ...(node.cls ? [[node.type === "op" ? "Inside" : "Class", node.cls]] : []),
      ...(node.shape ? [["Output shape", fmtShape(node.shape)]] : []),
    ]),
    DESCR[node.label] ? el("div", { class: "note" }, DESCR[node.label]) : null,
    owner ? el("button", { class: "btn small", onclick: () => select(owner.path, { from: "flow" }) }, `Inspect module ${owner.path}`) : null,
  );
  $("#details").replaceChildren(body);
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------
$("#load-form").addEventListener("submit", (e) => { e.preventDefault(); loadModel($("#source-input").value); });
const fileBrowser = new FileBrowser((path) => loadModel(path));

// Hugging Face search while typing (debounced; results cached on the server)
const hubList = el("datalist", { id: "hub-results" });
document.querySelector(".viz-root").append(hubList);
let hubTimer = null, hubSeq = 0;
$("#source-input").addEventListener("input", () => {
  clearTimeout(hubTimer);
  const q = $("#source-input").value.trim();
  if (q.length < 2 || q.startsWith("/") || q.startsWith("~") || q.startsWith(".")) return;
  hubTimer = setTimeout(async () => {
    const seq = ++hubSeq;
    try {
      const r = await fetch(`/api/hub/search?q=${enc(q)}`);
      const d = await r.json();
      if (seq !== hubSeq || !r.ok) return;
      const n = (x) => (x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : x >= 1e3 ? `${Math.round(x / 1e3)}K` : String(x ?? 0));
      hubList.replaceChildren(...d.models.map((m) => el("option", { value: m.id },
        [`${n(m.downloads)} downloads`, m.task, m.gated ? "gated (needs login)" : null].filter(Boolean).join(" · "))));
    } catch { /* search is a convenience */ }
  }, 300);
});
$("#open-disk").addEventListener("click", () => {
  const cur = state.source && state.source.startsWith("/") ? state.source : "";
  fileBrowser.show(cur);
});
$("#presets").addEventListener("click", (e) => { const s = e.target.dataset?.src; if (s) loadModel(s); });
$("#tree-filter").addEventListener("input", renderTree);

// ---------- Experiments: save / load / share the current setup ----------
const experimentsDialog = new ExperimentsDialog({
  source: () => state.source,
  collect: () => {
    const out = { results: {} };
    if (state.steerView) out.steering = state.steerView.getState();
    if (state.actView) Object.assign(out, state.actView.getState());
    if (state.steerView?.lastGen) out.results.steering = state.steerView.lastGen;
    const snap = state.actView?.snapshot();
    if (snap) out.results.patching = snap;
    return out;
  },
  openModel: (src) => loadModel(src),
  restore: async (exp, applied) => {
    renderSteer();
    renderAct();
    state.steerView?.setState(exp.steering, applied);
    state.actView?.setState(exp);
    document.querySelector(`.tab-btn[data-tab="${exp.patching?.clean || exp.analysis?.prompt ? "act" : "steer"}"]`).click();
  },
});
$("#experiments-btn").addEventListener("click", () => experimentsDialog.show());

// which machine / accelerator this app runs on (e.g. "Tesla T4 · 15 GB" on Colab, "Apple Silicon GPU" on a Mac)
const hwChip = $("#hw-chip");
hwChip.addEventListener("click", () => showRemoteDialog());
fetch("/api/tuning/info").then(async (r) => {
  const i = await r.json();
  if (!r.ok) throw new Error(i.detail || r.statusText);
  const dev = { cuda: "NVIDIA GPU", mps: "Apple GPU", cpu: "CPU" }[i.device] || i.device;
  hwChip.textContent = `${getRemote() ? "Remote · " : ""}${i.device === "cuda" ? i.device_name : dev} · ${i.memory_gb} GB`;
  hwChip.title = `Runs on ${i.device_name} (${i.device.toUpperCase()}), ${i.memory_gb} GB` +
    (getRemote() ? ` at ${getRemote().url}` : " on this computer") + ". Click to change.";
  hwChip.classList.toggle("remote", !!getRemote());
}).catch((e) => {
  hwChip.textContent = getRemote() ? "Remote GPU: not reachable" : "Where models run";
  hwChip.classList.add("error");
  hwChip.title = `${e.message}. Click to reconnect or switch back to this computer.`;
});

document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => {
  state.tab = b.dataset.tab;
  document.querySelectorAll(".tab-btn").forEach((x) => x.classList.toggle("active", x === b));
  $("#tab-graph").classList.toggle("hidden", state.tab !== "graph");
  $("#tab-params").classList.toggle("hidden", state.tab !== "params");
  $("#tab-flow").classList.toggle("hidden", state.tab !== "flow");
  $("#tab-steer").classList.toggle("hidden", state.tab !== "steer");
  $("#tab-tune").classList.toggle("hidden", state.tab !== "tune");
  $("#tab-compare").classList.toggle("hidden", state.tab !== "compare");
  $("#tab-merge").classList.toggle("hidden", state.tab !== "merge");
  $("#tab-act").classList.toggle("hidden", state.tab !== "act");
  if (state.tab === "act") renderAct();
  if (state.tab === "compare") renderCompare();
  if (state.tab === "merge") renderMerge();
  if (state.tab === "tune") renderTune();
  if (state.tab === "params") renderCharts();
  if (state.tab === "steer") renderSteer();
  if (state.tab === "flow") renderFlow();
}));

function setZoom(z) {
  state.zoom = Math.min(2.5, Math.max(0.2, z));
  $("#graph").style.zoom = state.zoom;
  $("#zoom-reset").textContent = `${Math.round(state.zoom * 100)}%`;
}
$("#zoom-in").addEventListener("click", () => setZoom(state.zoom * 1.2));
$("#zoom-out").addEventListener("click", () => setZoom(state.zoom / 1.2));
$("#zoom-reset").addEventListener("click", () => setZoom(1));
$("#graph-viewport").addEventListener("wheel", (e) => {
  if (!(e.ctrlKey || e.metaKey)) return;
  e.preventDefault();
  setZoom(state.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
}, { passive: false });
$("#expand-all").addEventListener("click", () => {
  if (!state.tree) return;
  const rep = findRepeated(state.tree);
  rep?.children.forEach((b) => state.expanded.add(b.path));
  renderGraph();
});
$("#collapse-all").addEventListener("click", () => { state.expanded.clear(); if (state.tree) renderGraph(); });

$("#theme-toggle").addEventListener("click", () => {
  document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  if (state.selected !== null && state.tree) renderDetails(state.selected); // canvas colours are computed in JS
});

const initial = new URLSearchParams(location.search).get("source");
if (initial) loadModel(initial);
