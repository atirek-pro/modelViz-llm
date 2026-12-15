// Traced data-flow graph view (Netron-style). Layout by dagre (vendor/dagre.min.js, MIT).
//
// The backend traces the real model with torch.export, so edges are actual tensor
// dependencies: residual connections, attention matmuls, activations, rotary embeddings.
// Transformer blocks are collapsed into one node each; expanded blocks show their ops,
// grouped into clusters per sub-module (self_attn, mlp, ...). Identical blocks reuse one
// cached layout, so even 'expand all' on a 30-layer model lays out a single block.

const SVGNS = "http://www.w3.org/2000/svg";
function sv(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function text(x, y, str, cls, anchor = "start") {
  const t = sv("text", { x, y, class: cls, "text-anchor": anchor });
  t.textContent = str;
  return t;
}
const CH = 6.6;   // approx. px per char at 11px mono
const fmtShape = (s) => (s && s.length ? s.join("×") : "");
const parentPath = (p) => (p.includes(".") ? p.slice(0, p.lastIndexOf(".")) : "");
const OP_LABEL = { add: "add", mul: "mul", matmul: "matmul", bmm: "matmul", softmax: "softmax", silu: "SiLU", gelu: "GELU", neg: "neg", cat: "concat", div: "div", rsqrt: "rsqrt", tanh: "tanh", embedding: "embedding" };

export class DataflowView {
  /**
   * ctx: { kindOf(treePath)->kind, paramsOf(treePath)->n|null, fmtCount, onSelect(node), tip:{show, place, hide} }
   */
  constructor(container, graph, ctx) {
    this.c = container;
    this.g = graph;
    this.ctx = ctx;
    this.byId = new Map(graph.nodes.map((n) => [n.id, n]));
    this.blocks = graph.blocks.map((b) => b.path).sort((a, b) => b.length - a.length);
    this.blockInfo = new Map(graph.blocks.map((b) => [b.path, b]));
    // which blocks actually contain traced nodes, in execution order
    this.blockOrder = [];
    for (const n of graph.nodes) {
      const b = this.blockOf(n.module);
      if (b && !this.blockOrder.includes(b)) this.blockOrder.push(b);
    }
    this.expanded = new Set(this.blockOrder.slice(0, 1));
    this.view = { x: 0, y: 0, k: 1 };
    this.selected = null;
    this.offsets = new Map();   // view id (or "xb:<block>" for a whole expanded block) -> {dx, dy} moved by the user
    this.storeKey = ctx.storageKey ? `modelviz.flow:${ctx.storageKey}` : null;
    this._restore();
    this._buildChrome();
    this.layout(true);
  }

  expandAll() {
    this.blockOrder.forEach((b) => this.expanded.add(b));
    this.layout(true);
  }

  _message(msg) {
    this.note.textContent = msg || this.defaultNote;
    this.note.style.color = msg ? "var(--text-primary)" : "";
  }

  blockOf(module) {
    if (!module) return null;
    for (const b of this.blocks) if (module === b || module.startsWith(b + ".")) return b;
    return null;
  }

  _buildChrome() {
    const bar = document.createElement("div");
    bar.className = "graph-toolbar";
    const mk = (label, title, fn) => {
      const b = document.createElement("button");
      b.className = "btn small";
      b.textContent = label;
      b.title = title;
      b.addEventListener("click", fn);
      bar.append(b);
      return b;
    };
    mk("−", "Zoom out", () => this.zoomBy(1 / 1.25));
    mk("Fit", "Fit to view", () => this.fit());
    mk("+", "Zoom in", () => this.zoomBy(1.25));
    const sep = document.createElement("span");
    sep.className = "muted";
    sep.textContent = "|";
    bar.append(sep);
    mk("Collapse blocks", "Show every block as one node", () => { this.expanded.clear(); this.layout(true); });
    mk("Expand all", "Expand every block", () => this.expandAll());
    this.resetBtn = mk("Reset layout", "Put every moved node back", () => { this.offsets.clear(); this.layout(); });
    this.resetBtn.disabled = true;
    const legend = document.createElement("span");
    legend.className = "legend";
    legend.style.marginLeft = "auto";
    const item = (swatchStyle, label) => {
      const s = document.createElement("span");
      s.className = "legend-item";
      const k = document.createElement("span");
      k.style.cssText = swatchStyle;
      s.append(k, document.createTextNode(label));
      legend.append(s);
    };
    item("width:16px;height:0;border-top:2px solid var(--axis)", "data flow");
    item("width:16px;height:0;border-top:2px dashed var(--accent)", "residual connection");
    bar.append(legend);
    const note = document.createElement("div");
    note.className = "note";
    note.style.cssText = "padding:4px 10px;border-bottom:1px solid var(--border)";
    this.note = note;
    const how = this.g.note || `Traced with torch.export on a weightless copy (input: 8 tokens).`;
    note.textContent = this.defaultNote = `${this.g.arch}: ${how} Click a block to expand it, a node for details. Drag nodes (or a block by its title) to move them; drag the background or scroll to pan; pinch or ⌘/Ctrl+scroll to zoom.`;
    this.vp = document.createElement("div");
    this.vp.className = "df-viewport";
    this.svg = sv("svg", { class: "df-svg" });
    const defs = sv("defs");
    for (const [id, color] of [["df-arrow", "var(--axis)"], ["df-arrow-res", "var(--accent)"]]) {
      const m = sv("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
      const p = sv("path", { d: "M0,0 L10,5 L0,10 z" });
      p.style.fill = color;
      m.append(p);
      defs.append(m);
    }
    this.svg.append(defs);
    this.root = sv("g");
    this.svg.append(this.root);
    this.vp.append(this.svg);
    this.c.replaceChildren(bar, note, this.vp);
    this._bindPanZoom();
  }

  _bindPanZoom() {
    let drag = null, move = null, raf = 0;
    this.vp.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      const node = e.target.closest(".df-node"), head = e.target.closest(".df-cluster-head");
      if (node || head) {
        // a node (or a whole expanded block, by its title bar): moved once the pointer travels > 4px
        const key = node ? node.dataset.vid : `xb:${head.dataset.block}`;
        if (!key || key === "xb:undefined") return;
        const o = this.offsets.get(key) || { dx: 0, dy: 0 };
        move = { key, x: e.clientX, y: e.clientY, dx: o.dx, dy: o.dy, moving: false, pid: e.pointerId,
                 vids: node ? [key] : this._vidsOfBlock(head.dataset.block) };
        return;
      }
      drag = { x: e.clientX, y: e.clientY, vx: this.view.x, vy: this.view.y };
      this.vp.setPointerCapture(e.pointerId);
      this.vp.classList.add("dragging");
    });
    this.vp.addEventListener("pointermove", (e) => {
      if (move) {
        const ddx = e.clientX - move.x, ddy = e.clientY - move.y;
        if (!move.moving) {
          if (Math.hypot(ddx, ddy) < 4) return;
          move.moving = true;
          this.vp.setPointerCapture(move.pid);
          this.vp.classList.add("moving");
          this.ctx.tip.hide();
        }
        this.offsets.set(move.key, { dx: move.dx + ddx / this.view.k, dy: move.dy + ddy / this.view.k });
        if (!raf) raf = requestAnimationFrame(() => { raf = 0; if (move) this._applyOffsets(move.vids); });
        return;
      }
      if (!drag) return;
      this.view.x = drag.vx + (e.clientX - drag.x);
      this.view.y = drag.vy + (e.clientY - drag.y);
      this._apply();
    });
    const end = () => {
      if (move?.moving) {
        this.justDragged = true;               // swallow the click that follows
        setTimeout(() => { this.justDragged = false; }, 0);
        this._applyOffsets(move.vids);
        this.vp.classList.remove("moving");
        this._save();
      }
      move = null;
      drag = null;
      this.vp.classList.remove("dragging");
    };
    this.vp.addEventListener("pointerup", end);
    this.vp.addEventListener("pointercancel", end);
    this.vp.addEventListener("keydown", (e) => {
      const node = e.target.closest?.(".df-node");
      const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!node || !dir || !e.shiftKey || !node.dataset.vid) return;
      e.preventDefault();
      const o = this.offsets.get(node.dataset.vid) || { dx: 0, dy: 0 };
      this.offsets.set(node.dataset.vid, { dx: o.dx + dir[0] * 10, dy: o.dy + dir[1] * 10 });
      this._applyOffsets([node.dataset.vid]);
      this._save();
    });
    this.vp.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {            // pinch on trackpads arrives as ctrl+wheel
        const r = this.vp.getBoundingClientRect();
        this.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.01));
      } else {
        this.view.x -= e.deltaX;
        this.view.y -= e.deltaY;
        this._apply();
      }
    }, { passive: false });
  }

  _apply() {
    this.root.setAttribute("transform", `translate(${this.view.x},${this.view.y}) scale(${this.view.k})`);
  }
  zoomAt(px, py, f) {
    const k = Math.min(3, Math.max(0.05, this.view.k * f));
    const r = k / this.view.k;
    this.view.x = px - (px - this.view.x) * r;
    this.view.y = py - (py - this.view.y) * r;
    this.view.k = k;
    this._apply();
  }
  zoomBy(f) {
    const r = this.vp.getBoundingClientRect();
    this.zoomAt(r.width / 2, r.height / 2, f);
  }
  fit() {
    const r = this.vp.getBoundingClientRect();
    const k = Math.min(1.2, (r.width - 40) / this.W, (r.height - 40) / this.H);
    this.view = { k, x: (r.width - this.W * k) / 2, y: 20 };
    this._apply();
  }
  _top() {
    const r = this.vp.getBoundingClientRect();
    const k = Math.min(1, (r.width - 40) / this.W);
    this.view = { k: Math.max(k, 0.35), x: (r.width - this.W * Math.max(k, 0.35)) / 2, y: 16 };
    this._apply();
  }

  // ---------------------------------------------------------------------
  // Layout, in two levels so graph size is unlimited:
  //   inner: each expanded block is laid out on its own (dagre, with sub-module
  //          clusters). Blocks with identical structure share one cached layout.
  //   outer: the top-level chain (embedding -> blocks -> head) is laid out with
  //          every expanded block as one big fixed-size node.
  // ---------------------------------------------------------------------
  layout(resetView = false) {
    const idOf = new Map();     // traced id -> view id
    const items = new Map();    // view id -> {type:'node', data, block} | {type:'block', path, info}
    for (const n of this.g.nodes) {
      const b = this.blockOf(n.module);
      if (b && !this.expanded.has(b)) {
        const vid = `blk:${b}`;
        idOf.set(n.id, vid);
        if (!items.has(vid)) items.set(vid, { type: "block", path: b, info: this.blockInfo.get(b) });
      } else {
        idOf.set(n.id, n.id);
        items.set(n.id, { type: "node", data: n, block: b });
      }
    }

    // Weightless side inputs used by many blocks (rotary embeddings) get one copy per
    // expanded block that uses them, instead of long edges fanning out everywhere.
    const outBlocks = new Map();
    for (const [s, t] of this.g.edges) {
      if (!outBlocks.has(s)) outBlocks.set(s, new Set());
      outBlocks.get(s).add(this.blockOf(this.byId.get(t)?.module) || idOf.get(t));
    }
    const sides = new Set([...items.keys()].filter((id) => {
      const n = this.byId.get(id);
      return n && n.type === "module" && !this.blockOf(n.module) && !this.ctx.paramsOf(n.tree_path) && (outBlocks.get(id)?.size || 0) > 1;
    }));

    const edges = [], seen = new Set();
    for (const [s, t] of this.g.edges) {
      let a = idOf.get(s);
      const z = idOf.get(t);
      if (!a || !z || a === z) continue;
      if (sides.has(a)) {
        const tb = items.get(z)?.block;
        if (!tb) continue;                          // collapsed block: it summarises its inputs
        const cid = `${a}@${tb}`;
        if (!items.has(cid)) items.set(cid, { type: "node", data: this.byId.get(a), block: tb, side: true });
        a = cid;
      }
      const key = `${a}->${z}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const tn = this.byId.get(t), sn = this.byId.get(s);
      let residual = false;
      if (tn?.residual && items.get(z)?.type === "node") {
        const tb = this.blockOf(tn.module);
        residual = !sn.module.startsWith(tb + ".");   // skip path: from outside the block's sub-layers
      }
      edges.push({ a, z, residual });
    }
    for (const id of sides) items.delete(id);

    // Split edges into per-block (inner) and top-level (outer) ones, via block ports.
    const blockOf = (id) => (items.get(id)?.type === "node" ? items.get(id).block || null : null);
    const members = new Map();
    for (const [id, it] of items) {
      if (it.type === "node" && it.block) {
        if (!members.has(it.block)) members.set(it.block, []);
        members.get(it.block).push(id);
      }
    }
    const inner = new Map([...members.keys()].map((b) => [b, []]));
    const outer = [], oseen = new Set();
    const addInner = (b, e) => { if (!inner.get(b).some((x) => x.a === e.a && x.z === e.z)) inner.get(b).push(e); };
    for (const e of edges) {
      const ba = blockOf(e.a), bz = blockOf(e.z);
      if (ba && ba === bz) { addInner(ba, e); continue; }
      if (bz) addInner(bz, { a: "in", z: e.z, residual: e.residual });
      if (ba) addInner(ba, { a: e.a, z: "out", residual: false });
      const oa = ba ? `xb:${ba}` : e.a, oz = bz ? `xb:${bz}` : e.z;
      if (oa !== oz && !oseen.has(`${oa}->${oz}`)) {
        oseen.add(`${oa}->${oz}`);
        outer.push({ a: oa, z: oz, fromPort: !!ba, toPort: !!bz });
      }
    }

    // Inner layouts (cached by structure).
    this.templates ||= new Map();
    const blocks = new Map();
    for (const [b, ids] of members) {
      const local = new Map(ids.map((id, i) => [id, i]));
      const key = (x) => (x === "in" || x === "out" ? x : local.get(x));
      const desc = ids.map((id) => {
        const it = items.get(id), d = it.data;
        return `${d.type}:${this._label(d)}:${it.side ? "side" : d.module.slice(b.length)}`;
      });
      const ie = inner.get(b).map((e) => ({ a: key(e.a), z: key(e.z), residual: e.residual }));
      const sig = desc.join("|") + "#" + ie.map((e) => `${e.a}>${e.z}${e.residual ? "r" : ""}`).sort().join(",");
      let tpl = this.templates.get(sig);
      if (!tpl) {
        tpl = this._layoutBlock(b, ids.map((id) => items.get(id)), ie);
        this.templates.set(sig, tpl);
      }
      blocks.set(b, { tpl, ids, ie });
    }

    // Outer layout.
    const PAD = 14, HEAD = 30;
    const og = new dagre.graphlib.Graph();
    og.setGraph({ rankdir: "TB", nodesep: 24, ranksep: 24, marginx: 24, marginy: 24 });
    og.setDefaultEdgeLabel(() => ({}));
    for (const [id, it] of items) {
      if (it.type === "block") og.setNode(id, { width: 250, height: 40 });
      else if (!it.block) og.setNode(id, this._size(it.data));
    }
    for (const [b, { tpl }] of blocks) og.setNode(`xb:${b}`, { width: tpl.W + 2 * PAD, height: tpl.H + HEAD + PAD });
    for (const e of outer) og.setEdge(e.a, e.z);
    dagre.layout(og);
    this.W = og.graph().width;
    this.H = og.graph().height;
    this._draw(og, items, outer, blocks, { PAD, HEAD });
    if (resetView) this._top();
    this.highlight(this.selected);
    this._save();
  }

  // ---------------------------------------------------------------------
  // Remembered per model (browser localStorage): moved nodes and expanded blocks. Discarded if the
  // graph changed (different node count), and only the 30 most recent models are kept.
  // ---------------------------------------------------------------------
  _restore() {
    if (!this.storeKey) return;
    try {
      const d = JSON.parse(localStorage.getItem(this.storeKey) || "null");
      if (!d || d.n !== this.g.nodes.length) return;
      this.offsets = new Map(Object.entries(d.offsets || {}));
      const known = new Set(this.blockOrder);
      if (Array.isArray(d.expanded)) this.expanded = new Set(d.expanded.filter((b) => known.has(b)));
    } catch { /* corrupt entry: start fresh */ }
  }

  _save() {
    if (!this.storeKey) return;
    clearTimeout(this._saveT);
    this._saveT = setTimeout(() => {
      try {
        localStorage.setItem(this.storeKey, JSON.stringify({ n: this.g.nodes.length, t: Date.now(),
          offsets: Object.fromEntries(this.offsets), expanded: [...this.expanded] }));
        const IDX = "modelviz.flow.index";
        const idx = [this.storeKey, ...JSON.parse(localStorage.getItem(IDX) || "[]").filter((k) => k !== this.storeKey)];
        idx.slice(30).forEach((k) => localStorage.removeItem(k));
        localStorage.setItem(IDX, JSON.stringify(idx.slice(0, 30)));
      } catch { /* storage full or disabled: positions just aren't remembered */ }
    }, 200);
  }

  _size(n) {
    const label = this._label(n);
    if (n.type === "module") {
      return { width: Math.max(label.length * 7.2, (n.cls || "").length * CH, fmtShape(n.shape).length * CH) + 28, height: 46 };
    }
    return { width: Math.max(label.length * 7.2, 36) + 26, height: 26 };
  }

  /** Lay out one block's nodes (+ input/output ports) with sub-module clusters. */
  _layoutBlock(b, list, ie) {
    const g = new dagre.graphlib.Graph({ compound: true });
    g.setGraph({ rankdir: "TB", nodesep: 16, ranksep: 10, edgesep: 8, marginx: 10, marginy: 10 });
    g.setDefaultEdgeLabel(() => ({}));
    const PORT = { width: 96, height: 20 };
    g.setNode("in", { ...PORT });
    g.setNode("out", { ...PORT });
    const clusterOf = (rel) => {
      const id = `c:${rel}`;
      if (!g.hasNode(id)) {
        g.setNode(id, { rel });
        const p = parentPath(rel);
        if (p) g.setParent(id, clusterOf(p));
      }
      return id;
    };
    list.forEach((it, i) => {
      g.setNode(`n${i}`, this._size(it.data));
      if (it.side) return;
      const d = it.data;
      const owner = d.type === "module" ? parentPath(d.module) : d.module;
      const rel = owner.startsWith(b + ".") ? owner.slice(b.length + 1) : "";
      if (rel) g.setParent(`n${i}`, clusterOf(rel));
    });
    const nid = (x) => (x === "in" || x === "out" ? x : `n${x}`);
    for (const e of ie) g.setEdge(nid(e.a), nid(e.z));
    dagre.layout(g);
    const box = (n) => ({ x: n.x - n.width / 2, y: n.y - n.height / 2, w: n.width, h: n.height });
    return {
      W: g.graph().width, H: g.graph().height,
      nodes: list.map((_, i) => box(g.node(`n${i}`))),
      ports: { in: box(g.node("in")), out: box(g.node("out")) },
      clusters: g.nodes().filter((id) => id.startsWith("c:")).map((id) => ({ rel: g.node(id).rel, ...box(g.node(id)) }))
        .filter((c) => Number.isFinite(c.x)).sort((a, z) => a.rel.split(".").length - z.rel.split(".").length),
      edges: ie.map((e) => ({ ...e, points: g.edge(nid(e.a), nid(e.z))?.points || [] })),
    };
  }

  _label(n) {
    if (n.type === "io") return n.label === "output" ? "output (logits)" : n.label;
    if (n.type === "op") return n.residual ? "+ residual" : (OP_LABEL[n.label] || n.label);
    return n.label;
  }

  _kind(n) {
    if (!n) return "block";
    if (n.tree_path !== null && n.tree_path !== undefined) {
      const k = this.ctx.kindOf(n.tree_path);
      if (k) return k;
    }
    return "block";
  }

  _edgePath(p, dx = 0, dy = 0) {
    if (!p.length) return "";
    let d = `M${p[0].x + dx},${p[0].y + dy}`;
    for (let i = 1; i < p.length - 1; i++) {
      const mx = (p[i].x + p[i + 1].x) / 2, my = (p[i].y + p[i + 1].y) / 2;
      d += ` Q${p[i].x + dx},${p[i].y + dy} ${mx + dx},${my + dy}`;
    }
    const last = p[p.length - 1];
    return d + ` L${last.x + dx},${last.y + dy}`;
  }

  _edge(layer, pts, residual, a, z) {
    const el = sv("path", { d: this._edgePath(pts), class: residual ? "df-edge residual" : "df-edge", "marker-end": `url(#${residual ? "df-arrow-res" : "df-arrow"})` });
    layer.append(el);
    this.edgeRecs.push({ el, pts, a, z });
  }

  // ---------------------------------------------------------------------
  // Moving nodes: each node keeps its laid-out position plus the user's offset (and, inside an
  // expanded block, the block's offset). Edges keep their routed shape and bend between the two
  // moved ends, so a moved node stays connected without a re-layout.
  // ---------------------------------------------------------------------
  _movable(vid, el, x, y, block, w = 0, h = 0) {
    this.movable.set(vid, { el, x, y, block, w, h });
    el.dataset.vid = vid;
  }

  _off(vid) {
    const m = this.movable.get(vid);
    const o = this.offsets.get(vid) || { dx: 0, dy: 0 };
    const b = m?.block ? this.offsets.get(`xb:${m.block}`) || { dx: 0, dy: 0 } : { dx: 0, dy: 0 };
    return { dx: o.dx + b.dx, dy: o.dy + b.dy };
  }

  _applyOffsets(onlyVids = null) {
    const vids = onlyVids || this.movable.keys();
    for (const vid of vids) {
      const m = this.movable.get(vid);
      if (!m) continue;
      const o = this._off(vid);
      m.el.setAttribute("transform", `translate(${m.x + o.dx},${m.y + o.dy})`);
    }
    for (const [b, g] of this.blockBack || []) {
      const o = this.offsets.get(`xb:${b}`);
      g.setAttribute("transform", o ? `translate(${o.dx},${o.dy})` : "");
    }
    this._fitClusters(onlyVids);
    const touched = onlyVids ? new Set(onlyVids) : null;
    for (const r of this.edgeRecs || []) {
      if (touched && !touched.has(r.a) && !touched.has(r.z)) continue;
      r.el.setAttribute("d", this._edgePath(this._bend(r.pts, this._off(r.a), this._off(r.z))));
    }
    if (this.resetBtn) this.resetBtn.disabled = this.offsets.size === 0;
  }

  /** Group outlines follow moved nodes: refit around their nodes and inner groups (innermost first).
   *  Blocks where nothing moved keep the laid-out geometry. Coordinates exclude the block's own offset
   *  (the block background group is translated as a whole). */
  _fitClusters(onlyVids = null) {
    if (!this.clusterRecs) return;
    const blocksTouched = onlyVids ? new Set(onlyVids.map((v) => this.movable.get(v)?.block).filter(Boolean)) : null;
    for (const [b, recs] of this.clusterRecs) {
      if (blocksTouched && !blocksTouched.has(b)) continue;
      const moved = recs.some((r) => r.members.some((id) => this.offsets.has(id)));
      const boxes = new Map();
      for (const r of [...recs].sort((a, z) => z.depth - a.depth)) {
        let box = r.base;
        if (moved) {
          let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
          const grow = (x, y, w, h) => { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x + w); y1 = Math.max(y1, y + h); };
          for (const id of r.members) {
            const m = this.movable.get(id);
            if (!m) continue;
            const o = this.offsets.get(id) || { dx: 0, dy: 0 };
            grow(m.x + o.dx, m.y + o.dy, m.w, m.h);
          }
          for (const c of recs) {   // inner groups, with the room their own title / padding takes
            if (c.depth === r.depth + 1 && c.rel.startsWith(r.rel + ".") && boxes.has(c.rel)) {
              const q = boxes.get(c.rel);
              grow(q.x - 6, q.y - 16, q.w + 12, q.h + 22);
            }
          }
          if (Number.isFinite(x0)) box = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
        }
        boxes.set(r.rel, box);
        r.rect.setAttribute("x", box.x - 6);
        r.rect.setAttribute("y", box.y - 16);
        r.rect.setAttribute("width", box.w + 12);
        r.rect.setAttribute("height", box.h + 22);
        r.title.setAttribute("x", box.x + 2);
        r.title.setAttribute("y", box.y - 4);
        if (r.sub) { r.sub.setAttribute("x", box.x + box.w + 2); r.sub.setAttribute("y", box.y - 4); }
      }
    }
  }

  /** Shift a polyline so its start moves by s and its end by t, blending along its length. */
  _bend(pts, s, t) {
    if (!s.dx && !s.dy && !t.dx && !t.dy) return pts;
    const L = [0];
    for (let i = 1; i < pts.length; i++) L.push(L[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y));
    const total = L[L.length - 1] || 1;
    return pts.map((p, i) => {
      const f = L[i] / total;
      return { x: p.x + s.dx + (t.dx - s.dx) * f, y: p.y + s.dy + (t.dy - s.dy) * f };
    });
  }

  _dragged() {
    // true right after a drag, so the click that ends it doesn't also select / expand / collapse
    const d = this.justDragged;
    this.justDragged = false;
    return d;
  }

  _vidsOfBlock(b) {
    return [...this.movable].filter(([, m]) => m.block === b).map(([vid]) => vid);
  }

  _draw(og, items, outer, blocks, { PAD, HEAD }) {
    const R = this.root;
    R.replaceChildren();
    const back = sv("g"), edgeLayer = sv("g"), nodeLayer = sv("g");
    R.append(back, edgeLayer, nodeLayer);
    this.nodeEls = new Map();
    this.movable = new Map();     // vid -> {el, x, y, block}
    this.edgeRecs = [];           // {el, pts, a, z}
    this.blockBack = new Map();   // expanded block -> its background group
    this.clusterRecs = new Map(); // expanded block -> [{rect, title, sub, rel, depth, members, base}]

    // Expanded blocks: container, clusters, inner edges and nodes, translated into place.
    const origin = new Map();
    for (const [b, { tpl, ids }] of blocks) {
      const n = og.node(`xb:${b}`);
      const x0 = n.x - n.width / 2, y0 = n.y - n.height / 2;
      const ox = x0 + PAD, oy = y0 + HEAD;
      origin.set(b, { ox, oy, tpl });
      const name = `block ${b.split(".").pop()}`, cls = this.g.classes[b] || "";
      const bg = sv("g");
      back.append(bg);
      this.blockBack.set(b, bg);
      bg.append(sv("rect", { x: x0, y: y0, width: n.width, height: n.height, rx: 10, class: "df-block" }));
      const head = sv("g", { class: "df-cluster-head clickable" });
      head.dataset.block = b;
      head.append(sv("rect", { x: x0, y: y0, width: n.width, height: 24, fill: "transparent" }));
      head.append(text(x0 + 10, y0 + 18, `▾ ${name}`, "df-block-title"));
      head.append(text(x0 + n.width - 10, y0 + 18, cls, "df-sub", "end"));
      head.addEventListener("click", () => { if (this._dragged()) return; this.expanded.delete(b); this.layout(); });
      this._tip(head, () => [`${name} · ${cls}`, [{ value: "click to collapse · drag to move the block" }]]);
      bg.append(head);
      // which nodes sit directly in each sub-module group (same rule as _layoutBlock)
      const relOf = (id) => {
        const it = items.get(id);
        if (it.side) return null;
        const d = it.data, owner = d.type === "module" ? parentPath(d.module) : d.module;
        return owner.startsWith(b + ".") ? owner.slice(b.length + 1) : "";
      };
      const recs = [];
      for (const c of tpl.clusters) {
        const padTop = 16;
        const rect = sv("rect", { x: ox + c.x - 6, y: oy + c.y - padTop, width: c.w + 12, height: c.h + padTop + 6, rx: 8, class: "df-cluster" });
        const title = text(ox + c.x + 2, oy + c.y - 4, c.rel, "df-cluster-title");
        bg.append(rect, title);
        const ccls = this.g.classes[`${b}.${c.rel}`];
        const sub = ccls ? text(ox + c.x + c.w + 2, oy + c.y - 4, ccls, "df-sub", "end") : null;
        if (sub) bg.append(sub);
        recs.push({ rect, title, sub, rel: c.rel, depth: c.rel.split(".").length,
                    members: ids.filter((id) => relOf(id) === c.rel),
                    base: { x: ox + c.x, y: oy + c.y, w: c.w, h: c.h } });
      }
      this.clusterRecs.set(b, recs);
      const local = (x) => (x === "in" || x === "out" ? `port:${x}:${b}` : ids[x]);
      for (const e of tpl.edges) {
        this._edge(edgeLayer, e.points.map((q) => ({ x: q.x + ox, y: q.y + oy })), e.residual, local(e.a), local(e.z));
      }
      for (const [port, label] of [["in", "block input"], ["out", "block output"]]) {
        const p = tpl.ports[port];
        const g = sv("g", { class: "df-node df-portnode", transform: `translate(${ox + p.x},${oy + p.y})` });
        g.append(sv("rect", { width: p.w, height: p.h, rx: 10, class: "df-port" }));
        g.append(text(p.w / 2, 14, label, "df-sub", "middle"));
        nodeLayer.append(g);
        this._movable(`port:${port}:${b}`, g, ox + p.x, oy + p.y, b, p.w, p.h);
      }
      ids.forEach((id, i) => {
        const box = tpl.nodes[i];
        this._drawNode(nodeLayer, items.get(id).data, ox + box.x, oy + box.y, box.w, box.h, id, b);
      });
    }

    // Top-level edges; ends attached to the block ports.
    for (const e of outer) {
      const ed = og.edge(e.a, e.z);
      if (!ed) continue;
      const p = ed.points.map((q) => ({ ...q }));
      const ends = [e.fromPort ? `port:out:${e.a.slice(3)}` : e.a, e.toPort ? `port:in:${e.z.slice(3)}` : e.z];
      if (e.fromPort) {
        const { ox, oy, tpl } = origin.get(e.a.slice(3));
        const port = tpl.ports.out;
        p[0] = { x: ox + port.x + port.w / 2, y: oy + port.y + port.h };
      }
      if (e.toPort) {
        const { ox, oy, tpl } = origin.get(e.z.slice(3));
        const port = tpl.ports.in;
        p[p.length - 1] = { x: ox + port.x + port.w / 2, y: oy + port.y };
      }
      this._edge(edgeLayer, p, false, ends[0], ends[1]);
    }

    // Top-level nodes and collapsed blocks.
    for (const [vid, it] of items) {
      if (it.type === "node" && it.block) continue;
      const n = og.node(vid);
      const x = n.x - n.width / 2, y = n.y - n.height / 2;
      if (it.type === "node") { this._drawNode(nodeLayer, it.data, x, y, n.width, n.height, vid); continue; }
      const info = it.info || {};
      const grp = sv("g", { class: "df-node", tabindex: 0, transform: `translate(${x},${y})` });
      const params = info.tree_path != null ? this.ctx.paramsOf(info.tree_path) : null;
      grp.append(sv("rect", { width: n.width, height: n.height, rx: 8, class: "df-blocknode" }));
      grp.append(text(12, 17, `▸ block ${it.path.split(".").pop()}`, "df-title"));
      grp.append(text(12, 32, info.cls || "", "df-sub"));
      if (params) grp.append(text(n.width - 12, 17, `${this.ctx.fmtCount(params)} params`, "df-sub", "end"));
      grp.append(text(n.width - 12, 32, "click to expand", "df-sub", "end"));
      const open = () => {
        this.expanded.add(it.path);
        this.layout();
        if (info.tree_path != null) this.ctx.onSelect({ type: "block", tree_path: info.tree_path, module: it.path, cls: info.cls }, true);
      };
      grp.addEventListener("click", () => { if (!this._dragged()) open(); });
      grp.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
      this._tip(grp, () => [`block ${it.path.split(".").pop()}`, [{ value: info.cls || "", label: "click to expand" }]]);
      this.nodeEls.set(vid, { el: grp, tree_path: info.tree_path });
      nodeLayer.append(grp);
      this._movable(vid, grp, x, y, null, n.width, n.height);
    }
    this._applyOffsets();
  }

  _drawNode(layer, d, x, y, w, h, vid, block = null) {
    const grp = sv("g", { class: "df-node", tabindex: 0, transform: `translate(${x},${y})` });
    const kind = this._kind(d);
    if (d.type === "module") {
      grp.append(sv("rect", { width: w, height: h, rx: 6, class: "df-mod" }));
      const stripe = sv("rect", { width: 4, height: h - 2, x: 1, y: 1, rx: 2 });
      stripe.style.fill = `var(--k-${kind})`;
      grp.append(stripe);
      grp.append(text(14, 16, d.label, "df-title"));
      grp.append(text(14, 29, d.cls || "", "df-sub"));
      grp.append(text(14, 41, fmtShape(d.shape), "df-shape"));
    } else if (d.type === "op") {
      const r = sv("rect", { width: w, height: h, rx: 13, class: d.residual ? "df-op residual" : "df-op" });
      if (!d.residual && kind !== "block" && kind !== "mixed") r.style.stroke = `var(--k-${kind})`;
      grp.append(r);
      grp.append(text(w / 2, 17, this._label(d), "df-optext", "middle"));
    } else {
      grp.append(sv("rect", { width: w, height: h, rx: 13, class: "df-io" }));
      grp.append(text(w / 2, 17, this._label(d), "df-iotext", "middle"));
    }
    grp.addEventListener("click", () => { if (!this._dragged()) this.ctx.onSelect(d, false); });
    grp.addEventListener("keydown", (e) => { if (e.key === "Enter") this.ctx.onSelect(d, false); });
    this._tip(grp, () => {
      const rows = [];
      if (d.shape) rows.push({ value: fmtShape(d.shape), label: "output shape" });
      if (d.cls) rows.push({ value: d.cls, label: d.type === "op" ? "inside" : "class" });
      if (d.residual) rows.push({ value: "skip connection", label: "adds the block input back" });
      return [d.module || this._label(d), rows];
    });
    this.nodeEls.set(vid, { el: grp, tree_path: d.tree_path });
    layer.append(grp);
    this._movable(vid, grp, x, y, block, w, h);
  }

  _tip(el, fn) {
    el.addEventListener("pointermove", (e) => { const [t, r] = fn(); this.ctx.tip.show(t, r); this.ctx.tip.place(e.clientX, e.clientY); });
    el.addEventListener("pointerleave", () => this.ctx.tip.hide());
  }

  /** Highlight nodes belonging to a tree path (the global selection). */
  highlight(treePath) {
    this.selected = treePath;
    if (!this.nodeEls) return;
    for (const { el, tree_path } of this.nodeEls.values()) {
      const on = treePath !== null && treePath !== undefined && treePath !== "" && tree_path !== null && tree_path !== undefined &&
        (tree_path === treePath || tree_path.startsWith(treePath + "."));
      el.classList.toggle("selected", on);
    }
  }
}
