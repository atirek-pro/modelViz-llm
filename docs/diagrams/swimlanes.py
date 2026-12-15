"""Generate the README's swimlane diagrams as SVG (Mermaid has no swimlane type).

    python docs/diagrams/swimlanes.py      # writes docs/images/swimlane-*.svg

Each diagram is lanes (rows) + steps placed at (column, lane) + arrows between steps. Fixed white card,
so it reads the same in GitHub's light and dark themes.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "images"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, LINE = "#1f2328", "#59636e", "#8c959f"
# lane accents (same family as the app's component colours)
ACCENTS = ["#2f6fdf", "#7a5af5", "#e8643c", "#1aa37a", "#d4a015", "#59636e"]

HEAD_W, COL_W, LANE_H, PAD, BOX_W, BOX_H, TOP = 188, 196, 112, 24, 168, 76, 72


def render(name, title, subtitle, lanes, steps, arrows, cols):
    W = HEAD_W + cols * COL_W + PAD
    H = TOP + len(lanes) * LANE_H + PAD
    pos = {}
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker>'
         '<filter id="s" x="-10%" y="-10%" width="120%" height="140%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-opacity=".12"/></filter></defs>',
         f'<rect width="{W}" height="{H}" rx="14" fill="#ffffff"/>',
         f'<text x="{PAD}" y="34" font-size="19" font-weight="700" fill="{INK}">{escape(title)}</text>',
         f'<text x="{PAD}" y="56" font-size="13" fill="{MUTED}">{escape(subtitle)}</text>']
    for i, lane in enumerate(lanes):
        y = TOP + i * LANE_H
        acc = ACCENTS[i % len(ACCENTS)]
        o.append(f'<rect x="{PAD}" y="{y}" width="{W - 2 * PAD}" height="{LANE_H}" fill="{"#f6f8fa" if i % 2 == 0 else "#ffffff"}" stroke="#d8dee4"/>')
        o.append(f'<rect x="{PAD}" y="{y}" width="5" height="{LANE_H}" fill="{acc}"/>')
        words = lane.split("\n")
        for k, w in enumerate(words):
            ty = y + LANE_H / 2 + (k - (len(words) - 1) / 2) * 17 + 5
            o.append(f'<text x="{PAD + 18}" y="{ty:.0f}" font-size="14" font-weight="{700 if k == 0 else 400}" '
                     f'fill="{INK if k == 0 else MUTED}">{escape(w)}</text>')
    o.append(f'<line x1="{HEAD_W}" y1="{TOP}" x2="{HEAD_W}" y2="{TOP + len(lanes) * LANE_H}" stroke="#d8dee4"/>')
    for n, (sid, col, lane, lines) in enumerate(steps, 1):
        x = HEAD_W + col * COL_W + (COL_W - BOX_W) / 2
        y = TOP + lane * LANE_H + (LANE_H - BOX_H) / 2
        pos[sid] = (x, y)
    # arrows under boxes
    for a, b, *lab in arrows:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if abs(x1 - x2) < 1:                                # same column: vertical
            down = y2 > y1
            sx, sy = x1 + BOX_W / 2, (y1 + BOX_H) if down else y1
            ex, ey = x2 + BOX_W / 2, y2 if down else (y2 + BOX_H)
            d = f"M{sx},{sy} L{ex},{ey}"
            lx, ly = sx + 6, (sy + ey) / 2
        elif abs(y1 - y2) < 1:                              # same lane: horizontal
            sx, sy, ex, ey = (x1 + BOX_W, y1 + BOX_H / 2, x2, y2 + BOX_H / 2) if x2 > x1 else (x1, y1 + BOX_H / 2, x2 + BOX_W, y2 + BOX_H / 2)
            d = f"M{sx},{sy} L{ex},{ey}"
            lx, ly = (sx + ex) / 2 - 20, sy - 6
        else:   # Z: out the side, turn in the gap between columns, into the target's side (tops/bottoms stay free)
            right = x2 > x1
            sx, sy = (x1 + BOX_W if right else x1), y1 + BOX_H / 2
            ex, ey = (x2 if right else x2 + BOX_W), y2 + BOX_H / 2
            g = (x2 - (COL_W - BOX_W) / 2) if right else (x2 + BOX_W + (COL_W - BOX_W) / 2)
            h, v = (6 if right else -6), (6 if ey > sy else -6)
            d = (f"M{sx},{sy} L{g - h},{sy} Q{g},{sy} {g},{sy + v} L{g},{ey - v} Q{g},{ey} {g + h},{ey} L{ex},{ey}")
            lx, ly = g + 5, (sy + ey) / 2
        dash = ' stroke-dasharray="5 4"' if lab and lab[0].startswith("~") else ""
        o.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.6"{dash} marker-end="url(#a)"/>')
        if lab and lab[0].strip("~"):
            o.append(f'<text x="{lx:.0f}" y="{ly:.0f}" font-size="11" fill="{MUTED}">{escape(lab[0].strip("~"))}</text>')
    for n, (sid, col, lane, lines) in enumerate(steps, 1):
        x, y = pos[sid]
        acc = ACCENTS[lane % len(ACCENTS)]
        o.append(f'<g filter="url(#s)"><rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="9" fill="#ffffff" stroke="#d0d7de"/></g>')
        o.append(f'<rect x="{x}" y="{y + 8}" width="3.5" height="{BOX_H - 16}" rx="1.5" fill="{acc}"/>')
        o.append(f'<circle cx="{x + BOX_W - 2}" cy="{y + 2}" r="10" fill="{acc}"/>'
                 f'<text x="{x + BOX_W - 2}" y="{y + 6}" font-size="11" font-weight="700" fill="#fff" text-anchor="middle">{n}</text>')
        parts = lines.split("\n")
        for k, t in enumerate(parts):
            ty = y + BOX_H / 2 + (k - (len(parts) - 1) / 2) * 16 + 4.5
            mono = t.startswith("`")
            t = t.strip("`")
            o.append(f'<text x="{x + 14}" y="{ty:.0f}" font-size="{11.5 if mono else 12.5}" '
                     f'{"font-family=" + chr(34) + "SFMono-Regular, Menlo, Consolas, monospace" + chr(34) if mono else ""} '
                     f'font-weight="{600 if k == 0 and not mono else 400}" fill="{INK if k == 0 else MUTED}">{escape(t)}</text>')
    o.append("</svg>")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text("\n".join(o))
    print("wrote", OUT / f"{name}.svg")


# 1. A fine-tuning job, end to end
render(
    "swimlane-tuning", "A fine-tuning job, end to end",
    "SFT / distillation / DPO with LoRA, QLoRA or full fine-tuning · dashed = repeats until done",
    ["You", "Browser\nTuning tab", "FastAPI\nroutes/tuning.py", "Tuning worker\nbackground thread", "GPU\nCUDA · MPS · CPU", "Storage\nMODELS_ROOT"],
    [
        ("up", 0, 0, "Upload data\nJSONL: chat or Q&A pairs"),
        ("post", 0, 1, "Send dataset\n`POST /datasets`"),
        ("val", 0, 2, "Validate + save\nformat, answers, sizes"),
        ("ds", 0, 5, "datasets/\n`<id>.jsonl`"),
        ("sql", 1, 0, "Explore with SQL\nduplicates, lengths"),
        ("duck", 1, 2, "DuckDB, read-only\nonly this dataset"),
        ("cfg", 2, 0, "Choose model + mode\noptimizer, eval, packing"),
        ("job", 2, 1, "Start job\n`POST /jobs`"),
        ("chk", 2, 2, "Check config + memory\nqueued (one at a time)"),
        ("dl", 3, 3, "Fetch model\ncancellable, resumable"),
        ("load", 4, 3, "Load + attach adapters\nLoRA · NF4 QLoRA · full"),
        ("step", 4, 4, "Forward / backward\noptimizer step"),
        ("eval", 5, 3, "Evaluate every N steps\nearly stopping"),
        ("ckpt", 5, 5, "checkpoints/\n`checkpoint-<step>`"),
        ("final", 6, 3, "Finish\nbest adapter → merge"),
        ("out", 6, 5, "final/ + adapter/\nloadable model"),
        ("poll", 5, 1, "Live progress\nloss · eval · ETA"),
        ("use", 6, 0, "Compare before / after\nsteer, export GGUF"),
    ],
    [("up", "post"), ("post", "val"), ("val", "ds"), ("ds", "duck", "~"), ("sql", "duck"),
     ("cfg", "job"), ("job", "chk"), ("chk", "dl"), ("dl", "load"), ("load", "step"), ("step", "eval", "~"),
     ("eval", "ckpt"), ("eval", "final"), ("final", "out"), ("eval", "poll", "~polled"), ("out", "use")],
    cols=7,
)

# 2. Using a Colab GPU from your own modelViz-llm page
render(
    "swimlane-colab", "Using a Colab GPU from your own modelViz-llm page",
    "The page stays on your computer; models, analysis and tuning run on Colab · dashed = every request afterwards",
    ["You", "Colab notebook", "modelViz-llm on Colab\n127.0.0.1 only", "Cloudflare\nquick tunnel", "Your browser\nmodelViz-llm page"],
    [
        ("open", 0, 0, "Open the notebook\nGPU runtime"),
        ("setup", 0, 1, "Clone + uv install\n`colab.setup()`"),
        ("drive", 1, 1, "Mount Drive\nHF token from Secrets"),
        ("launch", 2, 1, "Start the app\n`launch(tunnel=True)`"),
        ("srv", 2, 2, "uvicorn thread\nrandom access token"),
        ("tun", 3, 3, "Public HTTPS address\n*.trycloudflare.com"),
        ("print", 4, 1, "Print address + token\none-click link"),
        ("click", 5, 0, "Click the link\n(or GPU chip → Connect)"),
        ("probe", 5, 4, "Test & connect\nshows the Colab GPU"),
        ("api", 6, 4, "Every /api call\n+ X-ModelViz-Token"),
        ("fwd", 6, 3, "Forwarded over HTTPS"),
        ("check", 6, 2, "Token checked\nthen runs on the GPU"),
        ("stop", 7, 1, "Stop\n`colab.stop(server)`"),
    ],
    [("open", "setup"), ("setup", "drive"), ("drive", "launch"), ("launch", "srv"), ("srv", "tun"), ("tun", "print"),
     ("print", "click"), ("click", "probe"), ("probe", "api"), ("api", "fwd", "~"), ("fwd", "check", "~"), ("check", "stop")],
    cols=8,
)
