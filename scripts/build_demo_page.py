"""Build report/demo.html — a self-contained static gallery companion to the report.

This is a deliverable, not a tool: one HTML file, no JS deps, no backend, no external
images — open it in any browser and the entire 4-family taxonomy + 8-method registry +
perception-distortion plane are right there.

Re-run after benchmark numbers change:
    python scripts/build_demo_page.py
"""
from __future__ import annotations

import base64
import csv
import mimetypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "demo.html"
CSV_PATH = ROOT / "results" / "benchmark_final.csv"
F4_PATH = ROOT / "report" / "figures" / "F4_qualitative_grid.png"


# ---- Taxonomy --------------------------------------------------------------

FAMILY = {
    "nearest":        "classical",
    "bilinear":       "classical",
    "bicubic":        "classical",
    "lanczos":        "classical",
    "srcnn@v2":       "cnn",
    "swinir@v1":      "transformer",
    "esrgan@v1":      "gan",
    "realesrgan@v1":  "gan",
}

# Order keyed to perception-distortion temperature gradient (cool -> hot)
FAMILY_ORDER = ["classical", "cnn", "transformer", "gan"]

FAMILY_COLOR = {
    "classical":   "#a89576",  # warm bronze dust
    "cnn":         "#7ba39a",  # verdigris
    "transformer": "#9785c3",  # twilight indigo
    "gan":         "#e58a4a",  # incandescent copper
}

FAMILY_INFO = {
    "classical": {
        "name": "CLASSICAL",
        "philosophy": "Deterministic interpolation kernels. No training, no model — just a recipe for mixing low-resolution pixels into a high-resolution grid.",
        "loss": "—",
        "training": "—",
        "position": "Distortion-side floor. Fastest, most predictable, lowest perceptual quality.",
    },
    "cnn": {
        "name": "CNN · PIXEL LOSS",
        "philosophy": "Shallow convolutional networks trained with MSE. Learn that LR→HR is more than a smoothing operation, but commit to the conditional mean of the HR posterior — smooth, blur-prone.",
        "loss": "MSE / L2",
        "training": "DIV2K bicubic LR",
        "position": "A small Pareto step above classical. Same side of the curve.",
    },
    "transformer": {
        "name": "TRANSFORMER · PIXEL LOSS",
        "philosophy": "Swin attention backbone with L1 loss. The same conditional-mean objective as a pixel-loss CNN, but with 1000× the capacity — pushing the distortion frontier as far as it goes.",
        "loss": "L1",
        "training": "DIV2K bicubic LR",
        "position": "Empirical PSNR/SSIM ceiling. Sharper than any CNN baseline; no hallucinated texture.",
    },
    "gan": {
        "name": "GAN · PERCEPTUAL LOSS",
        "philosophy": "RRDB backbone with adversarial + VGG perceptual loss. Abandons pixel fidelity to commit to a specific HR sample from the posterior — sharp, realistic, but the chosen sample disagrees with ground truth.",
        "loss": "VGG perceptual + relativistic adversarial",
        "training": "DIV2K bicubic LR (ESRGAN) or synthetic real degradation (Real-ESRGAN)",
        "position": "Perception-side frontier. Best LPIPS, worse PSNR — by design.",
    },
}

METHOD_META = {
    "nearest":        {"label": "NEAREST",       "year": "—",    "params": "0",      "kernel": "block copy",      "char": "Sharp but staircased. Worst PSNR, surprisingly OK LPIPS."},
    "bilinear":       {"label": "BILINEAR",      "year": "—",    "params": "0",      "kernel": "triangle kernel", "char": "Smoother than nearest. Blurry — triangle attenuates high freq."},
    "bicubic":        {"label": "BICUBIC",       "year": "1981", "params": "0",      "kernel": "cubic, 16-tap",   "char": "The de-facto SR baseline. Every paper starts here."},
    "lanczos":        {"label": "LANCZOS",       "year": "—",    "params": "0",      "kernel": "windowed sinc",   "char": "Strongest classical by PSNR. Mild ringing near edges."},
    "srcnn@v2":       {"label": "SRCNN",         "year": "2014", "params": "0.02 M", "kernel": "3-layer CNN",     "char": "First deep-learning SR. Sharpened bicubic; small Pareto step."},
    "swinir@v1":      {"label": "SWIN-IR",       "year": "2021", "params": "11.9 M", "kernel": "swin transformer", "char": "Transformer SR SOTA. Wins every distortion cell."},
    "esrgan@v1":      {"label": "ESRGAN",        "year": "2018", "params": "16.7 M", "kernel": "RRDB · GAN",      "char": "First photo-realistic SR. Wins every perception cell."},
    "realesrgan@v1":  {"label": "REAL-ESRGAN",   "year": "2021", "params": "16.7 M", "kernel": "RRDB · real-deg.","char": "Same RRDB, trained on synthetic real degradation. For deployment, not benchmarks."},
}


# ---- Plane SVG ------------------------------------------------------------

def build_plane_svg(rows: list[dict]) -> str:
    """Emit an inline SVG of the perception-distortion plane.

    Each (method, test-set) pair is a dot colored by family. Axis: PSNR (x) vs
    LPIPS (y, inverted so lower=better lives at the top). Native <title> elements
    provide tooltips on hover, no JS required.
    """
    SETS = ["Set5", "Set14", "BSD100", "Urban100"]
    # Plot region inside viewBox 880×540
    PAD_L, PAD_R, PAD_T, PAD_B = 80, 60, 60, 80
    W, H = 880, 540
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B
    PSNR_LO, PSNR_HI = 22.0, 33.0
    LPIPS_LO, LPIPS_HI = 0.05, 0.55

    def x(psnr: float) -> float:
        return PAD_L + (psnr - PSNR_LO) / (PSNR_HI - PSNR_LO) * plot_w

    def y(lpips: float) -> float:
        return PAD_T + (lpips - LPIPS_LO) / (LPIPS_HI - LPIPS_LO) * plot_h

    parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-label="Perception-distortion plane">',
        '<defs>',
        '  <pattern id="grid" width="74" height="40" patternUnits="userSpaceOnUse">',
        '    <path d="M 74 0 L 0 0 0 40" fill="none" stroke="#2b261d" stroke-width="0.5"/>',
        '  </pattern>',
        '</defs>',
        f'<rect x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" '
        'fill="#0e0d0b" stroke="#2b261d"/>',
        f'<rect x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" fill="url(#grid)"/>',
    ]
    # Axes — gridlines + tick labels
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="10" fill="#5e574a">')
    # X ticks every 2 dB
    for psnr_tick in range(22, 34, 2):
        xt = x(psnr_tick)
        parts.append(f'<line x1="{xt:.1f}" y1="{PAD_T}" x2="{xt:.1f}" y2="{H - PAD_B}" '
                     f'stroke="#2b261d" stroke-width="0.5"/>')
        parts.append(f'<text x="{xt:.1f}" y="{H - PAD_B + 18}" text-anchor="middle">{psnr_tick}</text>')
    # Y ticks every 0.1
    yticks = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55]
    for lpips_tick in yticks:
        yt = y(lpips_tick)
        parts.append(f'<line x1="{PAD_L}" y1="{yt:.1f}" x2="{W - PAD_R}" y2="{yt:.1f}" '
                     f'stroke="#2b261d" stroke-width="0.5"/>')
        parts.append(f'<text x="{PAD_L - 10}" y="{yt + 3:.1f}" text-anchor="end">{lpips_tick:.2f}</text>')
    # Axis titles
    parts.append(f'<text x="{PAD_L + plot_w / 2:.1f}" y="{H - 24}" text-anchor="middle" '
                 'fill="#b3aa97" font-size="11" letter-spacing="2">')
    parts.append('PSNR (dB) →  distortion: higher = better')
    parts.append('</text>')
    parts.append(f'<text x="22" y="{PAD_T + plot_h / 2:.1f}" text-anchor="middle" '
                 f'fill="#b3aa97" font-size="11" letter-spacing="2" '
                 f'transform="rotate(-90 22 {PAD_T + plot_h / 2:.1f})">')
    parts.append('LPIPS  ↑ perception: lower = better')
    parts.append('</text>')
    parts.append('</g>')

    # Quadrant annotations
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="9" letter-spacing="1.5" '
                 'fill="#5e574a" text-anchor="end">')
    parts.append(f'<text x="{W - PAD_R - 8}" y="{PAD_T + 18}">UTOPIA · unreachable</text>')
    parts.append(f'<text x="{W - PAD_R - 8}" y="{H - PAD_B - 8}">PIXEL-LOSS RIDGE</text>')
    parts.append('</g>')
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="9" letter-spacing="1.5" '
                 'fill="#5e574a" text-anchor="start">')
    parts.append(f'<text x="{PAD_L + 8}" y="{PAD_T + 18}">GAN CLUSTER</text>')
    parts.append(f'<text x="{PAD_L + 8}" y="{H - PAD_B - 8}">CLASSICAL FLOOR</text>')
    parts.append('</g>')

    # Data dots
    parts.append('<g>')
    by_set = {s: [] for s in SETS}
    for row in rows:
        m = row["method"]
        fam = FAMILY.get(m)
        if not fam:
            continue
        color = FAMILY_COLOR[fam]
        for s in SETS:
            psnr = float(row[f"{s}/PSNR"])
            lpips = float(row[f"{s}/LPIPS"])
            by_set[s].append((m, fam, color, x(psnr), y(lpips), psnr, lpips))

    # Different marker shape per set so you can see set-to-set drift within a method
    SHAPES = {
        "Set5":      ("circle",   None),
        "Set14":     ("rect",     None),
        "BSD100":    ("triangle", None),
        "Urban100":  ("diamond",  None),
    }

    def marker(shape: str, cx: float, cy: float, color: str, r: float = 6.5) -> str:
        if shape == "circle":
            return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" fill-opacity="0.85" stroke="#0e0d0b" stroke-width="1.2"/>'
        if shape == "rect":
            return f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{r * 2}" height="{r * 2}" fill="{color}" fill-opacity="0.85" stroke="#0e0d0b" stroke-width="1.2"/>'
        if shape == "triangle":
            return (f'<polygon points="{cx:.1f},{cy - r:.1f} '
                    f'{cx + r * 0.95:.1f},{cy + r * 0.8:.1f} '
                    f'{cx - r * 0.95:.1f},{cy + r * 0.8:.1f}" '
                    f'fill="{color}" fill-opacity="0.85" stroke="#0e0d0b" stroke-width="1.2"/>')
        if shape == "diamond":
            return (f'<polygon points="{cx:.1f},{cy - r:.1f} '
                    f'{cx + r:.1f},{cy:.1f} '
                    f'{cx:.1f},{cy + r:.1f} '
                    f'{cx - r:.1f},{cy:.1f}" '
                    f'fill="{color}" fill-opacity="0.85" stroke="#0e0d0b" stroke-width="1.2"/>')
        return ''

    for s, items in by_set.items():
        shape, _ = SHAPES[s]
        for m, fam, color, cx, cy, psnr, lpips in items:
            parts.append(
                f'<g><title>{m} · {s} · PSNR={psnr:.2f} dB · LPIPS={lpips:.3f}</title>'
                + marker(shape, cx, cy, color) + '</g>'
            )
    parts.append('</g>')

    # Shape legend (set markers)
    legend_x = PAD_L + 12
    legend_y = H - PAD_B - 20
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="9" '
                 'letter-spacing="1.5" fill="#b3aa97">')
    parts.append(f'<text x="{legend_x}" y="{legend_y - 28}" fill="#5e574a">SHAPE = TEST SET</text>')
    sx = legend_x + 6
    for i, (s, (shape, _)) in enumerate(SHAPES.items()):
        sy_dot = legend_y - 10 + i * 14
        parts.append(marker(shape, sx, sy_dot, '#b3aa97', r=4.5))
        parts.append(f'<text x="{sx + 14}" y="{sy_dot + 3}">{s.upper()}</text>')
    parts.append('</g>')

    parts.append('</svg>')
    return '\n'.join(parts)


# ---- HTML template --------------------------------------------------------

def family_card(slug: str) -> str:
    info = FAMILY_INFO[slug]
    color = FAMILY_COLOR[slug]
    members = [m for m, f in FAMILY.items() if f == slug]
    members_html = "".join(
        f"<li><span class='m-name'>{METHOD_META[m]['label']}</span>"
        f"<span class='m-year'>{METHOD_META[m]['year']}</span></li>"
        for m in members
    )
    return f"""
<article class="fcard" style="--fam:{color};">
  <header>
    <span class="swatch"></span>
    <h3>{info['name']}</h3>
  </header>
  <p class="philo">{info['philosophy']}</p>
  <dl class="kv">
    <dt>Loss</dt><dd>{info['loss']}</dd>
    <dt>Training</dt><dd>{info['training']}</dd>
    <dt>Position</dt><dd>{info['position']}</dd>
  </dl>
  <ul class="members">{members_html}</ul>
</article>
"""


def method_card(method: str, rows: dict) -> str:
    fam = FAMILY[method]
    color = FAMILY_COLOR[fam]
    meta = METHOD_META[method]
    set5 = rows[method]
    psnr = float(set5["Set5/PSNR"])
    lpips = float(set5["Set5/LPIPS"])
    return f"""
<article class="mcard fam-{fam}" style="--fam:{color};">
  <div class="m-stripe"></div>
  <header>
    <h4>{meta['label']}</h4>
    <span class="fam-chip">{fam.upper()}</span>
  </header>
  <dl class="kv">
    <dt>Year</dt><dd>{meta['year']}</dd>
    <dt>Params</dt><dd>{meta['params']}</dd>
    <dt>Kernel</dt><dd>{meta['kernel']}</dd>
  </dl>
  <div class="metrics">
    <div><span class="k">PSNR · Set5</span><span class="v">{psnr:.2f}<span class="u">dB</span></span></div>
    <div><span class="k">LPIPS · Set5</span><span class="v">{lpips:.3f}</span></div>
  </div>
  <p class="char">{meta['char']}</p>
</article>
"""


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght,SOFT@9..144,300..900,0..100&family=JetBrains+Mono:wght@300;400;500;700&display=swap');

:root {
  --bg:           #0e0d0b;
  --bg-card:      #16140f;
  --bg-card-2:    #1c1a14;
  --rule:         #2b261d;
  --ink:          #ece4d3;
  --ink-dim:      #b3aa97;
  --ink-faint:    #5e574a;
  --copper:       #c8985a;
  --copper-warm:  #e5b478;

  --fam-classical:   #a89576;
  --fam-cnn:         #7ba39a;
  --fam-transformer: #9785c3;
  --fam-gan:         #e58a4a;
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  background: var(--bg);
  color: var(--ink);
  font-family: 'Fraunces', 'Times New Roman', serif;
  font-weight: 300;
  font-variation-settings: 'opsz' 14;
  line-height: 1.55;
  min-height: 100vh;
  background-image:
    radial-gradient(ellipse at 20% 0%,   rgba(200,152,90,0.06), transparent 50%),
    radial-gradient(ellipse at 100% 100%, rgba(229,138,74,0.04), transparent 50%);
}

/* Grain overlay matches app.py */
body::before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 1000;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' seed='3'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 0.4 0'/></filter><rect width='200' height='200' filter='url(%23n)' opacity='0.5'/></svg>");
  opacity: 0.07; mix-blend-mode: overlay;
}

.mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }
em { color: var(--copper-warm); font-style: italic; }

main {
  max-width: 1280px;
  margin: 0 auto;
  padding: 56px 32px 96px;
  position: relative; z-index: 1;
}

/* ---- Hero ---- */
.hero {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 48px;
  align-items: end;
  padding-bottom: 36px;
  border-bottom: 1px solid var(--rule);
  margin-bottom: 64px;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; letter-spacing: 0.22em; text-transform: uppercase;
  color: var(--copper); margin-bottom: 16px;
  display: flex; align-items: center; gap: 12px;
}
.eyebrow::after {
  content: ""; flex: 1; height: 1px;
  background: linear-gradient(to right, var(--copper) 0%, transparent 100%);
  max-width: 220px;
}
.hero h1 {
  font-family: 'Fraunces', serif;
  font-weight: 300;
  font-variation-settings: 'opsz' 144, 'SOFT' 30;
  font-size: clamp(48px, 7vw, 92px);
  line-height: 0.95; letter-spacing: -0.025em;
  margin: 0;
}
.hero h1 em {
  font-style: italic; font-weight: 400;
  font-variation-settings: 'opsz' 144, 'SOFT' 80;
  color: var(--copper-warm);
}
.hero .sub {
  margin-top: 22px;
  font-size: 17px; line-height: 1.55;
  color: var(--ink-dim); max-width: 600px;
}
.hero .meta {
  display: flex; flex-direction: column; gap: 6px;
  text-align: right;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; color: var(--ink-faint);
}
.hero .meta .k { color: var(--ink-dim); }
.hero .meta .v { color: var(--copper); }

/* ---- Section headers ---- */
section { margin-bottom: 88px; }
section > h2 {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; letter-spacing: 0.28em; text-transform: uppercase;
  color: var(--copper); font-weight: 500;
  margin: 0 0 8px 0;
  display: flex; align-items: center; gap: 16px;
}
section > h2::after {
  content: ""; flex: 1; height: 1px; background: var(--rule);
}
section > h2 + .lede {
  font-family: 'Fraunces', serif;
  font-size: 32px; line-height: 1.15; letter-spacing: -0.015em;
  font-weight: 300; color: var(--ink);
  margin: 12px 0 32px 0; max-width: 820px;
}
section > h2 + .lede em {
  font-style: italic; color: var(--copper-warm);
  font-variation-settings: 'opsz' 32, 'SOFT' 80;
}

/* ---- Family cards ---- */
.family-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 18px;
}
.fcard {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 22px 22px 20px;
  position: relative;
  display: flex; flex-direction: column; gap: 14px;
}
.fcard::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: var(--fam);
}
.fcard header {
  display: flex; align-items: center; gap: 12px;
}
.fcard .swatch {
  width: 16px; height: 16px; background: var(--fam); display: inline-block;
}
.fcard h3 {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; letter-spacing: 0.2em;
  color: var(--fam); font-weight: 600;
  margin: 0;
}
.fcard .philo {
  font-size: 14px; line-height: 1.55; color: var(--ink-dim);
  margin: 0; flex: 1;
}
.fcard .kv {
  margin: 0; padding: 12px 0 0;
  border-top: 1px solid var(--rule);
  display: grid; grid-template-columns: 70px 1fr; gap: 4px 12px;
  font-family: 'JetBrains Mono', monospace; font-size: 10px;
}
.fcard .kv dt {
  color: var(--ink-faint); letter-spacing: 0.15em; text-transform: uppercase;
}
.fcard .kv dd {
  color: var(--ink-dim); margin: 0; line-height: 1.4;
}
.fcard .members {
  list-style: none; padding: 0; margin: 0;
  font-family: 'JetBrains Mono', monospace; font-size: 10px;
}
.fcard .members li {
  display: flex; justify-content: space-between;
  padding: 4px 0; border-top: 1px dashed var(--rule);
  letter-spacing: 0.1em;
}
.fcard .members li:first-child { border-top: none; }
.fcard .members .m-name { color: var(--ink); }
.fcard .members .m-year { color: var(--ink-faint); }

/* ---- Plane ---- */
.plane-wrap {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 28px 24px 14px;
  position: relative;
}
.plane-wrap::before, .plane-wrap::after {
  content: ""; position: absolute; width: 14px; height: 14px;
  border: 1px solid var(--copper);
}
.plane-wrap::before { top: -1px; left: -1px; border-right: none; border-bottom: none; }
.plane-wrap::after  { bottom: -1px; right: -1px; border-left: none; border-top: none; }
.plane-wrap svg { display: block; width: 100%; height: auto; }
.plane-caption {
  margin-top: 14px;
  padding: 0 4px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; letter-spacing: 0.15em; text-transform: uppercase;
  color: var(--ink-faint);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 16px;
}
.plane-color-key {
  display: flex; gap: 18px; flex-wrap: wrap;
}
.plane-color-key .leg { display: flex; align-items: center; gap: 6px; color: var(--ink-dim); }
.plane-color-key .leg .dot {
  width: 10px; height: 10px; display: inline-block; background: var(--c);
}

/* ---- Method registry ---- */
.method-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
}
.mcard {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 18px 18px 16px;
  display: flex; flex-direction: column; gap: 12px;
  position: relative;
}
.mcard .m-stripe {
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: var(--fam);
}
.mcard header {
  display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
}
.mcard h4 {
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px; letter-spacing: 0.15em;
  color: var(--fam); margin: 0; font-weight: 600;
}
.mcard .fam-chip {
  font-family: 'JetBrains Mono', monospace;
  font-size: 8px; letter-spacing: 0.18em;
  color: var(--bg); background: var(--fam);
  padding: 3px 7px;
}
.mcard .kv {
  margin: 0; display: grid;
  grid-template-columns: 60px 1fr; gap: 3px 10px;
  font-family: 'JetBrains Mono', monospace; font-size: 10px;
}
.mcard .kv dt {
  color: var(--ink-faint); letter-spacing: 0.15em; text-transform: uppercase;
}
.mcard .kv dd { color: var(--ink-dim); margin: 0; }
.mcard .metrics {
  border-top: 1px solid var(--rule); padding-top: 10px;
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
  font-family: 'JetBrains Mono', monospace;
}
.mcard .metrics .k {
  display: block; color: var(--ink-faint);
  font-size: 9px; letter-spacing: 0.15em; text-transform: uppercase;
  margin-bottom: 4px;
}
.mcard .metrics .v {
  display: block; color: var(--ink);
  font-size: 18px; font-weight: 500; font-variant-numeric: tabular-nums;
}
.mcard .metrics .u {
  font-size: 9px; color: var(--ink-faint); margin-left: 2px;
}
.mcard .char {
  font-size: 12px; line-height: 1.55; color: var(--ink-dim);
  margin: 0; font-style: italic;
}

/* ---- Qualitative hero figure ---- */
.qual-wrap {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 22px;
}
.qual-wrap img {
  display: block; width: 100%; height: auto;
  border: 1px solid var(--rule);
}
.qual-caption {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; letter-spacing: 0.15em;
  color: var(--ink-faint); margin-top: 14px; text-align: center;
}

/* ---- Footer ---- */
footer {
  margin-top: 96px; padding-top: 32px;
  border-top: 1px solid var(--rule);
  display: flex; justify-content: space-between; align-items: baseline;
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; letter-spacing: 0.18em; text-transform: uppercase;
  color: var(--ink-faint);
}
footer .links { display: flex; gap: 24px; }
footer .links a { color: var(--copper); text-decoration: none; border-bottom: 1px solid transparent; }
footer .links a:hover { border-bottom-color: var(--copper); }

/* ---- Responsive ---- */
@media (max-width: 1000px) {
  .family-grid { grid-template-columns: repeat(2, 1fr); }
  .method-grid { grid-template-columns: repeat(2, 1fr); }
  .hero { grid-template-columns: 1fr; }
  .hero .meta { text-align: left; }
}
@media print {
  body::before { display: none; }
  body { background: white; color: black; }
  section { page-break-inside: avoid; }
}
"""


def main() -> None:
    # Read benchmark
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    rows_by_method = {r["method"]: r for r in rows}

    # Family cards (in temperature order)
    fcards = "\n".join(family_card(s) for s in FAMILY_ORDER)

    # Plane SVG
    plane_svg = build_plane_svg(rows)

    # Method cards (in temperature order, then by year within family)
    method_order = []
    for slug in FAMILY_ORDER:
        members = [m for m, f in FAMILY.items() if f == slug]
        method_order.extend(members)
    mcards = "\n".join(method_card(m, rows_by_method) for m in method_order)

    # Family color key for the plane caption
    color_key = "".join(
        f"<span class='leg' style='--c:{FAMILY_COLOR[s]};'>"
        f"<span class='dot'></span>{FAMILY_INFO[s]['name'].split(' ')[0]}</span>"
        for s in FAMILY_ORDER
    )

    # F4 hero grid as base64
    if F4_PATH.exists():
        mime, _ = mimetypes.guess_type(str(F4_PATH))
        b64 = base64.b64encode(F4_PATH.read_bytes()).decode("ascii")
        qual_img = f'<img src="data:{mime or "image/png"};base64,{b64}" alt="qualitative grid"/>'
    else:
        qual_img = '<div style="color:#5e574a;padding:48px;text-align:center;">missing report/figures/F4_qualitative_grid.png</div>'

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Super-Resolution · Four Families · Companion to the Report</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>{CSS}</style>
</head>
<body>
<main>

<header class="hero">
  <div>
    <div class="eyebrow">SR×4 · COMPANION TO THE REPORT</div>
    <h1>Four families,<br/><em>one curve.</em></h1>
    <p class="sub">
      Eight super-resolution methods, four method families, one perception–distortion
      tradeoff. This page color-codes every method by its family — <em>classical</em>,
      <em>CNN</em>, <em>transformer</em>, <em>GAN</em> — so that when you see eight
      reconstructions side by side, you can tell at a glance which is which and where
      it sits on the tradeoff curve.
    </p>
  </div>
  <div class="meta">
    <div><span class="k">METHODS</span> · <span class="v">8</span></div>
    <div><span class="k">FAMILIES</span> · <span class="v">4</span></div>
    <div><span class="k">SETS</span> · <span class="v">4</span></div>
    <div><span class="k">SCALE</span> · <span class="v">×4</span></div>
    <div><span class="k">LAB</span> · <span class="v">FPT · MASTER AI</span></div>
  </div>
</header>

<section id="taxonomy">
  <h2>The taxonomy</h2>
  <p class="lede">Four ways of <em>inverting</em> a 4× downscale, ordered by the
  temperature gradient that runs from <em>distortion</em> to <em>perception</em>.</p>
  <div class="family-grid">
    {fcards}
  </div>
</section>

<section id="plane">
  <h2>The plane</h2>
  <p class="lede">32 points — every <em>(method, test set)</em> pair. Color is family;
  shape is test set. The diagonal frontier is the perception–distortion tradeoff
  in our own data.</p>
  <div class="plane-wrap">
    {plane_svg}
  </div>
  <div class="plane-caption">
    <div class="plane-color-key">
      {color_key}
    </div>
    <div>SET5 · SET14 · BSD100 · URBAN100  ·  HOVER FOR EXACT VALUES</div>
  </div>
</section>

<section id="registry">
  <h2>The registry</h2>
  <p class="lede">Eight methods, every one keyed to its family color. Set5 numbers
  shown — the full benchmark spans <em>four sets × three metrics</em> in the report.</p>
  <div class="method-grid">
    {mcards}
  </div>
</section>

<section id="qual">
  <h2>Side by side</h2>
  <p class="lede">The same image, processed by every method. The visible signature
  of each family is what the numbers <em>cannot</em> show.</p>
  <div class="qual-wrap">
    {qual_img}
    <div class="qual-caption">
      F4 · 4 test sets × 7 methods · column order: bicubic, lanczos, srcnn, swinir, esrgan, real-esrgan, HR
    </div>
  </div>
</section>

<footer>
  <div>SUPER-RESOLUTION · PERCEPTION–DISTORTION REPORT · FPT MASTER AI</div>
  <div class="links">
    <a href="report.html">REPORT (EN)</a>
    <a href="report.vi.html">BÁO CÁO (VI)</a>
    <span style="color:var(--ink-faint);">LIVE DEMO · python app.py</span>
  </div>
</footer>

</main>
</body>
</html>
"""

    OUT.write_text(html, encoding="utf-8")
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT} ({kb:,.1f} KB)")


if __name__ == "__main__":
    main()
