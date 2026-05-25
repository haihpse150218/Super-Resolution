"""Super-Resolution Lab — interactive comparison demo.

Upload an HR image and see how bicubic, ESRGAN, and Real-ESRGAN each
reconstruct a 4× downscaled version of it. The HR is reserved as ground
truth so PSNR / SSIM / LPIPS can be computed per method.

If the input is already low-res (no HR available), enable "LR-only mode"
to just upscale without metrics.

Run:
    python app.py                   # default http://127.0.0.1:7860
    python app.py --share           # public Gradio URL
    python app.py --host 0.0.0.0    # LAN-accessible

Methods auto-appear when their checkpoints exist in the registry:
    bicubic / lanczos (always)
    srcnn / esrgan / realesrgan / swinir  (only if registered via registry.json)
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from classic import bicubic as _bicubic                    # noqa: E402
from classic import interp as _interp                      # noqa: E402
from deeplearning import registry                          # noqa: E402
from shared import degrade as _degrade                     # noqa: E402
from shared import metrics as _metrics                     # noqa: E402


# Order matters: this is also the visual left-to-right order in the comparison row.
DL_CANDIDATES = ("srcnn", "swinir", "esrgan", "realesrgan")


# --- Styling -----------------------------------------------------------------

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght,SOFT@9..144,300..900,0..100&family=JetBrains+Mono:wght@300;400;500;700&display=swap');

:root,
.gradio-container {
  --bg:           #0e0d0b;
  --bg-card:      #16140f;
  --bg-card-2:    #1c1a14;
  --rule:         #2b261d;
  --ink:          #ece4d3;
  --ink-dim:      #b3aa97;
  --ink-faint:    #5e574a;
  --copper:       #c8985a;
  --copper-warm:  #e5b478;
  --hi:           #f5a96e;
  --warn:         #d96b48;

  /* Method family palette — temperature gradient mapping to perception-distortion axis.
     Cool/quiet families on the distortion side, hot/loud families on the perception side. */
  --fam-classical:    #a89576;  /* warm bronze dust — deterministic baseline */
  --fam-cnn:          #7ba39a;  /* verdigris — oxidized copper, shallow learning */
  --fam-transformer:  #9785c3;  /* twilight indigo — attention, modern pixel-loss */
  --fam-gan:          #e58a4a;  /* incandescent copper — adversarial, perception */
  --fam-ref:          #5e574a;  /* ink-faint — reference panels (LR / HR) */
}

.gradio-container,
.gradio-container * {
  font-family: 'Fraunces', 'Times New Roman', serif !important;
}

.gradio-container .mono, .mono, code, pre, kbd, samp,
.gradio-container input[type="number"] {
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}

.gradio-container {
  background: var(--bg) !important;
  color: var(--ink) !important;
  min-height: 100vh;
  /* film grain overlay */
  background-image:
    radial-gradient(ellipse at 20% 0%, rgba(200,152,90,0.06), transparent 50%),
    radial-gradient(ellipse at 100% 100%, rgba(217,107,72,0.04), transparent 50%);
}

.gradio-container::before {
  content: "";
  position: fixed; inset: 0; pointer-events: none;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' seed='3'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 0.4 0'/></filter><rect width='200' height='200' filter='url(%23n)' opacity='0.5'/></svg>");
  opacity: 0.07;
  mix-blend-mode: overlay;
  z-index: 999;
}

.gradio-container .main { max-width: 1400px !important; margin: 0 auto !important; padding: 48px 32px 80px !important; }

/* --- Header ----------------------------------------------------------------- */

#hero {
  margin-bottom: 56px;
  padding-bottom: 32px;
  border-bottom: 1px solid var(--rule);
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 48px;
  align-items: end;
}

#hero .eyebrow {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px;
  letter-spacing: 0.22em;
  color: var(--copper);
  text-transform: uppercase;
  margin-bottom: 16px;
  display: flex; align-items: center; gap: 12px;
}
#hero .eyebrow::after {
  content: "";
  flex: 1; height: 1px;
  background: linear-gradient(to right, var(--copper) 0%, transparent 100%);
  max-width: 200px;
}

#hero h1 {
  font-family: 'Fraunces', serif !important;
  font-weight: 300;
  font-variation-settings: 'opsz' 144, 'SOFT' 30;
  font-size: clamp(48px, 7vw, 88px);
  line-height: 0.95;
  letter-spacing: -0.025em;
  color: var(--ink);
  margin: 0;
}
#hero h1 em {
  font-style: italic;
  font-weight: 400;
  font-variation-settings: 'opsz' 144, 'SOFT' 80;
  color: var(--copper-warm);
}

#hero .sub {
  margin-top: 24px;
  font-size: 17px;
  line-height: 1.55;
  color: var(--ink-dim);
  max-width: 540px;
  font-weight: 300;
  font-variation-settings: 'opsz' 14;
}

#hero .meta {
  display: flex; flex-direction: column; gap: 6px;
  text-align: right;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px;
  color: var(--ink-faint);
}
#hero .meta .k { color: var(--ink-dim); }
#hero .meta .v { color: var(--copper); }

/* --- Controls panel --------------------------------------------------------- */

#controls {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  border-radius: 0;
  padding: 28px 32px;
  margin-bottom: 32px;
  position: relative;
}
#controls::before, #controls::after {
  content: ""; position: absolute; width: 14px; height: 14px;
  border: 1px solid var(--copper);
}
#controls::before { top: -1px; left: -1px; border-right: none; border-bottom: none; }
#controls::after  { bottom: -1px; right: -1px; border-left: none; border-top: none; }

#controls .gr-form { background: transparent !important; border: none !important; }

/* image upload look */
.gradio-container .image-container,
.gradio-container [data-testid="image"] {
  background: var(--bg-card-2) !important;
  border: 1px dashed var(--rule) !important;
  border-radius: 0 !important;
}

.gradio-container button.primary,
.gradio-container button[variant="primary"] {
  background: var(--copper) !important;
  color: var(--bg) !important;
  border: none !important;
  border-radius: 0 !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 12px !important;
  letter-spacing: 0.15em !important;
  text-transform: uppercase !important;
  padding: 14px 28px !important;
  font-weight: 600 !important;
  transition: all 0.2s ease !important;
}
.gradio-container button.primary:hover {
  background: var(--copper-warm) !important;
  transform: translateY(-1px);
}

.gradio-container button.secondary {
  background: transparent !important;
  color: var(--ink-dim) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 0 !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
}
.gradio-container button.secondary:hover {
  color: var(--copper) !important;
  border-color: var(--copper) !important;
}

/* radios/checkboxes */
.gradio-container label,
.gradio-container .gr-form label {
  color: var(--ink-dim) !important;
  font-size: 11px !important;
  letter-spacing: 0.15em !important;
  text-transform: uppercase !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-weight: 400 !important;
}

.gradio-container input[type="text"],
.gradio-container textarea {
  background: var(--bg-card-2) !important;
  color: var(--ink) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 0 !important;
  font-family: 'JetBrains Mono', monospace !important;
}

/* radio buttons */
.gradio-container .gr-radio input[type="radio"] + span,
.gradio-container .gr-checkboxgroup input + span {
  color: var(--ink-dim) !important;
}

.gradio-container .wrap label.selected,
.gradio-container .wrap label[data-selected="true"] {
  background: var(--copper) !important;
  color: var(--bg) !important;
  border-color: var(--copper) !important;
}

/* --- Comparison strip ------------------------------------------------------- */

#comparison {
  margin-top: 24px;
}

#comparison h2 {
  font-family: 'Fraunces', serif !important;
  font-size: 14px;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--copper);
  margin: 0 0 20px 0;
  font-weight: 400;
}

.panel {
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 0;
  position: relative;
  display: flex; flex-direction: column;
}

/* Family accent — 3px top strip and tinted method name. Color does the work. */
.panel { --fam: var(--copper); }
.panel.fam-classical   { --fam: var(--fam-classical); }
.panel.fam-cnn         { --fam: var(--fam-cnn); }
.panel.fam-transformer { --fam: var(--fam-transformer); }
.panel.fam-gan         { --fam: var(--fam-gan); }
.panel.fam-ref         { --fam: var(--fam-ref); }

.panel::before {
  content: "";
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: var(--fam);
  opacity: 0.85;
}
/* Reference panels (LR, HR) keep the accent bar dashed and faint to read as "not a method" */
.panel.fam-ref::before {
  background: repeating-linear-gradient(
    to right, var(--fam) 0 4px, transparent 4px 8px
  );
  opacity: 0.55;
}

.panel .ph {
  padding: 12px 16px 10px;
  border-bottom: 1px solid var(--rule);
  display: flex; justify-content: space-between; align-items: baseline;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 10px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}
.panel .ph .name { color: var(--fam); }
.panel .ph .tag  { color: var(--ink-faint); font-size: 9px; }
.panel.fam-ref .ph .name { color: var(--ink-dim); }

/* --- Family legend --------------------------------------------------------- */

#family-legend {
  margin-top: 18px;
  padding: 14px 18px;
  border: 1px solid var(--rule);
  background: var(--bg-card);
  display: flex;
  align-items: center;
  gap: 28px;
  flex-wrap: wrap;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 10px;
  letter-spacing: 0.15em;
  text-transform: uppercase;
}
#family-legend .axis-label {
  color: var(--ink-faint);
  font-size: 9px;
  letter-spacing: 0.22em;
  margin-right: 8px;
}
#family-legend .arrow {
  color: var(--ink-faint);
  font-size: 9px;
  letter-spacing: 0.1em;
}
#family-legend .leg {
  display: flex; align-items: center; gap: 8px;
  color: var(--ink-dim);
}
#family-legend .leg .dot {
  width: 12px; height: 12px;
  background: var(--swatch);
  display: inline-block;
  flex-shrink: 0;
}
#family-legend .leg .name {
  color: var(--swatch);
  font-weight: 600;
  letter-spacing: 0.18em;
}
#family-legend .leg .qual {
  color: var(--ink-faint);
  font-size: 9px;
}

/* --- Charts ---------------------------------------------------------------- */

#charts {
  margin-top: 24px;
  background: var(--bg-card);
  border: 1px solid var(--rule);
  padding: 22px 24px 22px;
  position: relative;
}
#charts::before, #charts::after {
  content: ""; position: absolute; width: 14px; height: 14px;
  border: 1px solid var(--copper);
}
#charts::before { top: -1px; left: -1px; border-right: none; border-bottom: none; }
#charts::after  { bottom: -1px; right: -1px; border-left: none; border-top: none; }

#charts h3 {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px; letter-spacing: 0.22em; text-transform: uppercase;
  color: var(--copper); font-weight: 500;
  margin: 0 0 18px 0;
  display: flex; align-items: center; gap: 14px;
}
#charts h3::after {
  content: ""; flex: 1; height: 1px; background: var(--rule);
}

#charts .charts-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
  align-items: start;
}
#charts .chart-svg {
  display: block;
  width: 100%;
  height: auto;
  background: var(--bg-card-2);
  border: 1px solid var(--rule);
}
#charts .chart-note {
  background: var(--bg-card-2);
  border: 1px solid var(--rule);
  padding: 18px 20px;
  font-size: 13px;
  line-height: 1.6;
  color: var(--ink-dim);
  font-weight: 300;
}
#charts .chart-note p { margin: 0; }
#charts .chart-note strong { color: var(--copper-warm); font-weight: 500; }
#charts .chart-note em { color: var(--hi); font-style: italic; }

.panel .body {
  background: #000;
  aspect-ratio: 1 / 1;
  position: relative;
  overflow: hidden;
  display: flex; align-items: center; justify-content: center;
}
.panel .body img { width: 100%; height: 100%; object-fit: cover; }
.panel .body .placeholder {
  color: var(--ink-faint);
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px;
  letter-spacing: 0.15em;
  text-transform: uppercase;
}

.panel .stats {
  padding: 14px 16px 12px;
  border-top: 1px solid var(--rule);
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 10px;
}
.panel .stats .stat { display: flex; flex-direction: column; }
.panel .stats .stat .k {
  color: var(--ink-faint);
  letter-spacing: 0.15em;
  text-transform: uppercase;
  font-size: 9px;
  margin-bottom: 4px;
}
.panel .stats .stat .v {
  color: var(--ink);
  font-size: 15px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.panel .stats .stat.best .v { color: var(--copper-warm); }
.panel .stats .stat.worst .v { color: var(--ink-faint); }

.panel.computing {
  border-color: var(--copper);
  animation: pulse 1.4s ease-in-out infinite;
}
@keyframes pulse {
  0%,100% { box-shadow: 0 0 0 0 rgba(200,152,90,0.0); }
  50%     { box-shadow: 0 0 0 4px rgba(200,152,90,0.18); }
}

/* --- Footer / Notes --------------------------------------------------------- */

#notes {
  margin-top: 64px;
  padding-top: 32px;
  border-top: 1px solid var(--rule);
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 48px;
}
#notes h3 {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11px;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--copper);
  margin: 0 0 12px 0;
  font-weight: 500;
}
#notes p {
  font-size: 14px;
  line-height: 1.6;
  color: var(--ink-dim);
  margin: 0 0 8px 0;
  font-weight: 300;
}
#notes em {
  color: var(--copper-warm);
  font-style: italic;
}

/* footer signature */
#sign {
  margin-top: 56px;
  display: flex; justify-content: space-between; align-items: baseline;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 10px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--ink-faint);
}
#sign .colophon { color: var(--ink-faint); }

/* hide some default Gradio chrome we don't want */
.gradio-container footer { display: none !important; }
.gradio-container .show-api { display: none !important; }
"""


# --- Inference plumbing ------------------------------------------------------

def _list_dl_methods() -> list[str]:
    """Methods that currently have a registered weights.pth in registry."""
    out = []
    for name in DL_CANDIDATES:
        try:
            ckpt_dir = registry.resolve(name)
            if (ckpt_dir / "weights.pth").exists():
                out.append(name)
        except FileNotFoundError:
            continue
    return out


def _method_label(name: str) -> str:
    """Pretty label for the panel header."""
    if name == "bicubic":  return "BICUBIC"
    if name == "lanczos":  return "LANCZOS"
    if name == "srcnn":    return "SRCNN"
    if name == "esrgan":   return "ESRGAN"
    if name == "realesrgan": return "REAL-ESRGAN"
    if name == "swinir":     return "SWIN-IR"
    return name.upper()


# Family hex codes mirror the --fam-* CSS variables. Used by the SVG charts
# below, which can't read CSS custom properties from inside a data URI.
FAM_HEX = {
    "classical":   "#a89576",
    "cnn":         "#7ba39a",
    "transformer": "#9785c3",
    "gan":         "#e58a4a",
    "ref":         "#5e574a",
    "":            "#c8985a",  # fallback (copper)
}


_METHOD_FAMILY = {
    # slug → CSS class suffix (matches --fam-* variable), short tag, year qualifier
    "bicubic":     {"slug": "classical",   "tag": "cubic · 16 neighbors",     "year": "deterministic"},
    "lanczos":     {"slug": "classical",   "tag": "windowed sinc",            "year": "deterministic"},
    "bilinear":    {"slug": "classical",   "tag": "triangle kernel",          "year": "deterministic"},
    "nearest":     {"slug": "classical",   "tag": "block copy",               "year": "deterministic"},
    "srcnn":       {"slug": "cnn",         "tag": "3-layer · MSE loss",       "year": "2014"},
    "esrgan":      {"slug": "gan",         "tag": "RRDB · perceptual",        "year": "2018"},
    "realesrgan":  {"slug": "gan",         "tag": "RRDB · real-deg.",         "year": "2021"},
    "swinir":      {"slug": "transformer", "tag": "swin attention · L1",      "year": "2021"},
}


def _method_family(name: str) -> dict:
    """Return {slug, tag, year} for a method; empty dict for unknown methods."""
    return _METHOD_FAMILY.get(name, {})


def _method_tag(name: str) -> str:
    """Backwards-compat: short tag string, e.g. for log lines."""
    f = _method_family(name)
    if not f: return ""
    return f"{f['slug']} · {f['year']}"


# --- Inline SVG charts -------------------------------------------------------

def _pd_plane_svg(valid: list[tuple]) -> str:
    """Mini perception-distortion plane for the current image's run.

    `valid` is a list of (method_name, result_dict) where each result has
    `psnr` and `lpips`. X = PSNR, Y = LPIPS (auto-scaled to the run's range,
    with 10% padding). Top = better perception (LPIPS small).
    """
    W, H = 460, 300
    PAD_L, PAD_R, PAD_T, PAD_B = 56, 18, 30, 48
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    psnrs = [r["psnr"] for _, r in valid]
    lpipss = [r["lpips"] for _, r in valid]
    p_min, p_max = min(psnrs), max(psnrs)
    l_min, l_max = min(lpipss), max(lpipss)
    p_range = max(p_max - p_min, 2.0)
    l_range = max(l_max - l_min, 0.10)
    p_lo, p_hi = p_min - 0.1 * p_range, p_max + 0.1 * p_range
    l_lo, l_hi = max(0.0, l_min - 0.1 * l_range), l_max + 0.1 * l_range

    def xx(p: float) -> float: return PAD_L + (p - p_lo) / (p_hi - p_lo) * pw
    def yy(lp: float) -> float: return PAD_T + (lp - l_lo) / (l_hi - l_lo) * ph

    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart-svg" '
             'role="img" aria-label="Perception-distortion plane for this image">']
    parts.append(f'<rect x="{PAD_L}" y="{PAD_T}" width="{pw}" height="{ph}" '
                 'fill="#0e0d0b" stroke="#2b261d"/>')
    # 4×4 grid
    for i in range(1, 4):
        gx = PAD_L + pw * i / 4
        gy = PAD_T + ph * i / 4
        parts.append(f'<line x1="{gx:.1f}" y1="{PAD_T}" x2="{gx:.1f}" y2="{PAD_T+ph}" '
                     'stroke="#2b261d" stroke-width="0.5"/>')
        parts.append(f'<line x1="{PAD_L}" y1="{gy:.1f}" x2="{PAD_L+pw}" y2="{gy:.1f}" '
                     'stroke="#2b261d" stroke-width="0.5"/>')
    # tick labels
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="9" fill="#5e574a">')
    for v in (p_lo, (p_lo + p_hi) / 2, p_hi):
        parts.append(f'<text x="{xx(v):.1f}" y="{PAD_T+ph+14}" text-anchor="middle">{v:.1f}</text>')
    for v in (l_lo, (l_lo + l_hi) / 2, l_hi):
        parts.append(f'<text x="{PAD_L-6}" y="{yy(v)+3:.1f}" text-anchor="end">{v:.3f}</text>')
    parts.append('</g>')
    # axis titles
    parts.append(
        f'<text x="{PAD_L+pw/2:.1f}" y="{H-10}" text-anchor="middle" '
        'fill="#b3aa97" font-family="JetBrains Mono, monospace" '
        'font-size="9" letter-spacing="1.5">'
        'PSNR (dB)  →  distortion better</text>')
    parts.append(
        f'<text x="14" y="{PAD_T+ph/2:.1f}" text-anchor="middle" '
        'fill="#b3aa97" font-family="JetBrains Mono, monospace" '
        f'font-size="9" letter-spacing="1.5" transform="rotate(-90 14 {PAD_T+ph/2:.1f})">'
        '↑  LPIPS · perception better</text>')

    # quadrant hints
    parts.append('<g font-family="JetBrains Mono, monospace" font-size="8" '
                 'letter-spacing="1.2" fill="#3a352a">')
    parts.append(f'<text x="{PAD_L+pw-4:.1f}" y="{PAD_T+11}" text-anchor="end">UTOPIA</text>')
    parts.append('</g>')

    # data dots + labels
    parts.append('<g>')
    for m, r in valid:
        fam = _method_family(m).get("slug", "")
        color = FAM_HEX.get(fam, FAM_HEX[""])
        cx, cy = xx(r["psnr"]), yy(r["lpips"])
        label = _method_label(m).replace("REAL-ESRGAN", "REAL-ES.")  # short label
        parts.append(
            '<g>'
            f'<title>{m} · PSNR={r["psnr"]:.2f} dB · LPIPS={r["lpips"]:.3f}</title>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}" '
            f'fill-opacity="0.92" stroke="#0e0d0b" stroke-width="1.4"/>'
            f'<text x="{cx+9:.1f}" y="{cy+3:.1f}" '
            'font-family="JetBrains Mono, monospace" font-size="9" '
            f'fill="{color}">{label}</text>'
            '</g>'
        )
    parts.append('</g>')
    parts.append('</svg>')
    return ''.join(parts)


def _metric_bars_svg(valid: list[tuple], metric: str, *, lower_better: bool,
                     title: str) -> str:
    """Horizontal bar chart, sorted by `metric` (best first).

    `valid` is list of (method_name, result_dict). `metric` is 'psnr' or 'lpips'.
    Family-colored bars; method name on the left, numeric value at the bar end.
    """
    items = sorted(valid, key=lambda mr: mr[1][metric], reverse=not lower_better)
    n = len(items)
    if n == 0:
        return ''
    W = 460
    bar_h = 20
    gap = 8
    PAD_L = 100  # method name column
    PAD_R = 56   # value column
    PAD_T = 36
    PAD_B = 18
    H = PAD_T + PAD_B + n * (bar_h + gap) - gap
    pw = W - PAD_L - PAD_R

    vals = [r[metric] for _, r in items]
    v_max = max(vals) * 1.08 if lower_better else max(vals)
    v_min = 0.0 if lower_better else min(vals) * 0.97
    v_range = max(v_max - v_min, 1e-6)

    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart-svg" '
             f'role="img" aria-label="{title}">']
    parts.append(
        f'<text x="{PAD_L}" y="20" font-family="JetBrains Mono, monospace" '
        'font-size="10" letter-spacing="1.5" fill="#5e574a">'
        f'{title}</text>')
    for i, (m, r) in enumerate(items):
        fam = _method_family(m).get("slug", "")
        color = FAM_HEX.get(fam, FAM_HEX[""])
        y = PAD_T + i * (bar_h + gap)
        v = r[metric]
        bar_w = max(2.0, (v - v_min) / v_range * pw)
        val_str = f'{v:.2f}' if metric == 'psnr' else f'{v:.3f}'
        parts.append(
            f'<text x="{PAD_L-8}" y="{y+bar_h/2+3:.1f}" text-anchor="end" '
            'font-family="JetBrains Mono, monospace" font-size="10" '
            f'fill="{color}">{_method_label(m)}</text>'
        )
        parts.append(
            '<g>'
            f'<title>{m} · {metric.upper()}={val_str}</title>'
            f'<rect x="{PAD_L}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" '
            f'fill="{color}" fill-opacity="0.85" stroke="{color}" stroke-width="1"/>'
            f'<text x="{PAD_L+bar_w+5:.1f}" y="{y+bar_h/2+3:.1f}" '
            'font-family="JetBrains Mono, monospace" font-size="10" '
            f'fill="#ece4d3">{val_str}</text>'
            '</g>'
        )
    parts.append('</svg>')
    return ''.join(parts)


def _charts_html(results: dict, method_order: list[str]) -> str:
    """Render the comparison-charts block: PD plane + two ranked bar charts.

    Returns empty string if no method has metrics yet (LR-only mode skips the
    whole block).
    """
    valid = [(m, results[m]) for m in method_order
             if m in results and 'psnr' in results[m] and 'lpips' in results[m]]
    if not valid:
        return ''
    return (
        "<div id='charts'>"
        "  <h3>Charts · per-image comparison</h3>"
        "  <div class='charts-row'>"
        f"    {_pd_plane_svg(valid)}"
        f"    {_metric_bars_svg(valid, 'lpips', lower_better=True,  title='LPIPS ↓ · perception ranking')}"
        "  </div>"
        "  <div class='charts-row' style='margin-top:14px;'>"
        f"    {_metric_bars_svg(valid, 'psnr',  lower_better=False, title='PSNR ↑ · distortion ranking (dB)')}"
        "    <div class='chart-note'>"
        "      <p><strong>Two rankings.</strong> Sort the same methods by LPIPS and by PSNR —"
        " the order on top is rarely the order on the bottom. That gap <em>is</em> the"
        " perception–distortion tradeoff. The PD-plane at top-left plots both axes at once;"
        " the only empty corner is the unreachable UTOPIA (high PSNR <em>and</em> low LPIPS).</p>"
        "    </div>"
        "  </div>"
        "</div>"
    )


def _build_app(scale: int, device: str | None):
    try:
        import gradio as gr
    except ImportError as e:
        raise ImportError("gradio is required for the demo (pip install gradio)") from e
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _dl_cache: dict[str, object] = {}

    def get_dl(name: str):
        if name not in _dl_cache:
            from deeplearning.infer import load_model
            net, _cfg = load_model(name, device=dev)
            _dl_cache[name] = net
        return _dl_cache[name]

    def upscale_one(method: str, lr_pil: Image.Image) -> tuple[Image.Image, float]:
        t0 = time.perf_counter()
        if method == "bicubic":
            sr = _bicubic.upscale(lr_pil, scale=scale)
        elif method in ("bilinear", "lanczos", "nearest"):
            sr = _interp.upscale(lr_pil, scale=scale, method=method)
        else:
            from deeplearning.infer import infer_image
            net = get_dl(method)
            sr = infer_image(net, lr_pil, dev)
        return sr, (time.perf_counter() - t0) * 1000.0

    dl_methods = _list_dl_methods()
    method_order = ["bicubic"] + [m for m in DL_CANDIDATES if m in dl_methods]

    def render_panel(method: str, img: Image.Image | None, *,
                     dt_ms: float | None = None,
                     psnr: float | None = None,
                     ssim: float | None = None,
                     lpips: float | None = None,
                     best_psnr: bool = False, best_lpips: bool = False,
                     ground_truth: bool = False, lr_panel: bool = False) -> str:
        """Generate the HTML for a single comparison panel.

        The panel takes a `fam-<slug>` class that drives the top accent bar and
        the tinted method name — see the family palette CSS variables. Reference
        panels (LR / HR) get `fam-ref` so they read as 'not a method'.
        """
        if lr_panel:
            name = "LR INPUT"; tag = "÷4 bicubic"
            fam_slug = "ref"
        elif ground_truth:
            name = "HR"; tag = "ground truth"
            fam_slug = "ref"
        else:
            name = _method_label(method)
            fam = _method_family(method)
            tag = f"{fam['year']}" if fam else ""
            fam_slug = fam.get("slug", "")

        if img is None:
            body = "<div class='placeholder'>— awaiting input —</div>"
        else:
            buf = io.BytesIO(); img.save(buf, format="PNG")
            import base64
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            body = f"<img src='data:image/png;base64,{b64}'/>"

        if ground_truth or lr_panel:
            # Reference/input panels — show resolution, no metric stats
            w, h = (img.size if img else (0, 0))
            stats_html = (
                f"<div class='stats'>"
                f"  <div class='stat'><div class='k'>SIZE</div><div class='v'>{w}×{h}</div></div>"
                f"  <div class='stat'></div>"
                f"  <div class='stat'></div>"
                f"</div>"
            )
        elif psnr is None:
            stats_html = (
                "<div class='stats'>"
                "  <div class='stat'><div class='k'>PSNR</div><div class='v'>—</div></div>"
                "  <div class='stat'><div class='k'>LPIPS</div><div class='v'>—</div></div>"
                f"  <div class='stat'><div class='k'>TIME</div><div class='v'>"
                f"{f'{dt_ms:.0f}ms' if dt_ms is not None else '—'}</div></div>"
                "</div>"
            )
        else:
            psnr_cls = "stat best" if best_psnr else "stat"
            lpips_cls = "stat best" if best_lpips else "stat"
            stats_html = (
                "<div class='stats'>"
                f"  <div class='{psnr_cls}'><div class='k'>PSNR</div>"
                f"    <div class='v'>{psnr:.2f}<span style='font-size:10px;color:var(--ink-faint);'>dB</span></div></div>"
                f"  <div class='{lpips_cls}'><div class='k'>LPIPS</div>"
                f"    <div class='v'>{lpips:.3f}</div></div>"
                f"  <div class='stat'><div class='k'>TIME</div>"
                f"    <div class='v'>{dt_ms:.0f}<span style='font-size:10px;color:var(--ink-faint);'>ms</span></div></div>"
                "</div>"
            )

        return (
            f"<div class='panel fam-{fam_slug}'>"
            f"  <div class='ph'><span class='name'>{name}</span><span class='tag'>{tag}</span></div>"
            f"  <div class='body'>{body}</div>"
            f"  {stats_html}"
            f"</div>"
        )

    def family_legend_html() -> str:
        """Color-key for the family taxonomy. Mirrors --fam-* CSS variables.

        The order follows the perception-distortion temperature gradient:
        cool/quiet on the distortion side -> hot/loud on the perception side.
        """
        entries = [
            ("classical",   "CLASSICAL",   "interpolation · no training"),
            ("cnn",         "CNN",         "pixel loss · shallow"),
            ("transformer", "TRANSFORMER", "attention · pixel loss"),
            ("gan",         "GAN",         "adversarial · perceptual loss"),
        ]
        items = []
        for slug, name, qual in entries:
            items.append(
                f"<div class='leg' style='--swatch: var(--fam-{slug});'>"
                f"  <span class='dot'></span>"
                f"  <span class='name'>{name}</span>"
                f"  <span class='qual'>{qual}</span>"
                f"</div>"
            )
        return (
            "<div id='family-legend'>"
            "  <span class='axis-label'>FAMILY ·</span>"
            + "".join(items) +
            "  <span class='arrow' style='margin-left:auto;'>← DISTORTION · PERCEPTION →</span>"
            "</div>"
        )

    def empty_strip(message: str = "upload an HR image to begin") -> str:
        method_cells = [render_panel(m, None) for m in method_order]
        cells = [render_panel("", None, lr_panel=True)] + method_cells + [render_panel("", None, ground_truth=True)]
        return (
            "<div id='comparison'>"
            f"  <h2>Comparison · {message}</h2>"
            f"  <div style='display:grid;grid-template-columns:repeat({len(cells)},1fr);gap:12px;'>"
            + "".join(cells) +
            "  </div>"
            + family_legend_html() +
            "</div>"
        )

    def process(image: Image.Image | None, is_lr: bool):
        """Main pipeline: image -> 5 panels (LR | method1 | method2 | ... | HR)."""
        if image is None:
            yield empty_strip("upload an HR image to begin"), ""
            return

        image = image.convert("RGB")
        info_lines = []

        if is_lr:
            lr_pil = image
            hr_pil = None  # no GT
            info_lines.append(f"INPUT  {lr_pil.size[0]}×{lr_pil.size[1]}  LR mode (no GT)")
        else:
            hr_pil = image
            lr_pil = _degrade.academic_bicubic(hr_pil, scale=scale)
            info_lines.append(f"INPUT  HR {hr_pil.size[0]}×{hr_pil.size[1]}")
            info_lines.append(f"       LR {lr_pil.size[0]}×{lr_pil.size[1]} (bicubic ×{scale} downscale)")

        # Step 1: render the panels with LR + HR known, methods still loading
        results: dict[str, dict] = {}
        cells_html = []

        def cells_now(computing: str | None = None) -> str:
            blocks = []
            # LR (always first)
            blocks.append(render_panel("", lr_pil, lr_panel=True))
            for m in method_order:
                if m in results:
                    r = results[m]
                    blocks.append(render_panel(
                        m, r["img"], dt_ms=r["dt_ms"],
                        psnr=r.get("psnr"), ssim=r.get("ssim"), lpips=r.get("lpips"),
                        best_psnr=r.get("best_psnr", False),
                        best_lpips=r.get("best_lpips", False),
                    ))
                else:
                    panel = render_panel(m, None)
                    if m == computing:
                        panel = panel.replace("<div class='panel'>", "<div class='panel computing'>")
                    blocks.append(panel)
            # HR (always last)
            blocks.append(render_panel("", hr_pil, ground_truth=True))
            return (
                "<div id='comparison'>"
                f"  <h2>Comparison · ×{scale}</h2>"
                f"  <div style='display:grid;grid-template-columns:repeat({len(blocks)},1fr);gap:12px;'>"
                + "".join(blocks) +
                "  </div>"
                + family_legend_html()
                + _charts_html(results, method_order)
                + "</div>"
            )

        # Run each method, yielding after each so the UI updates progressively
        for m in method_order:
            yield cells_now(computing=m), "\n".join(info_lines + [f"computing {m}…"])
            sr, dt_ms = upscale_one(m, lr_pil)
            entry = {"img": sr, "dt_ms": dt_ms}
            if hr_pil is not None:
                try:
                    entry["psnr"] = _metrics.psnr(sr, hr_pil, scale=scale)
                    entry["ssim"] = _metrics.ssim(sr, hr_pil, scale=scale)
                    entry["lpips"] = _metrics.lpips_dist(sr, hr_pil, scale=scale, device=dev)
                except Exception as e:
                    info_lines.append(f"  ! metric failure on {m}: {e}")
            results[m] = entry
            info_lines.append(f"  {m:<14} {dt_ms:7.0f} ms   {sr.size[0]}×{sr.size[1]}")

        # Mark winners across the metric-bearing methods
        if hr_pil is not None and any("psnr" in r for r in results.values()):
            psnr_best = max(((m, r["psnr"]) for m, r in results.items() if "psnr" in r),
                            key=lambda kv: kv[1])[0]
            lpips_best = min(((m, r["lpips"]) for m, r in results.items() if "lpips" in r),
                             key=lambda kv: kv[1])[0]
            results[psnr_best]["best_psnr"] = True
            results[lpips_best]["best_lpips"] = True

        yield cells_now(computing=None), "\n".join(info_lines)

    # ---- Layout ---------------------------------------------------------------

    examples_dir = REPO_ROOT / "data" / "test" / "Set5" / "HR"
    sample_files = sorted(p for p in examples_dir.iterdir() if p.suffix.lower() == ".png") \
        if examples_dir.is_dir() else []

    header_html = f"""
    <div id="hero">
      <div>
        <div class="eyebrow">SRX{scale} · CLASSICAL × DEEP LEARNING</div>
        <h1>Super-Resolution<br/><em>laboratory</em></h1>
        <div class="sub">
          Drop an HR image. Watch it shrink to <span class="mono">¼</span> resolution,
          then reconstruct through four method families — <em>classical</em>,
          <em>CNN</em>, <em>transformer</em>, <em>GAN</em> — side by side.
          Each family carries its own color; the gap between them <em>is</em>
          the perception–distortion tradeoff.
        </div>
      </div>
      <div class="meta">
        <div><span class="k">DEVICE</span> · <span class="v">{('CUDA' if dev.type == 'cuda' else 'CPU')}</span></div>
        <div><span class="k">SCALE</span> · <span class="v">×{scale}</span></div>
        <div><span class="k">METHODS</span> · <span class="v">{len(method_order)}</span></div>
        <div><span class="k">LAB</span> · <span class="v">FPT · MASTER AI</span></div>
      </div>
    </div>
    """

    notes_html = """
    <div id="notes">
      <div>
        <h3>Read the colors</h3>
        <p>Each panel's top stripe and tinted name encode <em>which family of SR
        method</em> it belongs to. The four colors form a temperature gradient:
        cool tones (classical, CNN) sit on the <em>distortion</em> side;
        warm tones (transformer, GAN) on the <em>perception</em> side.</p>
      </div>
      <div>
        <h3>The thesis</h3>
        <p>Higher <em>PSNR</em> is not the same as a better image. SwinIR (pixel
        loss) wins every distortion cell; ESRGAN (perceptual + GAN loss) wins
        every perception cell. <em>Different models, different objectives</em>
        — the report unpacks why.</p>
      </div>
      <div>
        <h3>Degradation matters</h3>
        <p>ESRGAN was trained on <em>bicubic-downscaled</em> data; Real-ESRGAN on
        <em>synthetic real-world</em> degradations (blur + noise + JPEG). When
        evaluated on bicubic LR they swap dominance — a clean visual
        of the degradation-mismatch principle.</p>
      </div>
    </div>
    """

    sign_html = f"""
    <div id="sign">
      <div class="colophon">DESIGNED FOR THE PERCEPTION-DISTORTION REPORT</div>
      <div>SET · SUPER-RESOLUTION ×{scale}</div>
    </div>
    """

    with gr.Blocks(title="Super-Resolution Laboratory") as demo:
        gr.HTML(header_html)

        with gr.Row(equal_height=False, elem_id="controls"):
            with gr.Column(scale=2):
                inp = gr.Image(
                    type="pil",
                    label="DROP IMAGE — HR (ground truth)",
                    height=240,
                    sources=["upload", "clipboard"],
                )
            with gr.Column(scale=1):
                lr_mode = gr.Checkbox(
                    label="INPUT IS ALREADY LR (skip metrics)",
                    value=False,
                )
                run_btn = gr.Button("RECONSTRUCT", variant="primary")
                if sample_files:
                    gr.Examples(
                        examples=[[str(p)] for p in sample_files[:5]],
                        inputs=[inp],
                        label="EXAMPLES",
                        examples_per_page=5,
                    )

        comparison_html = gr.HTML(empty_strip())
        info_box = gr.Textbox(
            label="LOG", lines=6, max_lines=12, interactive=False,
            elem_classes=["mono"],
        )

        gr.HTML(notes_html)
        gr.HTML(sign_html)

        run_btn.click(
            fn=process,
            inputs=[inp, lr_mode],
            outputs=[comparison_html, info_box],
        )

    return demo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Super-Resolution demo")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="create a public Gradio URL")
    args = ap.parse_args(argv)

    import gradio as gr
    demo = _build_app(scale=args.scale, device=args.device)
    demo.queue()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share,
                css=CUSTOM_CSS, theme=gr.themes.Base())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
