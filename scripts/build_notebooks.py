"""Generate the step-by-step learning notebooks into notebooks/.

Run after editing this file to refresh the notebooks:
    python scripts/build_notebooks.py

Each notebook is short, self-contained, and meant to be executed top-to-bottom.
The narrative arc mirrors the report:
    01  data + degradation        — how LR is made
    02  metrics                    — why PSNR, SSIM, LPIPS each say different things
    03  methods · four families    — run every method on one image
    04  perception-distortion      — the tradeoff in our own benchmark
    05  degradation mismatch       — model trained for X fails on Y
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks"


# ---- ipynb helpers --------------------------------------------------------

def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "mimetype": "text/x-python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---- shared setup cell ----------------------------------------------------

SETUP = """\
# Project root setup — run this first.
#
# Locates the repo root (the folder containing CLAUDE.md) so we can import
# `shared.*`, `classic.*`, `deeplearning.*` regardless of where the notebook
# was launched from.
import os, sys
from pathlib import Path

HERE = Path.cwd()
REPO = HERE if (HERE / 'CLAUDE.md').exists() else HERE.parent
if not (REPO / 'CLAUDE.md').exists():
    raise RuntimeError(f"can't find repo root (CLAUDE.md) from {HERE}")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)
print('repo:', REPO)
"""


# ---- Notebook 01 — data + degradation -------------------------------------

NB01 = notebook([
    md("""\
# 01 · Data and degradation

> *How a high-resolution image becomes a low-resolution one — and why the choice of "how" determines which model can later invert it.*

Super-resolution is the inverse of a known degradation. Before we can talk about which SR method is "best", we have to fix the degradation pipeline. This notebook walks through:

1. Loading a Set5 ground-truth HR image
2. Applying the **academic bicubic** pipeline — what every published SR benchmark uses
3. Applying the **realistic** pipeline — what a real phone camera + JPEG would produce
4. Why the two pipelines produce visually different LRs even from the same HR

By the end you'll see why §6 of the report ("degradation mismatch") matters: a model trained for one pipeline will fail on the other.
"""),
    code(SETUP),
    md("""\
## Load an HR image

Set5 has 5 small images. We'll use `head.png` (smallest, fastest) for the demo.
"""),
    code("""\
from PIL import Image
from pathlib import Path

hr_path = Path('data/test/Set5/HR/head.png')
hr = Image.open(hr_path).convert('RGB')
print(f'HR: {hr.size[0]}×{hr.size[1]} px ({hr_path.stat().st_size // 1024} KB on disk)')
hr
"""),
    md("""\
## Pipeline A — academic bicubic

This is the degradation every SR paper uses. The HR image is:
1. Centre-cropped so dimensions are multiples of the scale (4)
2. Downsampled by 4 using PIL's bicubic kernel (Keys 1981, a=-0.5)

That's it. Clean, deterministic, no noise — and **not at all** what real cameras produce.
"""),
    code("""\
from shared.degrade import academic_bicubic

lr_academic = academic_bicubic(hr, scale=4)
print(f'LR (academic):  {lr_academic.size[0]}×{lr_academic.size[1]} px')
print(f'Compression:    {hr.size[0]*hr.size[1] / (lr_academic.size[0]*lr_academic.size[1]):.0f}× fewer pixels')
lr_academic
"""),
    md("""\
## Pipeline B — realistic

Closer to what actually generates a low-resolution photo: Gaussian blur (lens defocus) → bicubic downsample (sensor sampling) → additive Gaussian noise (sensor noise) → JPEG compression (transport).

Defined in `shared/degrade.py::RealWorldDegrader`.
"""),
    code("""\
from shared.degrade import realworld

lr_real = realworld(hr, scale=4, seed=42)
print(f'LR (realistic): {lr_real.size[0]}×{lr_real.size[1]} px')
lr_real
"""),
    md("""\
## Side-by-side

Same HR, two LR outputs. The academic one looks "clean-but-blurry"; the realistic one has blur + noise speckles + JPEG block artefacts.
"""),
    code("""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
ax[0].imshow(hr);          ax[0].set_title(f'HR · {hr.size[0]}×{hr.size[1]}',     fontsize=11)
ax[1].imshow(lr_academic); ax[1].set_title(f'LR · academic_bicubic',              fontsize=11)
ax[2].imshow(lr_real);     ax[2].set_title(f'LR · realworld (blur+noise+JPEG)',   fontsize=11)
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()
"""),
    md("""\
## Why the mismatch matters

If you train a model expecting `academic_bicubic` LR and feed it the realistic LR at inference, the model sees a distribution it was never trained on. ESRGAN (academic-trained) collapses on realistic LR; Real-ESRGAN (realistic-trained) collapses on academic LR. **Same architecture, different training data → swapped failure modes.**

We'll prove this empirically in notebook **05_degradation_mismatch**.

### Try it yourself
- Change `hr_path` to `baby.png` or `butterfly.png` (more texture) and re-run
- Increase the `realworld` JPEG quality from 70 to 95 to see how the artefacts shrink
- Note `lr_real` is *stochastic* (uses `seed=42`); change the seed for a different sample
"""),
])


# ---- Notebook 02 — metrics ------------------------------------------------

NB02 = notebook([
    md("""\
# 02 · Metrics — PSNR / SSIM / LPIPS

> *Three numbers measuring three different things. The whole report turns on the gap between them.*

Two SR outputs of the same LR can disagree on which is "better" depending on which metric you trust. Specifically:

- **PSNR** rewards pixel-level closeness to ground truth (distortion)
- **SSIM** rewards structural similarity (distortion, correlated with PSNR)
- **LPIPS** rewards perceptual closeness via learned deep features (perception)

This notebook computes all three on the same pair of images and walks through the conventions (Y-channel, border shave) that make our numbers match published benchmarks.
"""),
    code(SETUP),
    md("""\
## Set up: HR + two SR candidates

We need at least two SR outputs to see the metrics disagree. We'll use:
- **bicubic** — pixel-conservative, fast
- **ESRGAN** — perceptual, sharp
"""),
    code("""\
from PIL import Image
from pathlib import Path
from shared.degrade import academic_bicubic
from classic.bicubic import upscale as bicubic_up

hr = Image.open('data/test/Set5/HR/head.png').convert('RGB')
lr = academic_bicubic(hr, scale=4)
sr_bicubic = bicubic_up(lr, scale=4)
print(f'HR {hr.size},  LR {lr.size},  SR-bicubic {sr_bicubic.size}')
"""),
    code("""\
# Load ESRGAN (registered as esrgan@v1) for contrast
import torch
from deeplearning.infer import load_model, infer_image

device = torch.device('cpu')  # change to 'cuda' if you have a GPU
esrgan, _ = load_model('esrgan', device=device)
sr_esrgan = infer_image(esrgan, lr, device)
print(f'SR-esrgan {sr_esrgan.size}')
"""),
    md("""\
## PSNR — the wrong way (RGB)

Compute MSE on all three RGB channels, all pixels including borders. This is what you get if you call `cv2.PSNR` naively. The number won't match published tables.
"""),
    code("""\
import numpy as np
def psnr_naive_rgb(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    mse = ((a - b) ** 2).mean()
    return 20 * np.log10(255.0) - 10 * np.log10(mse)

print(f'bicubic vs HR  (naive RGB):  PSNR = {psnr_naive_rgb(sr_bicubic, hr):.2f} dB')
print(f'esrgan  vs HR  (naive RGB):  PSNR = {psnr_naive_rgb(sr_esrgan,  hr):.2f} dB')
"""),
    md("""\
## PSNR — the right way (Y channel + border shave)

The SR literature evaluates on the **Y channel of YCbCr** (BT.601), and shaves a border of `scale` pixels to avoid edge artefacts dominating MSE on small images. This is what `shared/metrics.py::psnr` does.

Compare the two numbers below to the "naive RGB" numbers above — they're meaningfully different, and only these match published tables.
"""),
    code("""\
from shared.metrics import psnr, ssim, lpips_dist, rgb_to_y

print(f'bicubic vs HR  (Y + shave):  PSNR = {psnr(sr_bicubic, hr, scale=4):.2f} dB')
print(f'esrgan  vs HR  (Y + shave):  PSNR = {psnr(sr_esrgan,  hr, scale=4):.2f} dB')
"""),
    md("""\
### What the Y channel looks like

Y is the luminance channel of YCbCr. Most of the signal humans care about is here; chroma (Cb, Cr) carry colour but our eyes are less sensitive to chroma error.
"""),
    code("""\
import matplotlib.pyplot as plt
import numpy as np

y_hr = rgb_to_y(np.asarray(hr, dtype=np.uint8))

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].imshow(hr);                            ax[0].set_title('HR · RGB', fontsize=11)
ax[1].imshow(y_hr, cmap='gray', vmin=0, vmax=255); ax[1].set_title('HR · Y (BT.601)', fontsize=11)
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()
"""),
    md("""\
## SSIM — structural similarity

11×11 Gaussian window slid over both images; combines luminance, contrast, and structural correlation. Range `[-1, 1]`, higher better. Also computed on Y channel after the border shave.
"""),
    code("""\
print(f'bicubic vs HR:  SSIM = {ssim(sr_bicubic, hr, scale=4):.4f}')
print(f'esrgan  vs HR:  SSIM = {ssim(sr_esrgan,  hr, scale=4):.4f}')
"""),
    md("""\
## LPIPS — learned perceptual distance

Feed both images through pretrained AlexNet, compute the L2 distance between feature maps at multiple layers, weighted by a learned per-channel scaling fitted to human similarity judgements. Range `[0, 1]`, **lower better** (distance, not similarity).

First call downloads the AlexNet backbone weights (~5 MB).
"""),
    code("""\
print(f'bicubic vs HR:  LPIPS = {lpips_dist(sr_bicubic, hr, scale=4):.4f}')
print(f'esrgan  vs HR:  LPIPS = {lpips_dist(sr_esrgan,  hr, scale=4):.4f}')
"""),
    md("""\
## The headline disagreement

Put the three numbers in one table. Notice anything?
"""),
    code("""\
import pandas as pd
rows = []
for label, sr in [('bicubic', sr_bicubic), ('esrgan', sr_esrgan)]:
    rows.append({
        'method': label,
        'PSNR (dB) ↑': round(psnr(sr, hr, scale=4),  2),
        'SSIM ↑':      round(ssim(sr, hr, scale=4),  4),
        'LPIPS ↓':     round(lpips_dist(sr, hr, scale=4), 4),
    })
df = pd.DataFrame(rows).set_index('method')
print(df.to_string())
print()
print('PSNR/SSIM winner:', df['PSNR (dB) ↑'].idxmax())
print('LPIPS winner    :', df['LPIPS ↓'].idxmin())
"""),
    md("""\
**Different winners on the same image, with the same ground truth.** This is the perception–distortion tradeoff in two rows. The full benchmark in notebook 04 shows the same pattern across 32 (method, test-set) pairs.

### Try it yourself
- Swap `head.png` for `baby.png` — does the LPIPS gap stay this large?
- Run on a smoother image (`Set5/woman.png`) vs a textured one (`Urban100/img_001.png`) — texture amplifies the disagreement
- Try SwinIR (`load_model('swinir')`) — same pixel-loss family as bicubic, but vastly more capacity
"""),
])


# ---- Notebook 03 — methods comparison -------------------------------------

NB03 = notebook([
    md("""\
# 03 · Four families, one image

> *Eight SR methods, four families, one HR test image. The visible signature of each family is the point.*

Families (in perception–distortion temperature order):
1. **Classical** (`nearest`, `bilinear`, `bicubic`, `lanczos`) — deterministic interpolation, no training
2. **CNN · pixel loss** (`srcnn@v2`) — small CNN trained with MSE
3. **Transformer · pixel loss** (`swinir@v1`) — Swin attention trained with L1
4. **GAN · perceptual loss** (`esrgan@v1`, `realesrgan@v1`) — RRDB with VGG + adversarial loss

We'll run every method on the same LR, compute metrics, and plot a colour-coded grid.
"""),
    code(SETUP),
    code("""\
from PIL import Image
from shared.degrade import academic_bicubic

hr = Image.open('data/test/Set5/HR/head.png').convert('RGB')
lr = academic_bicubic(hr, scale=4)
print(f'HR {hr.size[0]}×{hr.size[1]} · LR {lr.size[0]}×{lr.size[1]}')
"""),
    md("""\
## Classical (no training)

These are deterministic functions of the LR — call them on a CPU thread, milliseconds each.
"""),
    code("""\
from classic.interp import upscale as interp_up
from classic.bicubic import upscale as bicubic_up

classical = {
    'nearest':  interp_up(lr, scale=4, method='nearest'),
    'bilinear': interp_up(lr, scale=4, method='bilinear'),
    'bicubic':  bicubic_up(lr, scale=4),
    'lanczos':  interp_up(lr, scale=4, method='lanczos'),
}
for name, img in classical.items():
    print(f'{name:>10}: {img.size}')
"""),
    md("""\
## Deep models

Each lives in the registry as `{model}/latest` and is loaded lazily. First load takes a few seconds (reads checkpoint into RAM); subsequent inferences just run forward.

> The benchmark in the report uses `srcnn@v2`, `swinir@v1`, `esrgan@v1`, `realesrgan@v1` — same versions we load here.
"""),
    code("""\
import torch
from deeplearning.infer import load_model, infer_image

device = torch.device('cpu')

deep = {}
for name in ['srcnn', 'swinir', 'esrgan', 'realesrgan']:
    print(f'loading {name}...')
    net, _ = load_model(name, device=device)
    print(f'  -> running on {lr.size[0]}×{lr.size[1]} LR')
    deep[name] = infer_image(net, lr, device)
    print(f'  -> SR {deep[name].size}')
"""),
    md("""\
## Metrics for every method
"""),
    code("""\
from shared.metrics import psnr, ssim, lpips_dist
import pandas as pd

results = {}
results.update(classical)
results.update(deep)

rows = []
for name, sr in results.items():
    rows.append({
        'method': name,
        'PSNR (dB) ↑': round(psnr(sr, hr, scale=4),  2),
        'SSIM ↑':      round(ssim(sr, hr, scale=4),  4),
        'LPIPS ↓':     round(lpips_dist(sr, hr, scale=4), 4),
    })
df = pd.DataFrame(rows).set_index('method')
print('All methods on head.png:')
print(df.to_string())
print()
print('PSNR winner:', df['PSNR (dB) ↑'].idxmax(), '·', f"{df['PSNR (dB) ↑'].max():.2f} dB")
print('LPIPS winner:', df['LPIPS ↓'].idxmin(), '·', f"{df['LPIPS ↓'].min():.4f}")
"""),
    md("""\
## Visualise — colour-coded by family

The border colour of each panel marks its family. Look for the *visual signature*: classical → smooth, SRCNN → sharpened bicubic, SwinIR → crisp without invented texture, ESRGAN → sharp + textured (and sometimes inventing detail).
"""),
    code("""\
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FAMILY = {
    'nearest': 'classical', 'bilinear': 'classical', 'bicubic': 'classical', 'lanczos': 'classical',
    'srcnn': 'cnn', 'swinir': 'transformer', 'esrgan': 'gan', 'realesrgan': 'gan',
}
COLOR = {
    'classical': '#a89576', 'cnn': '#7ba39a',
    'transformer': '#9785c3', 'gan': '#e58a4a',
}

order = ['nearest', 'bilinear', 'bicubic', 'lanczos', 'srcnn', 'swinir', 'esrgan', 'realesrgan']
fig, axes = plt.subplots(2, 4, figsize=(15, 8))
for ax, name in zip(axes.flat, order):
    sr = results[name]
    fam = FAMILY[name]
    ax.imshow(sr)
    ax.set_title(f'{name}\\n{fam.upper()}', fontsize=10, color=COLOR[fam], fontweight='bold')
    ax.axis('off')
    # 4-px family-colour border
    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(COLOR[fam])
        ax.spines[spine].set_linewidth(4)
plt.tight_layout(); plt.show()
"""),
    md("""\
## The disagreement again, more clearly

Sort the table by PSNR, then by LPIPS. Notice how the rankings differ.
"""),
    code("""\
print('Sorted by PSNR (distortion) — higher better:')
print(df.sort_values('PSNR (dB) ↑', ascending=False)[['PSNR (dB) ↑', 'LPIPS ↓']].to_string())
print()
print('Sorted by LPIPS (perception) — lower better:')
print(df.sort_values('LPIPS ↓', ascending=True)[['PSNR (dB) ↑', 'LPIPS ↓']].to_string())
"""),
    md("""\
The methods at the top of each ranking are *different*. That's the perception–distortion tradeoff on one image. Notebook **04** shows the same pattern across the full benchmark (8 methods × 4 test sets = 32 points).

### Try it yourself
- Swap `head.png` for `butterfly.png` (smooth wings) — does ESRGAN's perceptual lead shrink?
- Try a high-texture image like `data/test/Urban100/img_001.png` — Urban100 is where families separate most cleanly
"""),
])


# ---- Notebook 04 — perception-distortion tradeoff -------------------------

NB04 = notebook([
    md("""\
# 04 · The perception–distortion tradeoff

> *Plot every (method, test set) pair in (PSNR, LPIPS) space. No model loading required — just the benchmark CSV.*

The empirical thesis of the report: distortion-optimal methods (high PSNR) and perception-optimal methods (low LPIPS) are **different methods**, and no method dominates both axes. This notebook reads the saved benchmark and visualises the curve.
"""),
    code(SETUP),
    md("""\
## Load the benchmark table

`results/benchmark_final.csv` is the table at the top of §5 in the report. 8 methods × 4 test sets × 3 metrics = 96 numbers.
"""),
    code("""\
import pandas as pd
df = pd.read_csv('results/benchmark_final.csv')
df
"""),
    md("""\
## Reshape to long form

Each row = one (method, set) pair, with its three metrics. 32 rows total.
"""),
    code("""\
import re

records = []
for _, row in df.iterrows():
    for s in ['Set5', 'Set14', 'BSD100', 'Urban100']:
        records.append({
            'method': row['method'],
            'set': s,
            'PSNR': row[f'{s}/PSNR'],
            'SSIM': row[f'{s}/SSIM'],
            'LPIPS': row[f'{s}/LPIPS'],
        })
long = pd.DataFrame(records)
print(f'{len(long)} (method, set) pairs')
long.head(10)
"""),
    md("""\
## Family colouring

Map each method to its family + colour. Same convention as the demo + report companion page.
"""),
    code("""\
FAMILY = {
    'nearest': 'classical', 'bilinear': 'classical', 'bicubic': 'classical', 'lanczos': 'classical',
    'srcnn@v2': 'cnn', 'swinir@v1': 'transformer',
    'esrgan@v1': 'gan', 'realesrgan@v1': 'gan',
}
COLOR = {
    'classical': '#a89576', 'cnn': '#7ba39a',
    'transformer': '#9785c3', 'gan': '#e58a4a',
}

long['family'] = long['method'].map(FAMILY)
long['color']  = long['family'].map(COLOR)
long[['method', 'set', 'family', 'PSNR', 'LPIPS']].head(10)
"""),
    md("""\
## Plot the plane

X = PSNR (distortion-good toward the right). Y = LPIPS but **inverted** (perception-good toward the top, i.e. lower LPIPS = visually higher). The "utopia" corner (top-right) is unreachable.
"""),
    code("""\
import matplotlib.pyplot as plt

SHAPE = {'Set5': 'o', 'Set14': 's', 'BSD100': '^', 'Urban100': 'D'}

fig, ax = plt.subplots(figsize=(10, 6.5), facecolor='#0e0d0b')
ax.set_facecolor('#0e0d0b')
for _, r in long.iterrows():
    ax.scatter(r['PSNR'], r['LPIPS'],
               s=120, c=r['color'], marker=SHAPE[r['set']],
               edgecolors='#0e0d0b', linewidths=1.2, alpha=0.85)

# Cosmetics
ax.invert_yaxis()  # so top = better perception
ax.set_xlabel('PSNR (dB) — distortion (higher = better)', color='#b3aa97', fontsize=11)
ax.set_ylabel('LPIPS — perception (lower = better)',      color='#b3aa97', fontsize=11)
ax.tick_params(colors='#5e574a')
for spine in ax.spines.values(): spine.set_color('#2b261d')
ax.grid(color='#2b261d', linewidth=0.5)

# Family legend
import matplotlib.lines as ml
fam_handles = [ml.Line2D([], [], marker='o', linestyle='', markersize=10, color=COLOR[f], label=f.upper()) for f in COLOR]
set_handles = [ml.Line2D([], [], marker=SHAPE[s], linestyle='', markersize=8, color='#b3aa97', label=s) for s in SHAPE]
leg1 = ax.legend(handles=fam_handles, loc='lower right', fontsize=9,
                 frameon=True, facecolor='#16140f', edgecolor='#2b261d',
                 labelcolor='#ece4d3', title='FAMILY', title_fontsize=8)
ax.add_artist(leg1)
ax.legend(handles=set_handles, loc='upper left', fontsize=9,
          frameon=True, facecolor='#16140f', edgecolor='#2b261d',
          labelcolor='#ece4d3', title='TEST SET', title_fontsize=8)
plt.title('Perception–distortion plane · 8 methods × 4 sets',
          color='#c8985a', fontsize=12, pad=14)
plt.tight_layout(); plt.show()
"""),
    md("""\
## Read the plot

Three observations the report calls out:

1. **No point in the top-right corner.** The utopia (high PSNR AND low LPIPS simultaneously) is empty. That's the Blau–Michaeli result made visual.
2. **GAN cluster (copper) ≠ Transformer cluster (indigo) ≠ Classical/CNN cluster (bronze/verdigris).** Each family inhabits a stable, non-overlapping region.
3. **The curve has slope.** Each family trades the other axis to gain its own — moving cross-cluster is moving along the tradeoff curve, not improving past it.
"""),
    md("""\
## Per-family winners

Which method tops each axis on each test set?
"""),
    code("""\
print('Best PSNR per set:')
print(long.loc[long.groupby('set')['PSNR'].idxmax()][['set','method','PSNR']].to_string(index=False))
print()
print('Best LPIPS per set:')
print(long.loc[long.groupby('set')['LPIPS'].idxmin()][['set','method','LPIPS']].to_string(index=False))
"""),
    md("""\
SwinIR sweeps PSNR; ESRGAN sweeps LPIPS. **Two different models, two different objectives, one shared benchmark.** No single ranking, no universal "best".

### Try it yourself
- Plot SSIM instead of LPIPS — see how SSIM tracks PSNR (both distortion metrics) much more closely
- Filter `long` to just Urban100 — what does the plane look like for the most-textured set?
- Add a text annotation pointing to the SwinIR Urban100 point (the highest-PSNR point in the whole table)
"""),
])


# ---- Notebook 05 — degradation mismatch -----------------------------------

NB05 = notebook([
    md("""\
# 05 · Degradation mismatch

> *The same architecture trained on different degradations behaves like two different models. The "winner" depends on which test distribution you score on.*

ESRGAN and Real-ESRGAN share the **exact same architecture** (RRDBNet, 16.7M params). The only difference is training data: ESRGAN was trained on bicubic-LR pairs; Real-ESRGAN on synthetic real-world degradation.

This notebook reproduces §6 of the report: score both models on **both** LR distributions and watch the ranking flip.
"""),
    code(SETUP),
    code("""\
from PIL import Image
from shared.degrade import academic_bicubic, realworld

hr = Image.open('data/test/Set5/HR/head.png').convert('RGB')
lr_aca = academic_bicubic(hr, scale=4)
lr_real = realworld(hr, scale=4, seed=42)
print(f'HR {hr.size},  LR_academic {lr_aca.size},  LR_real {lr_real.size}')
"""),
    md("""\
## Run both models on both LRs (2×2 grid)
"""),
    code("""\
import torch
from deeplearning.infer import load_model, infer_image
from shared.metrics import psnr, ssim, lpips_dist

device = torch.device('cpu')
esrgan, _ = load_model('esrgan', device=device)
realesrgan, _ = load_model('realesrgan', device=device)
"""),
    code("""\
combos = []
for deg_name, lr in [('academic', lr_aca), ('realworld', lr_real)]:
    for model_name, net in [('esrgan', esrgan), ('realesrgan', realesrgan)]:
        sr = infer_image(net, lr, device)
        combos.append({
            'degradation': deg_name,
            'model': model_name,
            'PSNR': round(psnr(sr, hr, scale=4), 2),
            'SSIM': round(ssim(sr, hr, scale=4), 4),
            'LPIPS': round(lpips_dist(sr, hr, scale=4), 4),
            '_sr': sr,
        })

import pandas as pd
results = pd.DataFrame(combos).drop(columns=['_sr'])
print(results.to_string(index=False))
"""),
    md("""\
## The flip — visually
"""),
    code("""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 3, figsize=(13, 8))
for col, (deg_name, lr) in enumerate([('academic', lr_aca), ('realworld', lr_real)]):
    ax[col, 0].imshow(lr); ax[col, 0].set_title(f'LR · {deg_name}', fontsize=10)
    for i, mname in enumerate(['esrgan', 'realesrgan']):
        # find the matching row
        sr = next(c['_sr'] for c in combos if c['degradation']==deg_name and c['model']==mname)
        ax[col, i+1].imshow(sr)
        row = results[(results.degradation==deg_name) & (results.model==mname)].iloc[0]
        ax[col, i+1].set_title(
            f'{mname} on {deg_name} LR\\nPSNR {row.PSNR}  ·  LPIPS {row.LPIPS}',
            fontsize=9,
        )
for a in ax.flat: a.axis('off')
plt.tight_layout(); plt.show()
"""),
    md("""\
## Bar chart of the LPIPS ranking flip

This is the clearest visualisation of the mismatch: which model wins depends entirely on which LR distribution we score on.
"""),
    code("""\
import matplotlib.pyplot as plt
import numpy as np

degs = ['academic', 'realworld']
mods = ['esrgan', 'realesrgan']

x = np.arange(len(degs))
w = 0.35

lpips_e  = [results[(results.degradation==d) & (results.model=='esrgan')].iloc[0].LPIPS for d in degs]
lpips_re = [results[(results.degradation==d) & (results.model=='realesrgan')].iloc[0].LPIPS for d in degs]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - w/2, lpips_e,  w, label='esrgan',     color='#e58a4a')
ax.bar(x + w/2, lpips_re, w, label='realesrgan', color='#9785c3')

for i, v in enumerate(lpips_e):  ax.text(i - w/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
for i, v in enumerate(lpips_re): ax.text(i + w/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

ax.set_xticks(x); ax.set_xticklabels(['academic_bicubic LR', 'realworld LR'])
ax.set_ylabel('LPIPS (lower = better)')
ax.set_title('LPIPS ranking flips with the test degradation')
ax.legend()
plt.tight_layout(); plt.show()
"""),
    md("""\
## The takeaway

- On `academic_bicubic` LR (what most benchmarks use): **ESRGAN wins** — the LR matches its training distribution.
- On `realworld` LR (closer to real photos): **Real-ESRGAN wins** — by a wide margin, because that's what it was trained on.

A benchmark table that uses only academic_bicubic LR would conclude "Real-ESRGAN is worse" — but that's an artefact of training-test mismatch, not architectural weakness. The general lesson: **choosing a deployed SR model from a benchmark table alone is a mistake; the test distribution has to match your deployment.**

### Try it yourself
- Change the `realworld` seed → noise pattern changes but ranking should be stable
- Add SwinIR (`load_model('swinir')`) to the comparison — pixel-loss model, no GAN — does it collapse similarly?
- Use a different HR image — does the flip hold? (Should, for any natural image)
"""),
])


# ---- Write everything -----------------------------------------------------

NOTEBOOKS = {
    "01_data_and_degradation.ipynb":   NB01,
    "02_metrics.ipynb":                NB02,
    "03_methods_comparison.ipynb":     NB03,
    "04_perception_distortion.ipynb":  NB04,
    "05_degradation_mismatch.ipynb":   NB05,
}


def _add_cell_ids(nb: dict) -> None:
    """Add stable per-cell IDs so newer nbformat versions stop warning."""
    import hashlib
    for i, c in enumerate(nb['cells']):
        if 'id' in c:
            continue
        body = ''.join(c.get('source', []))
        c['id'] = hashlib.sha1(f'{i}:{body}'.encode('utf-8')).hexdigest()[:12]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        _add_cell_ids(nb)
        path = OUT_DIR / name
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
        n_cells = len(nb['cells'])
        n_code = sum(1 for c in nb['cells'] if c['cell_type'] == 'code')
        kb = path.stat().st_size / 1024
        print(f'  {name:<40s}  {n_cells:>2} cells ({n_code} code) · {kb:5.1f} KB')
    print(f'\nwrote {len(NOTEBOOKS)} notebooks to {OUT_DIR}')


if __name__ == '__main__':
    main()
