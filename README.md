# Image Super-Resolution for Low-Quality Images

Course project (FPT — Master AI), topic #2. **Single-Image Super-Resolution
at x4**: compare classical interpolation (nearest/bilinear/bicubic/lanczos)
against deep-learning SR (SRCNN, SwinIR, ESRGAN, Real-ESRGAN) on
Set5/Set14/BSD100/Urban100, and discuss the **perception–distortion
tradeoff** (PSNR/SSIM vs LPIPS). Eight methods × four benchmarks × three
metrics; full write-up in [`report/report.md`](report/report.md).

See [`CLAUDE.md`](CLAUDE.md) for the full project spec.

---

## TL;DR

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/patch_basicsr.py                       # torchvision-compat patch

# 2. data (run on a box with internet to ETH + HuggingFace)
bash download_data.sh                                 # or: python scripts/fetch_div2k.py on Windows

# 3. classical baselines — no training needed
python eval.py --methods bicubic lanczos nearest bilinear \
    --sets Set5 Set14 BSD100 Urban100

# 4. SRCNN — train from scratch (cheap, ~minutes on GPU)
python -m deeplearning.train --config deeplearning/configs/srcnn.yaml

# 5. register pretrained GAN/transformer weights
python scripts/register_esrgan_pretrained.py --model esrgan
python scripts/register_esrgan_pretrained.py --model realesrgan
python scripts/register_swinir_pretrained.py            # auto-downloads from GitHub release

# 6. full benchmark + report figures
python eval.py --methods bicubic lanczos srcnn swinir esrgan realesrgan
python scripts/merge_benchmark.py                       # -> results/benchmark_final.{md,csv}
python scripts/make_report_figures.py                   # -> report/figures/F2,F3,F5.png
python scripts/make_grids.py                            # -> results/grids/*.png
python scripts/make_hero_grid.py                        # -> report/figures/F4_*.png

# 7. degradation-mismatch experiment + deployment profile
python scripts/degradation_mismatch.py --set Set5       # -> results/degradation_mismatch.{md,csv}
python scripts/profile_methods.py                       # -> results/profile.{md,csv}

# 8. demo
python app.py --host 127.0.0.1 --port 7862              # Gradio at http://127.0.0.1:7862
```

---

## Project layout

```
super-res/
├── CLAUDE.md            full spec — read this first
├── shared/              used by BOTH classic and deep-learning
│   ├── degrade.py       HR -> LR pipelines (academic_bicubic, realworld)
│   ├── datasets.py      get_split('train'|'val'|'test', name=..., scale=4)
│   ├── metrics.py       PSNR/SSIM (Y-channel + border shave) + LPIPS
│   └── viz.py           qualitative LR/SR/HR comparison grids
│
├── classic/             Part 1 — no training, deterministic
│   ├── bicubic.py · interp.py     nearest / bilinear / bicubic / lanczos
│   └── run_classic.py             CLI: apply method + optional eval
│
├── deeplearning/        Part 2 — trained, versioned
│   ├── models/srcnn.py · esrgan.py · swinir.py
│   ├── configs/srcnn.yaml
│   ├── train.py         reserves vN -> trains -> registers -> promotes latest
│   ├── infer.py         resolves latest (or --version vN), runs inference
│   ├── registry.py      version registry (CLI: list / resolve / set-latest)
│   └── checkpoints/
│       ├── srcnn/v2/{weights.pth, config.yaml, metrics.json, train.log, meta.json}
│       ├── esrgan/v1/...        official ESRGAN-x4 pretrained
│       ├── realesrgan/v1/...    official Real-ESRGAN-x4plus pretrained
│       └── swinir/v1/...        official SwinIR-M-x4 pretrained
│
├── scripts/
│   ├── register_esrgan_pretrained.py     wrap ESRGAN / Real-ESRGAN weights
│   ├── register_swinir_pretrained.py     auto-downloads SwinIR-M-x4 + benches
│   ├── patch_basicsr.py                  torchvision compat patch (idempotent)
│   ├── fetch_div2k.py                    Python DIV2K downloader (Windows-friendly)
│   ├── merge_benchmark.py                stitch classical CSV + DL registry → final table
│   ├── degradation_mismatch.py           Tier 2: academic_bicubic vs realworld test
│   ├── profile_methods.py                params + p50/p90 latency per method
│   ├── make_grids.py                     per-set qualitative grids
│   ├── make_hero_grid.py                 compose 4 grids into F4 (hero figure)
│   ├── make_arch_figure.py               F1 pipeline architecture diagram
│   └── make_report_figures.py            F2/F3/F5 — PD scatter, cost-vs-quality, mismatch
│
├── registry.json        source of truth: latest pointer + per-version metrics
├── eval.py              top-level benchmark table generator
├── app.py               Gradio demo (side-by-side method comparison, progressive yield)
├── report/
│   ├── report.md        full write-up — abstract → references + appendices
│   ├── OUTLINE.md       section outline + figure list
│   └── figures/         F1–F5 (architecture, PD scatter, cost-vs-quality, hero grid, mismatch)
└── results/             benchmark_final.{md,csv}, grids/, profile.{md,csv},
                         degradation_mismatch.{md,csv}, ui_*.png screenshots
```

---

## Setup

### 1. Python environment

Python ≥ 3.10. Create a virtual env, then install:

```bash
pip install -r requirements.txt
```

`requirements.txt` pulls in **PyTorch** (deep learning), **BasicSR** (ESRGAN
architecture + pretrained loaders), **lpips** + **scikit-image** (metrics),
**HuggingFace datasets** (benchmark test sets), **Pillow / PyYAML / tqdm**,
and optionally **Gradio** for the demo.

On CUDA boxes, install the CUDA-matched torch wheel first (see
<https://pytorch.org/get-started/locally/>) then `pip install -r requirements.txt --no-deps`
or just let pip resolve it.

### 2. Data

Run on a box where `data.vision.ee.ethz.ch` (DIV2K) and `huggingface.co`
(benchmarks) are reachable — typically a training box, not a sandbox.

```bash
bash download_data.sh                 # x4 default
SCALE=2 bash download_data.sh         # x2 instead
bash download_data.sh --hf-only       # skip ETH, pull everything from HF
```

Produces:

```
data/
├── train/{HR, LR_bicubic/X4}          DIV2K train (800)   — fit weights
├── val/{HR, LR_bicubic/X4}            DIV2K valid (100)   — model selection
└── test/<Set>/{HR, LR_bicubic/X4}     Set5/14/BSD100/Urban100 — final eval ONLY
```

**Hard rule (CLAUDE.md):** the four benchmark sets are TEST-ONLY. Never train
on them, never pick a hyperparameter by looking at their scores. The number
you report must come from a model selected on `val/` (DIV2K valid) alone.

---

## How to run

### Classical baselines (no training)

The cheapest way to make sure everything is wired up:

```bash
# Single image
python -m classic.run_classic --method bicubic --input some_lr.png \
    --out results/some_lr_bicubic_x4.png --scale 4

# Whole folder, no metrics
python -m classic.run_classic --method lanczos \
    --input data/test/Set5/LR_bicubic/X4 \
    --out results/Set5_lanczos --scale 4

# Folder + metrics (PSNR/SSIM/LPIPS, Y-channel)
python -m classic.run_classic --method bicubic \
    --input data/test/Set5/LR_bicubic/X4 \
    --hr data/test/Set5/HR --scale 4
```

Top-level benchmark across all classical methods + sets:

```bash
python eval.py --methods bicubic lanczos bilinear nearest \
    --sets Set5 Set14 BSD100 Urban100
```

### Train SRCNN

```bash
python -m deeplearning.train --config deeplearning/configs/srcnn.yaml
# overrides:
python -m deeplearning.train --config ... --epochs 50 --lr 2e-4
python -m deeplearning.train --config ... --no-promote --notes "lr=2e-4 sweep"
```

This reserves `deeplearning/checkpoints/srcnn/vN/` (auto-incremented),
trains, selects the best epoch by **val PSNR** (DIV2K valid — *never* the
test sets), runs final eval on the test sets, and promotes the new version
to `latest` in `registry.json`. Pass `--no-promote` for sweep runs you
don't want to ship.

### Register pretrained DL models

ESRGAN and Real-ESRGAN share the same RRDBNet architecture; SwinIR is a
separate transformer arch. All three register through the same
`new_run → load → eval → register_version` flow:

```bash
# ESRGAN-x4 (xinntao/ESRGAN) — supply weights (RRDB_ESRGAN_x4.pth)
python scripts/register_esrgan_pretrained.py --model esrgan \
    --weights ./RRDB_ESRGAN_x4.pth

# Real-ESRGAN-x4plus (xinntao/Real-ESRGAN) — same script, different weights
python scripts/register_esrgan_pretrained.py --model realesrgan \
    --weights ./RealESRGAN_x4plus.pth

# SwinIR-M-x4 classical-SR — auto-downloads from GitHub release on first run
python scripts/register_swinir_pretrained.py
python scripts/register_swinir_pretrained.py --no-eval --no-promote   # skip metrics
```

Each script copies the weights into `<model>/vN/weights.pth`, runs the test
sets, writes `metrics.json`/`config.yaml`/`meta.json`, and registers `vN`.

### Inference (uses `latest` by default)

```bash
python -m deeplearning.infer --model srcnn  --input lr.png --out sr.png
python -m deeplearning.infer --model swinir --input lr.png --out sr.png      # window-pad handled
python -m deeplearning.infer --model esrgan --input data/test/Set5/LR_bicubic/X4 \
    --out results/Set5_esrgan
python -m deeplearning.infer --model srcnn --version v1 --input lr.png --out sr.png
```

### Full benchmark table

```bash
python eval.py --methods bicubic lanczos srcnn swinir esrgan realesrgan \
    --sets Set5 Set14 BSD100 Urban100
# -> results/benchmark.md  +  results/benchmark.csv

# Stitch classical CSV + DL registry into the canonical final table:
python scripts/merge_benchmark.py
# -> results/benchmark_final.md + results/benchmark_final.csv

# Compare two SRCNN versions:
python eval.py --methods srcnn@v1 srcnn@v2 --sets Set5 Set14
# Smoke test (5 images per set):
python eval.py --methods bicubic srcnn --limit 5
```

### Report figures + qualitative grids

```bash
python scripts/make_grids.py        # per-set 6-panel grids -> results/grids/*.png
python scripts/make_hero_grid.py    # stack into F4 hero -> report/figures/F4_qualitative_grid.png
python scripts/make_arch_figure.py  # F1 architecture diagram
python scripts/make_report_figures.py   # F2 PD scatter, F3 cost-vs-quality, F5 mismatch
```

### Deployment / cost analysis

```bash
python scripts/profile_methods.py       # params, p50/p90 latency, throughput per method
python scripts/degradation_mismatch.py --set Set5   # academic_bicubic vs realworld
```

### Registry — listing, rollback

```bash
python -m deeplearning.registry list           # show all models + versions
python -m deeplearning.registry resolve srcnn  # print latest's ckpt dir
python -m deeplearning.registry set-latest srcnn v1   # rollback
```

### Demo (Tier 2)

```bash
python app.py --host 127.0.0.1 --port 7862   # local Gradio
python app.py --share                          # public URL for the report demo
```

Side-by-side comparison strip (LR | bicubic | swinir | esrgan | realesrgan | HR)
with PSNR/LPIPS/time per cell, winners highlighted; progressive yield as each
method finishes. Editorial dark aesthetic. Screenshots in `results/ui_*.png`.

---

## Metric conventions — important

PSNR / SSIM published in SR papers use **specific conventions** — get them
wrong and your numbers won't match anyone else's. All metrics in this repo
funnel through [`shared/metrics.py`](shared/metrics.py):

- **Y channel of YCbCr (BT.601)**, not RGB.
- **Border shave = scale pixels** off both SR and HR before measuring.
- **uint8 [0, 255]** quantisation — float math is fine internally, but
  the final comparison happens on the 8-bit version of the image.
- LPIPS: `lpips` package, AlexNet backbone, inputs in `[-1, 1]`.

Same conventions across classic, SRCNN, and ESRGAN — otherwise the
comparison is invalid.

---

## Model versioning — read this once

Each training run creates a NEW immutable `vN/` directory. **Never overwrite.**

```
checkpoints/srcnn/
├── v1/  {weights.pth, config.yaml, metrics.json, train.log, meta.json}   ← 1-epoch smoke
├── v2/  ...                                ← `latest` points here in registry.json
└── _failed_v3_1718123456/                  (partial dir from a crashed run)
```

Current `latest` per model (see `registry.json`):
`srcnn → v2` (10-epoch CPU DIV2K train), `esrgan → v1` (xinntao pretrained),
`realesrgan → v1` (Wang 2021 pretrained), `swinir → v1` (Liang 2021 SwinIR-M classical-SR pretrained).

`registry.json` is the source of truth. Default code (`infer.py`, `eval.py`,
`app.py`) resolves to `latest` per model; pass `--version vN` to pin a
specific snapshot. To rollback: `python -m deeplearning.registry set-latest <model> <vN>`.

---

## Roadmap

1. ✅ Setup repo + env + `download_data.sh`
2. ✅ `shared/` — degradation, datasets, metrics, viz
3. ✅ **Part 1 — classic** → `eval.py` table
4. ✅ **Part 2 — deep-learning**: SRCNN trained `v2` (10ep CPU); ESRGAN + Real-ESRGAN + SwinIR registered from pretrained
5. ✅ Benchmark `latest` of each + qualitative grid (6-panel × 4-set hero in `report/figures/F4_*.png`)
6. ✅ Write up perception–distortion analysis — see [`report/report.md`](report/report.md)
7. ✅ **Tier 2**: Real-ESRGAN + SwinIR added, degradation-mismatch experiment in `results/degradation_mismatch.md`, deployment metrics in `results/profile.md`, Gradio demo in `app.py`.

## Pitfalls (CLAUDE.md)

1. **Don't** train ESRGAN from scratch (days of GPU). Use pretrained.
2. **Don't** compute PSNR in RGB without border shave — numbers become incomparable.
3. **Don't** conclude from PSNR alone — always frame against the perception–distortion tradeoff.
4. **Don't** touch the test sets for training or model selection — that's leakage.
5. Keep degradation identical across all methods, or the comparison is invalid.
6. **Never overwrite a version dir.** New run → new `vN`.
