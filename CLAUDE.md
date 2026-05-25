# CLAUDE.md — Image Super-Resolution for Low-Quality Images

> Project context for Claude Code. Course project (FPT — Master AI). Topic #2 from the assignment sheet.

## TL;DR

Benchmark + analysis project, **not** a single-model build. Take a low-resolution image, reconstruct a high-res version, and **compare classical interpolation vs deep-learning SR** across quantitative (PSNR/SSIM) and perceptual (LPIPS) metrics. The grade lives in the *analysis of the perception–distortion tradeoff*, not in beating SOTA.

- **Task**: Single Image Super-Resolution (SISR), scale factor **x4** (per assignment example image).
- **Core comparison**: Bicubic → SRCNN → ESRGAN.
- **Metrics given**: PSNR, SSIM. **Add**: LPIPS (+ optionally NIQE for no-reference).

## Problem framing

SISR: recover HR image `Y` from LR image `X`. The degradation model matters more than the network:

- **Academic (easy) degradation**: `X = bicubic_downsample(Y)`. This is the default convention; train/test on it for fair comparison with published numbers.
- **Real-world degradation**: `X = jpeg(noise(downsample(blur(Y))))`. Models trained on easy degradation **fail** here — this gap is a key experiment (see Tier 2).

Define the degradation pipeline explicitly in code (`data/degrade.py`) and keep it consistent across all methods.

## Methods (3 tiers of sophistication)

| Method | Type | Loss / Mechanism | Expectation |
|---|---|---|---|
| **Bicubic** | Classical interp | None (cubic over 16 neighbors) | Floor baseline; blurry, loses high-freq |
| **SRCNN** (Dong 2014) | Shallow CNN | MSE/L2 → regression-to-mean | High PSNR, smooth/soft textures |
| **ESRGAN** (Wang 2018) | GAN | RRDB + perceptual (VGG) + relativistic adversarial | Sharp, realistic texture; **lower** PSNR/SSIM than SRCNN |

**Central insight (write the report around this):** Perception–Distortion Tradeoff (Blau & Michaeli, 2018). Distortion metrics (PSNR/SSIM) and perceptual quality pull in opposite directions. Do **not** conclude "SRCNN > ESRGAN" from a higher PSNR — they optimize different objectives. This is the differentiator vs other students.

## Datasets — train / val / test split (read this carefully)

The single most common leak in SR projects: tuning on the benchmark sets. Keep three **disjoint** roles with **distinct sources**:

| Split | Source | Count | Used for | Touched when |
|---|---|---|---|---|
| **train** | DIV2K **train** | 800 | fitting weights | every epoch |
| **val** | DIV2K **valid** | 100 | monitoring, early-stop, checkpoint/HP selection | during training |
| **test** | Set5 / Set14 / BSD100 / Urban100 | 5/14/100/100 | **final** benchmark numbers only | once, at the end |

**Hard rules:**
- The four benchmark sets are **TEST-ONLY**. Never train on them, never pick a checkpoint or tune a hyperparameter by looking at their scores. The number you report must come from a model selected *without* having seen test.
- Validation = DIV2K **valid** (the 100 imgs). Use it to choose best epoch / `latest` candidate.
- Classic methods (bicubic etc.) have no training, but still report them **on the same test sets** for a fair comparison.
- **Tier 2 real-world**: RealSR (Cai et al., real LR–HR pairs) or synthetically-degraded DIV2K valid → its own `test/RealSR` (or `test/real_degraded`) bucket, never mixed into the bicubic test sets.
- HR is ground truth for full-reference metrics (PSNR/SSIM/LPIPS); LR is the model input.

### Directory layout (this is what the loaders expect)

```
data/
├── train/                       # DIV2K train (800)
│   ├── HR/                      0001.png .. 0800.png
│   └── LR_bicubic/X4/           0001x4.png ..
├── val/                         # DIV2K valid (100) — model selection ONLY
│   ├── HR/
│   └── LR_bicubic/X4/
└── test/                        # benchmark — final eval ONLY, one folder per set
    ├── Set5/{HR, LR_bicubic/X4}
    ├── Set14/{HR, LR_bicubic/X4}
    ├── BSD100/{HR, LR_bicubic/X4}
    ├── Urban100/{HR, LR_bicubic/X4}
    └── RealSR/{HR, LR_bicubic/X4}     # optional, Tier 2
```

`shared/datasets.py` exposes `get_split("train"|"val"|"test", name=None, scale=4)`. `test` requires a `name` (Set5/…); train/val don't.

### Download plan

`download_data.sh` lays out the tree above automatically. Two routes under the hood:

**Route B — DIV2K from ETH → `train/` + `val/`** (full control, BasicSR-friendly):
```bash
BASE=http://data.vision.ee.ethz.ch/cvl/DIV2K
wget $BASE/DIV2K_train_HR.zip            # -> data/train/HR
wget $BASE/DIV2K_train_LR_bicubic_X4.zip # -> data/train/LR_bicubic/X4
wget $BASE/DIV2K_valid_HR.zip            # -> data/val/HR
wget $BASE/DIV2K_valid_LR_bicubic_X4.zip # -> data/val/LR_bicubic/X4
# swap X4 -> X2/X3 for other scales; *_LR_unknown_X4.zip for the harder degradation track
```

**Route A — HuggingFace `datasets` → `test/`** (auto HR–LR pairing). Note the `eugenesiow` HF naming quirk: each benchmark set lives under the **`validation`** split — that is just how HF stores it; semantically it is still our **test** data.
```python
from datasets import load_dataset
for name in ["Set5", "Set14", "BSD100", "Urban100"]:
    ds = load_dataset(f"eugenesiow/{name}", "bicubic_x4", split="validation")  # -> data/test/<name>
# DIV2K via HF if you prefer: load_dataset("eugenesiow/Div2k","bicubic_x4",split="train"/"validation")
```
`pip install datasets super-image`. Flickr2K (DF2K heavy-training) shares DIV2K's layout — drop into `train/`. RealSR: github.com/csjcai/RealSR.

> ⚠️ Network: ETH (`data.vision.ee.ethz.ch`) + huggingface.co must be reachable from the training box (Hetzner/Colab fine). Don't run inside a sandbox with a domain allowlist.

## Metrics — conventions (don't skip)

- **PSNR / SSIM**: compute on **Y channel (YCbCr)**, and **shave border pixels = scale** before computing. RGB-space or no-shave numbers won't match published results.
- **LPIPS**: AlexNet/VGG backbone, learned perceptual distance — captures what PSNR misses.
- **NIQE** (optional): no-reference, useful for real-world degraded test where there's no HR ground truth.
- Report all metrics in one table per test set + per scale.

## Scope

### Tier 1 — meets the assignment (do this first)
- Implement/run Bicubic, SRCNN (train from scratch — cheap), ESRGAN (use **pretrained** weights).
- Evaluate on Set5/Set14/BSD100/Urban100 at x4.
- Produce: benchmark table (PSNR/SSIM/LPIPS) + qualitative image grid + tradeoff discussion.

### Tier 2 — stand-out (optional, time-permitting)
- Add a modern reference: **Real-ESRGAN** or **SwinIR** (transformer) to show 2014 → present gap.
- **Degradation-mismatch experiment**: train on bicubic-LR, test on real-degraded (extra JPEG + noise) → demonstrate failure. High-impact, rarely done.
- **Deployment analysis**: params / FLOPs / inference latency per model → discuss production model selection (not just quality).
- **Demo**: Gradio/Streamlit app — upload image → x4 SR.

## Tech stack

- **PyTorch** + **BasicSR** framework (ships SRCNN, ESRGAN, Real-ESRGAN, SwinIR — avoid reimplementing).
- `torchmetrics` for PSNR/SSIM; `lpips` package for LPIPS.
- Training: Hetzner GPU or Colab. ESRGAN/SOTA → pretrained weights to save compute.
- (Optional) Gradio for the demo.

## Architecture — two parts: `classic/` and `deeplearning/`

Hard split. `classic/` = no training, deterministic, run-once. `deeplearning/` = trainable, **versioned** (see next section). Both share the same data loaders, degradation pipeline, and eval code in `shared/` so comparisons stay apples-to-apples.

```
super-res/
├── CLAUDE.md
├── shared/                      # used by BOTH parts — single source of truth
│   ├── degrade.py               # degradation pipelines (bicubic + real-world)
│   ├── datasets.py              # DIV2K loader, benchmark loaders
│   ├── metrics.py               # PSNR/SSIM/LPIPS — Y-channel + border shave
│   └── viz.py                   # qualitative grids, LR/SR/HR comparison
│
├── classic/                     # PART 1 — no training
│   ├── bicubic.py               # baseline
│   ├── interp.py                # nearest / bilinear / lanczos (extra baselines)
│   └── run_classic.py           # apply method to image/folder → eval
│
├── deeplearning/                # PART 2 — trained, versioned
│   ├── models/
│   │   ├── srcnn.py
│   │   └── esrgan.py            # or BasicSR config
│   ├── configs/                 # one yaml per training recipe
│   ├── train.py                 # produces a NEW versioned run every time (see below)
│   ├── infer.py                 # default = latest version; --version vN to override
│   ├── registry.py              # version registry helpers
│   └── checkpoints/
│       ├── srcnn/
│       │   ├── v1/ {weights.pth, config.yaml, metrics.json, train.log, meta.json}
│       │   ├── v2/ ...
│       │   └── latest -> v2     # symlink (and recorded in registry.json)
│       └── esrgan/ ...
│
├── registry.json                # model registry — source of truth for versions + latest
├── eval.py                      # benchmark any method+version → table (default: latest)
├── results/                     # tables + qualitative grids
└── app.py                       # optional Gradio demo (loads latest by default)
```

## Model versioning (deep-learning) — RULE, not optional

> **Every training run creates a new immutable version. Never overwrite an existing version. There is always a `latest` per model, and all default code (`infer.py`, `eval.py`, `app.py`) resolves to `latest` unless an explicit `--version vN` is passed.**

Conventions:
- Versions are per-model, auto-incremented: `srcnn/v1`, `srcnn/v2`, `esrgan/v1`, …
- A version dir is **frozen** once written. Each contains:
  - `weights.pth` — the checkpoint
  - `config.yaml` — frozen copy of the exact training config used
  - `metrics.json` — PSNR/SSIM/LPIPS per benchmark set (Set5/14/BSD100/Urban100) at the scale
  - `train.log` — training log
  - `meta.json` — `{date, git_commit, scale, train_set, epochs, seed, notes}`
- `registry.json` is the **source of truth**. Per model it lists every version with its headline metrics and a `latest` pointer. `train.py` calls `registry.register(...)` at the end of a run and, by default, advances `latest` to the new version (pass `--no-promote` to register without promoting).
- Promote/rollback by editing `latest` only (via `registry.py set-latest <model> <vN>`); never mutate version dirs.
- Resolution order in code: explicit `--version` → else `registry.json[model].latest` → else newest dir on disk.

**`train.py` integration** (canonical, avoids version drift):
```python
import registry
v, ckpt_dir = registry.new_run("srcnn")          # reserves v3, makes checkpoints/srcnn/v3/
# ... train ... save weights/config/log into ckpt_dir ...
registry.register_version("srcnn", metrics=eval_results,
                          version=v, notes="more epochs, lr=1e-4")
# latest now points to v3; eval.py / infer.py / app.py pick it up automatically
```
CLI: `python deeplearning/registry.py list` · `... set-latest srcnn v2` (rollback) · `... resolve srcnn`.

`registry.json` shape:
```json
{
  "srcnn":  { "latest": "v2",
              "versions": { "v1": {"psnr": {"Set5": 30.1}, "date": "...", "notes": "baseline"},
                            "v2": {"psnr": {"Set5": 30.4}, "date": "...", "notes": "more epochs"} } },
  "esrgan": { "latest": "v1", "versions": { "v1": {"lpips": {"Set5": 0.07}, "notes": "pretrained"} } }
}
```

## Roadmap

1. Setup repo (`classic/`, `deeplearning/`, `shared/`), env, BasicSR; run `download_data.sh`.
2. `shared/`: degradation pipeline + dataloaders + `metrics.py` (PSNR/SSIM/LPIPS conventions).
3. **Part 1 — classic**: bicubic + extra baselines → `eval.py` table.
4. **Part 2 — deep-learning**: train SRCNN (→ `srcnn/v1`, becomes `latest`); register ESRGAN pretrained (→ `esrgan/v1`). Each retrain bumps the version.
5. Benchmark `latest` of each model + qualitative grid.
6. Write up perception–distortion analysis (classic vs DL).
7. (Tier 2) SOTA reference, degradation-mismatch experiment, deployment metrics, demo.

## Pitfalls

1. **Don't** train ESRGAN from scratch (days of GPU). Use pretrained.
2. **Don't** compute PSNR in RGB without border shave — numbers become incomparable to literature.
3. **Don't** conclude from PSNR alone — always frame against the perception–distortion tradeoff.
4. **Don't** touch the test sets (Set5/14/BSD100/Urban100) for training or model selection — that's leakage. Select on `val` (DIV2K valid), report on `test` once.
5. Keep degradation identical across all methods, or the comparison is invalid.
6. **Never overwrite a version dir or retrain in place.** New run → new `vN`. Losing reproducibility of a reported number is worse than disk cost.
