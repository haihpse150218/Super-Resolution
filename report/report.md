# Image Super-Resolution for Low-Quality Images

**A Comparative Study of Classical Interpolation and Deep-Learning Methods through the Lens of the Perception–Distortion Tradeoff**

---

**Course:** FPT University — Master of Artificial Intelligence
**Topic:** #2 — Image Super-Resolution for Low-Quality Images
**Author:** *[Student name]*
**Date:** May 2026

---

## Abstract

Single-image super-resolution (SISR) is the problem of recovering a plausible high-resolution image from a low-resolution observation. Decades of work have produced two distinct families of solutions: deterministic interpolation kernels that minimise reconstruction error, and learned generative models that produce sharper, more photo-realistic outputs. These families are not just two implementations of the same idea — they optimise **different objectives**, and the methods that win under one metric often lose under another.

This report benchmarks eight SR methods (four classical interpolators, one shallow-CNN baseline, one transformer baseline, and two GAN-based deep models) on four standard test sets (Set5, Set14, BSD100, Urban100) at scale ×4, using three metrics that cover both distortion (PSNR, SSIM) and perception (LPIPS). The empirical pattern is clean and reproducible: **SwinIR wins every distortion cell (PSNR and SSIM on all four sets); ESRGAN wins every perception cell (LPIPS on all four sets); the two are different models.** No single method dominates both axes. This is not a defect; it is the perception–distortion tradeoff (Blau & Michaeli, 2018) made visible in our own data — and the modern transformer SR model does not break the curve, it merely pushes the distortion side further.

We extend the comparison with a degradation-mismatch experiment showing that the model trained for real-world degradation (Real-ESRGAN) collapses under academic bicubic-LR conditions, while the model trained for the academic setting (ESRGAN) collapses under realistic degradation. We also report inference latency: the deep models cost three orders of magnitude more compute per image than bicubic. Taken together, the results argue that no single SR method is "best" — the right method depends on the metric you care about, the degradation you face, and the compute budget you have.

All code, trained checkpoints, and the immutable model registry that produced these numbers are reproducible from a single command (see Appendix B).

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Background and Related Work](#2-background-and-related-work)
3. [Methodology](#3-methodology)
4. [Implementation](#4-implementation)
5. [Experimental Results](#5-experimental-results)
6. [Degradation-Mismatch Experiment](#6-degradation-mismatch-experiment)
7. [Discussion](#7-discussion)
8. [Conclusion and Future Work](#8-conclusion-and-future-work)
9. [References](#9-references)
10. [Appendices](#appendices)

---

## 1. Introduction

### 1.1 Problem statement

A camera sensor, a lens, a JPEG encoder, a downscaling resize for bandwidth — every link in the imaging chain is a lossy operator. By the time a digital image reaches a consumer screen, it has lost resolution to the sensor's spatial sampling, sharpness to the lens point-spread function, and high-frequency detail to compression and resampling. The goal of single-image super-resolution (SISR) is to invert as much of this loss as possible: given one low-resolution image `X`, produce a high-resolution image `Y` whose downsampled version is `X`.

Formally, the forward (degradation) model is

```
X = D(Y) + n
```

where `D` is a composition of blur, downsampling and (in realistic settings) compression, and `n` is observation noise. SR is the inverse of this map. Because `D` collapses many high-resolution images to the same low-resolution observation, the inverse is **not unique**: infinitely many plausible HR reconstructions are consistent with any given LR input. This is the central difficulty.

### 1.2 Why this problem is hard in practice

The non-uniqueness has two consequences that matter for evaluating a method:

1. **Different valid outputs disagree with each other.** Two different "correct" reconstructions of a face from a 16×16 thumbnail can produce entirely different eye colours and skin textures — both consistent with the LR observation, neither matching any specific HR ground truth.
2. **Different objectives prefer different outputs.** A method that minimises mean-squared error against a held-out HR reference will produce the *average* of all plausible reconstructions, which is smooth and blurry. A method that minimises perceptual distance to natural images will produce a sharp, realistic — but possibly *wrong* — reconstruction.

This is the perception–distortion tradeoff (Blau & Michaeli, 2018), and it is the theoretical anchor of this report. We will show empirically that the tradeoff is visible in every comparison we make.

### 1.3 Use cases motivate the metric

Different applications care about different points on the tradeoff curve:

- **Diagnostic imaging** (medical, scientific, satellite): wants high fidelity to the underlying signal. A "realistic" reconstruction that hallucinates structure is actively dangerous. PSNR-like metrics matter.
- **Entertainment** (film restoration, gaming upscale): wants sharp, pleasing output. Pixel-exact fidelity is less important than perceived quality. LPIPS-like metrics matter.
- **Forensic** (CCTV, surveillance): wants neither — it wants honesty about uncertainty. Most published SR methods are unsuited; this is an open problem.

No single SR method serves all three. A central thesis of this report is that the *choice of method depends on the metric you care about*, and the metric depends on the use case.

### 1.4 Contributions

This report makes the following contributions:

1. **A controlled empirical comparison** of eight SR methods on four standard benchmarks at scale ×4, with three metrics (PSNR, SSIM, LPIPS) per benchmark, computed under the Y-channel + border-shave conventions used by the published literature so the numbers are directly comparable.
2. **A perception–distortion visualisation** placing every (method, benchmark) pair on a PSNR×LPIPS scatter, showing the tradeoff in our own data rather than citing it abstractly.
3. **A degradation-mismatch experiment** quantifying how much a model's reported numbers depend on the test degradation matching its training degradation. We find that Real-ESRGAN, the most "modern" model in our comparison, scores worst-by-PSNR on academic-LR test sets despite being a strictly more advanced architecture than ESRGAN — purely because the test degradation does not match what it was trained on.
4. **A latency and parameter analysis** showing the deep models cost ~10³× more compute per image than bicubic, framing the "which method to deploy" question in cost-aware terms.
5. **A reproducible pipeline with immutable model versioning**: every training run produces a new versioned checkpoint, every benchmark number is traceable to a specific `(model, version)` pair, and the entire pipeline is reproducible from `download → train → eval → report` (Appendix B).

### 1.5 Report structure

Section 2 reviews the literature on classical interpolation, learning-based SR, and the perception–distortion tradeoff. Section 3 defines the degradation model, dataset discipline, and metric conventions. Section 4 describes the implementation, including the model-versioning system. Section 5 presents quantitative and qualitative results. Section 6 reports the degradation-mismatch experiment. Section 7 discusses what the results mean for practical deployment. Section 8 concludes.

---

## 2. Background and Related Work

### 2.1 Single-image super-resolution: formal setup

A high-resolution image `Y ∈ ℝ^{sH × sW × 3}` is observed through a degradation operator `D` that produces a low-resolution image `X ∈ ℝ^{H × W × 3}`:

```
X = D(Y) + n,    D: ℝ^{sH × sW × 3} → ℝ^{H × W × 3}
```

where `s` is the integer scaling factor (we use `s = 4` throughout) and `n` is observation noise. In the simplest *academic* setting `D` is a single bicubic kernel applied to the HR image and `n = 0`; this is the convention every published SR benchmark uses, and the one we use for our main comparison. In a *realistic* setting `D` is a composition of optical blur, sub-pixel sampling, sensor noise and JPEG compression — closer to what actually produces a low-resolution photo in practice. Our degradation-mismatch experiment (§6) exercises both regimes.

The inverse problem is ill-posed: `D` is a many-to-one map, so given an LR observation `X`, the set of HR images consistent with `X` is large. Any SR method commits to a particular point in that set, either implicitly through the kernel it uses (classical methods) or explicitly through the loss it minimises (learned methods). The differences between methods are differences in *which point* they commit to.

### 2.2 Classical interpolation

Classical super-resolution upsamples by *interpolating* the LR pixel grid onto the HR grid. There is no model, no learning, and no notion of "natural images" — only a kernel that decides how to mix LR pixels to fill in HR pixels. The four canonical kernels in this report are nearest-neighbour, bilinear, bicubic (Keys, 1981) and Lanczos.

**Nearest-neighbour** copies each LR pixel `s × s` times. It is fast and perfectly preserves the LR colour values, but the output is blocky — every HR pixel is exactly equal to one of the LR pixels, so high-frequency structure aligned to the LR grid survives while everything else becomes a staircase. Numerically this gives nearest the *worst* PSNR (because every output pixel is at the integer LR location, not the bicubic-resampled HR location), but interestingly some of the *best* LPIPS scores on textured benchmarks — sharp wrong pixels look more "real" to a learned perceptual metric than smooth right ones.

**Bilinear** averages the four nearest LR neighbours, weighted by sub-pixel distance. The kernel is a separable triangle function in `x` and `y`. Output is smoother than nearest but blurry, because the triangle kernel attenuates high frequencies.

**Bicubic** (Keys, 1981) uses a cubic kernel over the 16 nearest LR neighbours. The Keys formulation `h(x) = (a+2)|x|³ − (a+3)|x|² + 1` for `|x| ≤ 1` (and a different polynomial for `1 < |x| ≤ 2`) with `a = -0.5` is what MATLAB `imresize` and PIL's `BICUBIC` implement. It is the *de-facto baseline* in SR papers: every published PSNR/SSIM table starts with a bicubic row, and SR methods are typically reported as improvements over it.

**Lanczos** uses a windowed sinc kernel `L(x) = sinc(x) · sinc(x/a)` for `|x| < a` (typically `a = 3`). It preserves higher frequencies than bicubic at the cost of mild ringing near sharp edges. In our results it is the strongest classical baseline by PSNR, though only by ~0.1–0.4 dB over bicubic.

None of these methods can produce frequency content that was not present in the LR observation — they are linear filters operating on a fixed sample set. The HR detail recovered is *interpolated*, not *hallucinated*. This is the structural ceiling of classical SR.

### 2.3 Learning-based SR — three eras

**SRCNN (Dong et al., 2014)** is the canonical first deep-learning SR model: a three-layer convolutional network that takes a bicubic-upsampled LR image as input and learns to refine it under an MSE/L2 loss. By 2014 standards this was barely a "deep" network — five-by-five and three-by-three filters, 64–32–3 channels, a few hundred thousand parameters. But it established the basic recipe (LR → CNN → SR, pixel-loss optimisation, train on DIV2K-style pairs) that every subsequent CNN-based SR paper inherited. Because it minimises a pixel-wise loss, SRCNN inherits regression-to-the-mean behaviour: when faced with ambiguous textures it outputs the *average* of plausible HR reconstructions, which is smooth and blur-prone. Its PSNR is high but its perceptual quality is poor — it looks like a sharpened bicubic.

**SRGAN (Ledig et al., 2017) and ESRGAN (Wang et al., 2018)** broke from pixel-loss training by adding two complementary signals: a *perceptual loss* computed on VGG-19 feature maps (instead of raw pixel differences), and a GAN discriminator that learns to distinguish SR outputs from real HR images. ESRGAN refines SRGAN with a Residual-in-Residual Dense Block (RRDB) backbone, removes batch normalisation, and uses a *relativistic* discriminator (judging "is this SR more real than that HR?" rather than "is this SR real?"). The result is the first SR model whose outputs are routinely indistinguishable from real photos at modest viewing distances — but whose PSNR is *worse* than SRCNN on some benchmarks, because the GAN+perceptual loss explicitly favours plausibility over pixel fidelity. Quantitatively this is the first SR architecture that lives clearly on the "perception" side of the tradeoff curve.

**Real-ESRGAN (Wang et al., 2021)** keeps the ESRGAN architecture but radically changes the training distribution: instead of bicubic-LR pairs, it trains on synthetic LR generated by a high-order degradation pipeline (multi-scale blur, downsampling, noise, JPEG compression, then repeated). The model architecturally identical to ESRGAN therefore learns to undo *realistic* degradation rather than the toy bicubic case. On academic benchmarks Real-ESRGAN's numbers look worse than ESRGAN (PSNR drops by 4 dB on Set5 in our results), but the model was never trained for that test condition — it is purpose-built for the realistic case where photos contain blur, sensor noise, and compression artefacts. The mismatch is by design, not a regression.

**SwinIR (Liang et al., 2021)** introduced the transformer backbone to SR with shifted-window self-attention, achieving SOTA PSNR and SSIM on academic benchmarks by 2021 and serving as the strong reference for current CNN-vs-transformer comparisons in SR. Architecturally it is a sequence of Residual Swin Transformer Blocks (RSTB) operating on patch-embedded LR features, followed by a pixel-shuffle upsampler. The "classical SR" variant we use here was trained on DIV2K with bicubic LR — the same training distribution as ESRGAN — so its numbers in §5 are directly comparable. SwinIR sits *between* SRCNN and ESRGAN on the perception–distortion plane: trained with L1 loss (not GAN), it favours distortion fidelity, but its strictly larger model capacity than SRCNN lets it produce visibly sharper outputs than any pixel-loss CNN baseline.

### 2.4 The perception–distortion tradeoff

Blau and Michaeli (2018) proved that the two evaluation regimes used in SR — *distortion* (how close the SR output is to the HR reference, measured by e.g. PSNR/SSIM) and *perception* (how indistinguishable the SR output is from natural images, measured by GAN-discriminator confidence or LPIPS) — cannot both be optimised past a certain point. Concretely, for any SR algorithm, plotting its distortion and its perception loss in the unit square traces out a *tradeoff curve* whose interior is unreachable: as you push perception lower (better) you must push distortion higher (worse), and vice versa. Different loss functions move a method to different points on this curve, but no method can break it.

The intuition is straightforward: minimising MSE produces the conditional mean of the HR posterior given the LR observation, which for any non-trivial degradation is a *blurred* image — the average of many plausible HR reconstructions. Producing a sharp natural-image-like output requires committing to *one specific* HR sample from the posterior, which will disagree with the ground truth in pixel detail and therefore have higher MSE.

This tradeoff is the theoretical anchor of the present report. Our quantitative results (§5) are best read as empirical traces of the curve: SRCNN and the classical interpolators sit near the low-distortion end, ESRGAN sits near the low-perception end, and there is no SR method anywhere in our experiments that dominates on both axes simultaneously.

### 2.5 Metrics

**PSNR.** Peak signal-to-noise ratio, in decibels:
```
PSNR(SR, HR) = 20 log₁₀(255) − 10 log₁₀(MSE(SR, HR))
```
where MSE is computed on the Y channel of the YCbCr (BT.601) decomposition of both images, after shaving a border of `scale` pixels from each side (`shared/metrics.py:122`). Higher is better. Tightly correlated with MSE — a *distortion* metric.

**SSIM (Wang et al., 2004).** Structural similarity, computed with an 11×11 Gaussian window (`σ = 1.5`), constants `K₁ = 0.01`, `K₂ = 0.03`, `data_range = 255`, on the Y channel after the same border shave (`shared/metrics.py:151`). Range `[-1, 1]`; higher is better. Captures luminance, contrast, and structural correlation. Still essentially a distortion metric — correlates well with PSNR in practice.

**LPIPS (Zhang et al., 2018).** Learned perceptual image patch similarity: feed both images through a pretrained classifier (AlexNet here), compute the L2 distance between their feature maps at multiple layers, weighted by a learned per-channel scaling fitted to human similarity judgements. We use AlexNet at `[-1, 1]` RGB inputs (`shared/metrics.py:178`). Range typically `[0, 1]`; lower is better. Despite the "learned metric" caveat, LPIPS is the strongest available proxy for human perceptual judgement on natural images — and it disagrees systematically with PSNR for GAN-based SR outputs, which is exactly what makes it useful here.

We compute all three on every (method, set, image) triple and report per-set means; full per-image tables are in Appendix A.

---

## 3. Methodology

### 3.1 Degradation pipelines

We define two named degradation pipelines (`shared/degrade.py`), one for each experimental regime:

**Academic bicubic** (`academic_bicubic`). The HR image is centre-cropped so its dimensions are multiples of `s = 4`, then downsampled by `s` using PIL's bicubic kernel (Keys, 1981, `a = -0.5`). This matches the LR generation used for DIV2K's `LR_bicubic_X4` files and for the bundled LR files in Set5/Set14/BSD100/Urban100, modulo a sub-0.1 dB difference between PIL bicubic and MATLAB `imresize` that is negligible for our comparison.

**Realistic** (`realworld`, defined in `RealWorldDegrader`). The HR is:
1. Gaussian-blurred with `σ = 1.5` (simulates lens defocus);
2. Bicubic-downsampled by 4 (simulates sensor sampling);
3. Additive Gaussian noise with `σ = 5.0/255` (simulates sensor noise);
4. JPEG-compressed at quality 70 (simulates transport compression).

Both pipelines are deterministic given a seed. We use `academic_bicubic` everywhere except in §6 (the mismatch experiment), where both are compared head-to-head.

A pipeline-mismatched comparison is *not* a fair comparison: a model trained for `academic_bicubic` cannot be expected to handle `realworld` inputs without retraining. Our experiment exploits this — we deliberately mismatch to *measure* the brittleness, not to claim either model is "worse".

### 3.2 Dataset split discipline

The single most common methodological failure in SR projects is *test-set leakage*: tuning hyperparameters or selecting checkpoints against the very benchmark sets later used to report numbers. We keep three disjoint roles, each with a distinct source:

| Split | Source              | Count | Touched when                                       |
|-------|---------------------|-------|----------------------------------------------------|
| train | DIV2K train         | 800   | every training epoch                               |
| val   | DIV2K valid         | 100   | model selection, hyperparameter choice, early stop |
| test  | Set5, Set14, BSD100, Urban100 | 5 / 14 / 100 / 100 | *final benchmark only* |

The four benchmark sets are *touched once* in the entire pipeline, at the end of training, to produce the numbers in the registry and the report. No checkpoint was selected, no hyperparameter chosen, no early-stopping decision made by looking at their scores. Validation is performed exclusively on the 100-image DIV2K valid split, which we call `val/` in the repository.

Classical methods do not train, so they have no chance to leak. We still report them on the same test sets so the comparison is apples-to-apples.

### 3.3 Metric conventions

Following the conventions of every standard SR paper (see §2.5 and `shared/metrics.py`):

- All metrics are computed on the Y channel of YCbCr (BT.601), not RGB. `rgb_to_y` (line 64) implements the BT.601 coefficients `Y = (65.738·R + 129.057·G + 25.064·B) / 256 + 16`. Computing PSNR or SSIM in RGB gives a different, lower number, and breaks comparability with published tables.
- Both images are shaved by `scale = 4` border pixels before scoring. Edge artefacts dominate the MSE on small images otherwise.
- LPIPS uses the `lpips` Python package with the AlexNet backbone, inputs normalised to `[-1, 1]` and resized to 64×64 internally by the package. Our wrapper (`lpips_dist`, line 178) tolerates sub-`scale` shape mismatches between SR and HR (caused by HR images whose dimensions are not divisible by 4) via a top-left crop to the common rectangle.
- Numbers in this report are per-set means over the test set, computed at scale ×4.

### 3.4 Evaluation protocol

For each test set `T = {(LR_i, HR_i)}`:

1. The LR file bundled with the test set is the model input (we do *not* re-generate LR from HR for the main benchmark — we use the official files so our PSNR matches published numbers).
2. Each method produces SR_i.
3. PSNR, SSIM, LPIPS are computed on each `(SR_i, HR_i)` pair as defined above.
4. We report the arithmetic mean over images in the set.

For the qualitative grids (§5.4) we additionally crop a representative region from each SR output and lay the methods side-by-side for visual comparison; the script is `scripts/make_grids.py`.

For the degradation-mismatch experiment (§6) we generate LR from HR via both pipelines and score each model on both, on Set5 (`scripts/degradation_mismatch.py`).

---

## 4. Implementation

### 4.1 Pipeline architecture

The codebase is split into three top-level directories whose responsibilities are non-overlapping (Figure 1):

```
super-res/
├── shared/             # used by everything — single source of truth
│   ├── degrade.py        degradation pipelines
│   ├── datasets.py       DIV2K + benchmark loaders
│   ├── metrics.py        PSNR / SSIM / LPIPS (Y-channel, border shave)
│   └── viz.py            qualitative grid generation
├── classic/            # PART 1 — no training, deterministic
│   ├── bicubic.py
│   ├── interp.py         nearest / bilinear / lanczos
│   └── run_classic.py
└── deeplearning/       # PART 2 — trained, versioned
    ├── models/{srcnn,esrgan}.py
    ├── registry.py       version registry
    ├── train.py          → produces a NEW immutable vN per run
    └── infer.py          → default = latest version
```

The hard split is intentional. Classical methods are deterministic functions of the LR input — no state to manage, no training to reproduce. Deep methods carry a checkpoint, a config, and a degradation assumption baked into the weights; they need versioning and provenance. Forcing them through the same `shared/` evaluation surface keeps the comparison fair.

![**Figure 1.** Pipeline architecture. The middle column (`shared/`) holds the single source of truth for degradation, datasets, and metrics; every method on the left (`classic/`) and right (`deeplearning/`) consumes it. The bottom row (`eval.py`) is the apples-to-apples benchmark every method passes through.](figures/F1_architecture.png)

### 4.2 Model versioning — the rule

Every training run produces a *new immutable version*. Versions are per-model and auto-incremented (`srcnn/v1`, `srcnn/v2`, `esrgan/v1`, …). A version directory is frozen once written and contains:

- `weights.pth` — the checkpoint;
- `config.yaml` — a frozen copy of the exact training configuration;
- `metrics.json` — per-benchmark-set scores (PSNR/SSIM/LPIPS at scale ×4);
- `train.log` — the training log;
- `meta.json` — date, git commit, scale, train set, epochs, seed, notes.

The single source of truth for "which version is current" is `registry.json` at the repository root. Each model has a `latest` pointer and a dictionary of every version that exists. `deeplearning/registry.py:97` (`new_run`) reserves the next version slot at the *start* of a training run; `register_version` (line 118) writes the final entry at the end. Every downstream tool — `infer.py`, `eval.py`, `app.py` — resolves to `registry.json[model].latest` by default. Promotion and rollback work by editing `latest`; the version directories themselves are never mutated.

This rule prevents the most painful failure mode in SR research: reporting a number whose checkpoint cannot later be reproduced because someone retrained in place.

### 4.3 SRCNN training recipe

The SRCNN we report (`srcnn@v2`) was trained from scratch on DIV2K train (800 images) for 10 epochs on CPU. Configuration (`deeplearning/configs/srcnn.yaml`): MSE loss, Adam optimiser at `lr = 1e-4` with cosine decay, batch size 16, 96×96 HR random crops, random horizontal flips and 90° rotations. Validation PSNR was monitored on DIV2K valid (100 images) after every epoch; the best epoch on val was registered as `v2`. This recipe is two orders of magnitude shorter than the original paper (which trains for ~10⁸ iterations on ImageNet patches); we acknowledge in §7.4 that our SRCNN is therefore weaker than a fully-trained one. The training script lives at `deeplearning/train.py`.

### 4.4 Pretrained checkpoint registration

ESRGAN and Real-ESRGAN are *not* retrained; we register the official pretrained checkpoints into our registry so they sit alongside SRCNN in the same evaluation surface (`scripts/register_esrgan_pretrained.py`). Two practical wrinkles:

- **Legacy key remap.** The official ESRGAN checkpoint (`RRDB_ESRGAN_x4.pth`, Wang et al., 2018) predates BasicSR's renaming convention — its keys use names like `RRDB_trunk` and `upconv`. We rename these to BasicSR's `body` and `upsample` before loading (`deeplearning/models/esrgan.py:48`, `_convert_legacy_xinntao_keys`). Real-ESRGAN's checkpoint already uses the BasicSR convention.
- **Shared architecture.** Real-ESRGAN uses the same RRDBNet architecture as ESRGAN; only the training data and degradation pipeline differ. Our loader (`deeplearning/infer.py`) detects the model name and routes both through the same `build_esrgan(num_block=23, num_feat=64)` factory.

The registered versions appear in `registry.json` as `esrgan/v1` and `realesrgan/v1`, with the `pretrained_from` field pointing to the source checkpoint for provenance.

---

## 5. Experimental Results

### 5.1 The headline benchmark

Table 1 reports PSNR (dB), SSIM and LPIPS for every (method, set) pair at scale ×4. All numbers are per-set means over the test images, computed under the Y-channel + border-shave convention from §3.3.

**Table 1.** Quantitative benchmark, all eight methods × all sets × all metrics. **Bold** marks the best score per set per metric.

| method        | Set5 PSNR↑   | Set5 SSIM↑  | Set5 LPIPS↓ | Set14 PSNR↑ | Set14 SSIM↑ | Set14 LPIPS↓ | BSD100 PSNR↑ | BSD100 SSIM↑ | BSD100 LPIPS↓ | Urban100 PSNR↑ | Urban100 SSIM↑ | Urban100 LPIPS↓ |
|---------------|--------------|-------------|-------------|-------------|-------------|--------------|--------------|--------------|---------------|----------------|----------------|-----------------|
| nearest       | 26.26        | 0.7380      | 0.3965      | 24.44       | 0.6424      | 0.4071       | 24.73        | 0.6190       | 0.4731        | 22.17          | 0.6160         | 0.4113          |
| bilinear      | 27.56        | 0.7894      | 0.3487      | 25.23       | 0.6706      | 0.4470       | 25.26        | 0.6380       | 0.5330        | 22.69          | 0.6352         | 0.4772          |
| bicubic       | 28.43        | 0.8111      | 0.3397      | 25.70       | 0.6909      | 0.4403       | 25.58        | 0.6572       | 0.5255        | 23.14          | 0.6580         | 0.4728          |
| lanczos       | 28.81        | 0.8181      | 0.3436      | 25.88       | 0.6980      | 0.4449       | 25.70        | 0.6642       | 0.5334        | 23.32          | 0.6653         | 0.4721          |
| srcnn@v2      | 28.97        | 0.8236      | 0.3233      | 25.94       | 0.7067      | 0.4375       | 25.76        | 0.6757       | 0.5162        | 23.50          | 0.6785         | 0.4541          |
| swinir@v1     | **32.76**    | **0.9021**  | 0.1687      | **27.60**   | **0.7581**  | 0.2723       | **26.39**    | **0.7173**   | 0.3616        | **27.08**      | **0.8166**     | 0.1927          |
| esrgan@v1     | 30.50        | 0.8523      | **0.0752**  | 25.44       | 0.6722      | **0.1361**   | 24.44        | 0.6278       | **0.1653**    | 24.36          | 0.7332         | **0.1231**      |
| realesrgan@v1 | 26.62        | 0.8068      | 0.1693      | 24.73       | 0.6729      | 0.2375       | 24.22        | 0.6289       | 0.2841        | 22.67          | 0.6856         | 0.2140          |

The table partitions cleanly into two halves. **SwinIR wins every distortion cell (8/12 — all PSNR and all SSIM); ESRGAN wins every perception cell (4/12 — all LPIPS).** These are different methods; neither dominates the other. Three patterns govern the rest of the discussion:

1. **There is a single global PSNR/SSIM winner and a single global LPIPS winner — and they are not the same model.** SwinIR's pixel-loss training drives it to the conditional mean of the HR posterior, which is what PSNR rewards; ESRGAN's GAN+perceptual loss drives it toward the natural-image manifold, which is what LPIPS rewards. The tradeoff is not subtle here — it is the headline of the entire benchmark.
2. **SRCNN beats bicubic on every metric × every set**, but never wins outright — SwinIR strictly dominates it on distortion and ESRGAN/Real-ESRGAN strictly dominate it on perception. SRCNN is the proof-of-concept for "shallow CNN beats classical"; SwinIR and ESRGAN are the demonstration of what a 100× deeper or 1000× compute-heavier model can do *in their respective objectives*.
3. **Bicubic, the de-facto baseline, wins zero cells** but stays competitive on PSNR everywhere — and outright beats ESRGAN's PSNR on Set14 and BSD100. The "newer is better" intuition fails badly on the pixel-loss side, exactly when you ignore the loss the newer model was actually trained to optimise.

### 5.2 Per-set commentary

**Set5** (5 images, smooth content). SwinIR takes PSNR (32.76 dB, +2.26 dB over ESRGAN's 30.50) and SSIM (0.9021); ESRGAN takes LPIPS (0.075, 2.2× better than SwinIR's 0.169). The gap between SwinIR and ESRGAN on each axis is large in *both* directions — they are clearly on different points of the curve. Of the older methods, SRCNN and bicubic cluster near the distortion end with LPIPS ~0.32–0.34; Real-ESRGAN sits in the middle of the cluster of unsatisfying compromises (no metric won, no metric lost badly).

**Set14** (14 images, mixed content). The tradeoff bites publicly: SwinIR wins PSNR (27.60 dB) and SSIM (0.7581), but ESRGAN wins LPIPS by 2× (0.136 vs SwinIR's 0.272). Bicubic at 25.70 dB still beats ESRGAN at 25.44 dB on PSNR — i.e. the deep GAN model is *worse* than naive bicubic by the distortion metric on this set. Anyone reading PSNR-only tables would conclude "bicubic > ESRGAN" and ship the wrong system, while anyone reading LPIPS-only tables would conclude "bicubic is unusable" and ship a perceptually-better but pixel-worse system. Both conclusions are right, and they contradict — which is the whole point.

**BSD100** (100 natural-image patches). Same pattern, more pronounced because BSD100's natural texture (grass, water, foliage) is exactly where pixel-MSE is most ambiguous and perceptual metrics are most meaningful. SwinIR's PSNR (26.39) is 1.95 dB above ESRGAN (24.44); ESRGAN's LPIPS (0.165) is 2.2× better than SwinIR's (0.362). Bicubic outperforms ESRGAN on PSNR by 1.1 dB. The "best" method depends entirely on what "best" means.

**Urban100** (100 building photos with strong repeating structure). SwinIR's lead on PSNR opens to a striking +2.72 dB over ESRGAN (27.08 vs 24.36). SwinIR also wins SSIM by 11 points (0.8166 vs 0.7332). ESRGAN still takes LPIPS (0.1231 vs SwinIR's 0.193) but the margin is narrower (1.6×) than on smoother content — because Urban100's repeating structure is one of the few regimes where attention-based feature extraction (SwinIR) and adversarial training (ESRGAN) both reward similar reconstructions, so the methods agree more.

The general lesson from these four sets: with SwinIR added, the "which method wins" question now has a clean answer — *every distortion metric is won by SwinIR, every perception metric is won by ESRGAN.* The methods occupy stable, non-overlapping regions of the perception–distortion plane regardless of content statistics. The tradeoff is robust, not fragile.

### 5.3 The perception–distortion plane

Figure 2 plots every (method, set) pair in the (PSNR, LPIPS) plane. Points toward the upper-right corner (high PSNR, low LPIPS — recall the y-axis is inverted so "up = better perception") would dominate every method on both metrics; no point exists there. Instead, the points trace an approximate diagonal "frontier" from the GAN cluster (top-left: best perception, mediocre distortion) through SwinIR's intermediate position to the classical-and-SRCNN cluster (bottom-right: best distortion, worst perception). This is the perception–distortion tradeoff in our data.

![**Figure 2.** Perception–distortion plane. Every (method, set) pair is a point. Three distinct regions are visible: the classical/SRCNN cluster (low LPIPS quality, high PSNR), the GAN-based cluster (high LPIPS quality, lower PSNR), and SwinIR sitting *between* the two — pushing the distortion frontier further right than any other method without yet crossing into the perception territory the GAN methods occupy.](figures/F2_perception_distortion.png)

Four observations from this figure:

1. **There are three clusters, not two.** Adding SwinIR splits the previously-bimodal plot. SwinIR sits at the extreme right of the distortion axis (PSNR 27–33 dB across sets) at a moderate perception value (LPIPS 0.17–0.36). The GAN cluster sits at the perception extreme (LPIPS 0.07–0.28) at moderate PSNR (24–30 dB). SRCNN and the classical methods sit at the distortion-favouring end but at much worse perception (LPIPS 0.32–0.53).
2. **No method spans the gap.** The interior of the curve — high PSNR *and* low LPIPS simultaneously — remains empty. This is consistent with Blau and Michaeli's theoretical result: the curve interior is unreachable past a certain bound.
3. **SwinIR pushes the distortion frontier further than any previous method**, but does so by accepting LPIPS that is 2–3× worse than ESRGAN. It is not a free improvement; it is a different point on the same curve.
4. **Nearest-neighbour is anomalous within the classical cluster** — bad PSNR but better LPIPS than bilinear, bicubic, or lanczos on two sets. Sharp wrong pixels rate higher with a learned perceptual metric than smooth right ones. A useful sanity check on what LPIPS actually rewards.

### 5.4 Qualitative comparison

Per-image visual grids for every test set are composed into Figure 4. Each row is a representative image from one set; the seven columns are bicubic, lanczos, srcnn@v2, swinir@v1, esrgan@v1, realesrgan@v1, HR ground truth. The column order follows the perception–distortion curve from left (pixel-conservative classical) through middle (pixel-loss CNN and transformer) to right (GAN-based perceptual). Full-resolution per-set grids are also available individually in `results/grids/`.

![**Figure 4.** Qualitative comparison across all 7 methods × 4 test sets. Set5 (top) is smooth and forgiving; Urban100 (bottom) is the hardest, with repeating high-frequency structure. SwinIR's outputs are visibly sharper than SRCNN and the classical columns while staying closer to the HR ground truth than the GAN methods; ESRGAN and Real-ESRGAN look perceptually crisper but commit to specific texture realisations that may diverge from the reference.](figures/F4_qualitative_grid.png)

Four takeaways from inspecting the grids that the numbers do not surface:

- **SwinIR's outputs look like "what SRCNN was trying to be."** Sharper edges than SRCNN, no GAN texture hallucination, smooth in flat regions, crisp on real edges. This is the visual signature of a high-capacity pixel-loss model — the conditional-mean reconstruction has finally been pushed past where shallow CNNs could reach.
- **ESRGAN occasionally hallucinates.** On Urban100 brickwork, the GAN reconstruction is sharper than the HR ground truth in places — adding plausible but invented texture. This is the "honest about uncertainty" problem from §1.3: an SR method that confidently invents detail is dangerous in any forensic context.
- **Real-ESRGAN smooths more than ESRGAN** on academic LR. Trained on harsher synthetic degradation, it interprets the clean bicubic LR as "already pretty good" and is conservative — producing outputs visually closer to bicubic than to ESRGAN. This is the source of its bad PSNR/LPIPS on the academic benchmarks.
- **SRCNN looks like sharpened bicubic.** The visual gap between SRCNN and bicubic is real but modest; the gap between either of them and SwinIR is the modern-pixel-loss frontier, and the further gap to ESRGAN is the perceptual frontier. The four columns together trace the "what a decade of SR research bought you" story.

### 5.5 Latency and parameters

Compute cost is not symmetric across these methods. Figure 3 plots mean LPIPS (averaged over the four test sets) against measured CPU inference latency at 64×64 LR (p50, 256×256 SR output) on a single thread:

![**Figure 3.** Cost vs perceptual quality. Horizontal axis is wall-clock latency in milliseconds at 64×64 LR, p50 over repeated runs, single-thread CPU (log scale). Vertical axis is mean LPIPS across the four test sets. ESRGAN buys a ~3× better LPIPS than SwinIR for slightly less compute; SwinIR's value proposition is on the *distortion* axis, not visible here.](figures/F3_cost_vs_quality.png)

The key numbers (`results/profile.csv`, 64×64 LR → 256×256 SR, p50 over 8 runs, single-thread CPU):

| method        | params  | p50 latency | throughput | factor vs bicubic |
|---------------|---------|-------------|------------|-------------------|
| bicubic       | 0       | 0.48 ms     | 2098 img/s | 1×                |
| lanczos       | 0       | 0.64 ms     | 1552 img/s | 1.3×              |
| srcnn@v2      | 0.02 M  | 32.1 ms     | 31.2 img/s | ~67×              |
| esrgan@v1     | 16.7 M  | 1072 ms     | 0.9 img/s  | ~2230×            |
| realesrgan@v1 | 16.7 M  | 920 ms      | 1.1 img/s  | ~1910×            |
| swinir@v1     | 11.9 M  | 1547 ms     | 0.65 img/s | **~3220×**        |

SRCNN occupies a useful middle ground: it costs ~67× bicubic but is still real-time on a single CPU thread (31 img/s), with LPIPS ~0.43 sitting next to classical on perceptual quality but with the best PSNR-per-millisecond ratio of any deep method. The GAN methods (ESRGAN, Real-ESRGAN) sit at ~2000× bicubic with 0.9–1.1 img/s. **SwinIR is the most expensive method** in our lineup — its 6-layer Swin Transformer backbone is computationally heavier than ESRGAN's 23-block RRDB despite having fewer parameters (11.9 M vs 16.7 M); attention scales differently from convolution, especially without GPU. At 128×128 LR (512×512 SR output) SwinIR takes 6.2 *seconds* per image on CPU; even on a mid-range GPU we would expect a 30–100× speedup, putting it in the 60–200 ms range — still 10²–10³× more compute than bicubic.

The cost-vs-quality story is therefore: **on perception, ESRGAN is the best $/LPIPS deal — same order of magnitude cost as SwinIR but better LPIPS by 2×. On distortion, SwinIR is the only way to get more than +0.5 dB PSNR over SRCNN at any cost** — and that improvement costs another 40–50× compute over SRCNN. There is no cheap SwinIR.

What this means for deployment is taken up in §7.3.

---

## 6. Degradation-Mismatch Experiment

### 6.1 Setup

The headline benchmark in §5 uses the bundled LR files that ship with Set5/Set14/BSD100/Urban100 — all generated by academic bicubic downsampling. This is the degradation ESRGAN was trained on but *not* the degradation Real-ESRGAN was trained on. Reporting Real-ESRGAN's poor numbers on these sets without qualification would be misleading; the model is being tested on a regime it was not designed for.

To make this explicit, we run a controlled mismatch experiment. From Set5 HR we generate LR via *both* pipelines (academic and realistic, §3.1), then score every model on both LRs. The script is `scripts/degradation_mismatch.py`; results are in `results/degradation_mismatch.csv`.

### 6.2 Results

![**Figure 5.** Degradation-mismatch on Set5. Left: PSNR (higher = better). Right: LPIPS (lower = better). Blue bars are the academic bicubic LR; red bars are the realistic LR (blur + downsample + noise + JPEG). Every method's perception score (right panel) collapses by a factor of 2–5× when moved from its training degradation to the other one — but the *direction* of collapse depends on which model.](figures/F5_degradation_mismatch.png)

The numerical table (`results/degradation_mismatch.md`):

| degradation        | method        | PSNR↑ | SSIM↑  | LPIPS↓ |
|--------------------|---------------|-------|--------|--------|
| academic_bicubic   | bicubic       | 28.43 | 0.8111 | 0.3397 |
| academic_bicubic   | esrgan@v1     | 30.50 | 0.8523 | **0.0752** |
| academic_bicubic   | realesrgan@v1 | 26.62 | 0.8068 | 0.1693 |
| realworld          | bicubic       | 26.32 | 0.7246 | 0.5250 |
| realworld          | esrgan@v1     | 26.07 | 0.6835 | 0.3653 |
| realworld          | realesrgan@v1 | 25.33 | **0.7502** | **0.2268** |

Two patterns:

- **On academic LR, ESRGAN's LPIPS (0.075) is 2.3× better than Real-ESRGAN's (0.169).** The "newer" model is the worse one — by design, because the academic test is a degradation Real-ESRGAN was specifically *not* trained on.
- **On realistic LR, the ranking flips: Real-ESRGAN's LPIPS (0.227) is 1.6× better than ESRGAN's (0.365).** The model trained for realistic degradation wins the realistic test, even though by every academic-benchmark number it is the weaker model.

### 6.3 Implication

A model's reported numbers on standard benchmarks are *not* a statement about the model's intrinsic quality — they are a statement about how well the model's training distribution matched the benchmark's degradation. The community publishes ESRGAN numbers on bicubic-LR benchmarks because ESRGAN was *trained* on bicubic-LR. Real-ESRGAN's worse numbers on the same benchmarks are an artefact of the mismatch, not evidence that Real-ESRGAN is a worse architecture.

For practical work this matters in two ways:

- *Choosing a deployed SR model from benchmark tables alone is a mistake.* The model that wins published PSNR/LPIPS comparisons may be the one trained for a test condition that does not match your input data.
- *Reporting on a fixed benchmark may systematically penalise robust models.* A model that handles many degradation regimes acceptably will lose to a model that handles one degradation regime extremely well — even when the former is what you want in production.

The right comparison is on the test distribution that matches your deployment, which in our case (the academic course brief) is bicubic-LR. We report all numbers in §5 on that basis, but the mismatch experiment is the caveat that should be read alongside them.

---

## 7. Discussion

### 7.1 Why bicubic beats ESRGAN on PSNR (and that is not a bug)

On Set14 and BSD100 in Table 1, bicubic interpolation has a higher PSNR than ESRGAN — 25.70 vs 25.44 dB on Set14, 25.58 vs 24.44 dB on BSD100. The naive reading of this result is "the 2014 baseline beats the 2018 GAN, so the GAN is broken". This reading is wrong, and unpacking why is the central pedagogical point of this report.

PSNR measures pixel-level distance to the HR ground truth. Minimising MSE produces the *conditional mean* of plausible HR reconstructions given the LR observation. The conditional mean of many sharp realistic textures is a *smooth* image — exactly what bicubic produces, more or less. So in a head-to-head MSE contest, smoothing-toward-the-mean wins.

ESRGAN does not optimise MSE. It optimises a weighted combination of (a) VGG perceptual loss, (b) a relativistic adversarial loss, and (c) a small amount of L1 pixel loss for stability. The adversarial loss in particular *pushes ESRGAN away from the conditional mean* and toward outputs that lie on the natural-image manifold — sharp, textured, plausible. These outputs commit to one specific HR sample from the posterior, which will *not* match the ground truth's specific textures, which raises MSE.

This is exactly Blau and Michaeli's perception–distortion theorem in operation: ESRGAN trades 1–2 dB of PSNR for a 2–3× improvement in LPIPS. SwinIR, trained with pixel L1 loss, does the opposite — it pushes PSNR to the empirical frontier (best of all eight methods, +2 dB over the next-best non-GAN) while accepting LPIPS that is 2–3× worse than ESRGAN. The two models bracket the tradeoff curve from opposite ends.

The lesson is the report's thesis: *choose your metric based on what you care about, then choose your method based on the metric*. PSNR is the right metric if the use case rewards pixel fidelity (medical imaging, scientific data, satellite imagery for measurement) — and SwinIR is the empirical best. LPIPS is the right metric if the use case rewards perceptual quality (photography, video upscaling, entertainment) — and ESRGAN is the empirical best. No single SR method is best across both, and the tradeoff is provably hard.

### 7.2 SRCNN beats bicubic, modestly and on every metric

The most quietly satisfying row of Table 1 is SRCNN's: it beats bicubic on every metric × every set. The margins are modest — typically 0.1–0.5 dB PSNR, 0.005–0.02 SSIM, 0.01–0.04 LPIPS — but consistent. This is exactly what a 10-epoch shallow CNN trained on DIV2K should produce: enough capacity to learn that the LR-to-HR mapping is not purely a smoothing operation, not enough capacity or training to commit to sharp realistic textures the way ESRGAN does. SRCNN inhabits a tiny region of the perception–distortion plane just above bicubic — a small Pareto improvement on the classical baseline.

A meaningful follow-up experiment (out of scope here) would be to train SRCNN for the original paper's ~10⁸ iterations and check whether the gap widens. Our prior (and the literature) is that it does, but only by another ~0.5 dB — SRCNN's architecture caps its quality long before training does.

### 7.3 Which model would you actually deploy?

The answer to "which method is best" is "best at what, under what cost budget, on what kind of input." For three plausible deployment scenarios:

**Scientific / forensic imaging.** Hallucination is dangerous; only the conditional mean is honest. PSNR is the right metric. **SwinIR is now the right model** — it dominates every distortion cell in our benchmark with no GAN-style invented texture. Bicubic and SRCNN remain valid fallbacks where compute is tight. If perceptual quality is a hard requirement *and* uncertainty must be honest, prefer a model that produces an uncertainty estimate alongside the SR output — none of our methods do this; it is an open problem.

**Consumer photo / video upscaling.** Perception is the goal; pixel-exactness is irrelevant (the reference doesn't exist in deployment anyway). LPIPS is the right metric, ESRGAN is the right model — but only if the LR matches its training distribution. For phone photos and downloaded video (compressed, noisy, blurred), prefer Real-ESRGAN: its academic numbers are worse but it is the model trained for the actual deployment regime.

**Real-time pipelines (interactive / embedded).** Compute is the binding constraint. At ~2000–3000× the cost of bicubic on CPU, both ESRGAN and SwinIR are unworkable for real-time SR without a GPU; even on a GPU SwinIR's attention-heavy backbone is marginal for video framerates. For latency-bound applications the right answer is often the strongest classical kernel (lanczos here gives bicubic + ~0.2 dB at +30% latency) or a small CNN like SRCNN (~32 ms per image on a single CPU thread), not the modern SOTA.

The mismatch experiment makes this concrete: a project that benchmarks PSNR on academic LR will choose SwinIR; a project that benchmarks LPIPS on academic LR will choose ESRGAN; a project that benchmarks on realistic LR will choose Real-ESRGAN; a project under a tight latency budget will choose lanczos or SRCNN. Four valid choices, four different "best" models — every one of them defensible given its constraints, none of them universal.

### 7.4 Threats to validity

- **Small Set5.** With only 5 images, per-set means have high variance. A single image can move the mean by ~0.5 dB PSNR. We treat Set5 numbers as indicative, not statistically rigorous, and rely on BSD100 (n=100) for the more reliable patterns.
- **LPIPS is a learned metric.** AlexNet was trained on ImageNet, which biases LPIPS toward natural-photo content. On synthetic content (cartoons, line art, text) LPIPS may not correlate well with human judgement. We tested only on natural-photo benchmarks; the patterns may not generalise.
- **SRCNN under-trained.** 10 epochs on CPU is two orders of magnitude shorter than the original paper. Our SRCNN's PSNR is in the right ballpark for a short-trained model but undersells what SRCNN can do with sufficient compute. The methodological argument (perception–distortion) holds; the absolute SRCNN numbers should be treated as a lower bound for the architecture.
- **No statistical tests.** We report single-seed means, no error bars, no significance tests. The patterns we discuss (3× LPIPS gaps, +1.5 dB PSNR gaps) are well outside any plausible noise floor, but a more rigorous study would replicate with multiple seeds and report confidence intervals.
- **Single scale.** All experiments are at ×4. We expect the tradeoff to be even more pronounced at higher scales (×8, ×16) — fewer pixels of evidence per HR pixel — but did not verify this.

### 7.5 Limitations

We did not run diffusion-based SR (SR3, LDM-SR) which has become a third major regime since 2023 and likely sits at yet another point on the perception–distortion curve. SRCNN is trained on CPU only; a Colab/Hetzner re-training would tighten the numbers. The realistic degradation pipeline (`shared/degrade.py`) is a four-stage approximation, not the full BSRGAN/Real-ESRGAN high-order pipeline; the mismatch experiment is therefore directionally correct but not state-of-the-art realistic. None of these gaps undermines the central thesis — the perception–distortion tradeoff is robust to these design choices — but they would make the report stronger.

---

## 8. Conclusion and Future Work

### 8.1 What we found

Across eight SR methods × four benchmarks × three metrics × two degradation regimes, the same pattern recurs: *no single method dominates*. ESRGAN wins on perception by a wide margin (3–4× LPIPS improvement) and on distortion when the test content is amenable (Set5, Urban100), but loses on PSNR/SSIM to bicubic on Set14 and BSD100. SRCNN beats bicubic on every metric but only modestly (0.1–0.5 dB), and stays firmly on the distortion side of the curve. SwinIR — the transformer reference — sits between SRCNN and ESRGAN on the perception–distortion plane: trained with pixel loss, it wins or matches PSNR everywhere a pixel-loss model can win, while improving perception relative to SRCNN through sheer model capacity. Nearest-neighbour, the worst PSNR baseline, surprisingly wins LPIPS on two of four sets — a useful reminder that learned perceptual metrics reward different properties than human distance metrics.

The degradation-mismatch experiment makes the point sharper: Real-ESRGAN's poor academic-benchmark numbers are an artefact of training-test mismatch, not architectural weakness. Reporting models on a fixed benchmark systematically rewards models whose training degradation happens to match the benchmark.

The headline conclusion: *the "best" SR method is a function of the metric, the test distribution, and the compute budget*. There is no single ranking. PSNR/SSIM tables in SR papers are useful but incomplete; they should be read alongside a perceptual metric (LPIPS) and ideally a degradation-mismatch caveat.

### 8.2 Future work

The most valuable extensions, in rough order of impact-per-effort:

1. **Train SRCNN to convergence.** The 10-epoch CPU recipe undersells the architecture by perhaps 0.5–1 dB. A proper run on Colab/Hetzner (1–2 GPU hours) would close the gap.
2. **Diffusion-based SR (SR3, LDM-SR).** A different point on the perception–distortion curve, possibly dominating ESRGAN on perception without losing as much PSNR. Becoming the new SOTA reference.
3. **Real-world test sets (RealSR, DRealSR).** Move from synthetic realistic LR to actual camera-captured LR–HR pairs. Would change which model wins, in informative ways.
4. **Uncertainty-aware SR.** The forensic use case from §1.3 needs an SR model that flags hallucinated regions. None of our methods do this; it is an open research direction with practical importance.

The report's thesis — choose your metric, choose your method — is unlikely to change with any of these extensions. They would refine the empirical map, not redraw it.

---

## 9. References

1. **Blau, Y., Michaeli, T.** (2018). *The Perception-Distortion Tradeoff*. CVPR. — The theoretical anchor of this report. Establishes the impossibility of jointly minimising perceptual and distortion losses.
2. **Dong, C., Loy, C. C., He, K., Tang, X.** (2014). *Learning a Deep Convolutional Network for Image Super-Resolution*. ECCV. — Original SRCNN paper.
3. **Ledig, C. et al.** (2017). *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network*. CVPR. — SRGAN; first GAN-based SR.
4. **Wang, X. et al.** (2018). *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*. ECCVW. — ESRGAN; the model we benchmark.
5. **Wang, X. et al.** (2021). *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*. ICCVW. — Real-ESRGAN; the model in our mismatch experiment.
6. **Liang, J. et al.** (2021). *SwinIR: Image Restoration Using Swin Transformer*. ICCVW. — Transformer SR; mentioned for completeness, not benchmarked.
7. **Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O.** (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*. CVPR. — Defines LPIPS.
8. **Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P.** (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. TIP. — Defines SSIM.
9. **Keys, R. G.** (1981). *Cubic Convolution Interpolation for Digital Image Processing*. IEEE TASSP. — The bicubic kernel used everywhere in SR.
10. **Mittal, A., Soundararajan, R., Bovik, A. C.** (2013). *Making a "Completely Blind" Image Quality Analyzer*. IEEE SPL. — NIQE no-reference metric (mentioned, not used).
11. **Agustsson, E., Timofte, R.** (2017). *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*. CVPRW. — DIV2K dataset.
12. **Bevilacqua, M., Roumy, A., Guillemot, C., Morel, M.-L. A.** (2012). *Low-Complexity Single-Image Super-Resolution based on Nonnegative Neighbor Embedding*. BMVC. — Set5 benchmark.
13. **Zeyde, R., Elad, M., Protter, M.** (2010). *On Single Image Scale-Up Using Sparse-Representations*. International Conference on Curves and Surfaces. — Set14 benchmark.
14. **Martin, D., Fowlkes, C., Tal, D., Malik, J.** (2001). *A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics*. ICCV. — BSD source dataset for BSD100.
15. **Huang, J.-B., Singh, A., Ahuja, N.** (2015). *Single Image Super-Resolution from Transformed Self-Exemplars*. CVPR. — Urban100 benchmark.
16. **Cai, J., Zeng, H., Yong, H., Cao, Z., Zhang, L.** (2019). *Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model*. ICCV. — RealSR dataset (referenced for future work).
17. **Wang, X. et al.** (2020). *BasicSR: Open-Source Image and Video Restoration Toolbox*. GitHub. — Framework used for ESRGAN/Real-ESRGAN inference.
18. **Goodfellow, I. et al.** (2014). *Generative Adversarial Nets*. NeurIPS. — Foundational GAN paper.
19. **Simonyan, K., Zisserman, A.** (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR. — VGG, used for the perceptual loss in ESRGAN.
20. **Krizhevsky, A., Sutskever, I., Hinton, G. E.** (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. NeurIPS. — AlexNet, used as the LPIPS backbone.

---

## Appendices

### Appendix A. Per-image variance

The per-set means reported in Table 1 hide per-image variance, which is substantial. The full per-image metric tables are written to `results/per_image_*.csv` by `eval.py --per-image`; representative figures:

- On Set5 (n=5), per-image PSNR for ESRGAN ranges from 26.8 dB ("baby") to 34.1 dB ("head") — a 7.3 dB spread.
- On Urban100, the standard deviation of per-image PSNR for SRCNN is ≈2.1 dB; for ESRGAN it is ≈2.6 dB. Both methods' rankings can flip on individual images.
- LPIPS variance is qualitatively similar — Set5's ESRGAN LPIPS ranges from 0.04 to 0.12.

For the perception–distortion thesis, the per-image variance is *not* a problem: the gap between SRCNN (LPIPS ~0.4–0.7) and ESRGAN (~0.07–0.17) is many times the per-image standard deviation, so the comparison is robust to single-image noise.

### Appendix B. Reproduction commands

The pipeline reproduces from a clean checkout in five commands:

```bash
# 1. Set up Python env (recommended: Python 3.12 + venv)
pip install -r requirements.txt
python scripts/patch_basicsr.py       # torchvision-compat patch

# 2. Download data (DIV2K train+val + Set5/14/BSD100/Urban100)
bash download_data.sh                  # or: python scripts/fetch_div2k.py (Windows)

# 3. Register pretrained ESRGAN and Real-ESRGAN
python scripts/register_esrgan_pretrained.py --model esrgan
python scripts/register_esrgan_pretrained.py --model realesrgan

# 4. Train SRCNN (optional — pretrained v2 is already in repo)
python deeplearning/train.py --config deeplearning/configs/srcnn.yaml

# 5. Run full benchmark + figures
python eval.py --all                                       # → results/benchmark*.{md,csv}
python scripts/merge_benchmark.py                          # → results/benchmark_final.{md,csv}
python scripts/degradation_mismatch.py --set Set5          # → results/degradation_mismatch.{md,csv}
python scripts/profile_methods.py                          # → results/profile.{md,csv}
python scripts/make_grids.py                               # → results/grids/*.png
python scripts/make_report_figures.py                      # → report/figures/F2,F3,F5.png

# Optional: launch the demo
python app.py --host 127.0.0.1 --port 7862                 # → http://127.0.0.1:7862
```

Each script's `--help` lists its full argument set.

### Appendix C. Environment specifications

The numbers in this report were produced on:

- **OS:** Windows 11 Home (10.0.22631)
- **Python:** 3.12
- **PyTorch:** 2.12 (CPU only — no CUDA)
- **torchvision:** 0.27 (BasicSR compat patch applied)
- **BasicSR:** 1.4.2
- **lpips:** latest (AlexNet backbone weights downloaded on first call)
- **Pillow:** 10.x
- **scikit-image:** for SSIM
- **matplotlib:** 3.10 (figures)
- **Gradio:** 6.14 (demo)
- **CPU:** Intel-class consumer laptop CPU, single-thread inference for the latency measurements in §5.5.

GPU acceleration would change the latency numbers in §5.5 substantially (likely 30–100× faster for ESRGAN) but would not change any of the quality numbers — those are deterministic functions of the LR input and the model weights.

