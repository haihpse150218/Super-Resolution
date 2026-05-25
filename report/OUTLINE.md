# Report outline — Image Super-Resolution for Low-Quality Images

**Target:** ~35 pages, English, Markdown (this is the source; PDF rendered later).
**Thesis:** The "best" SR method depends on what you measure. PSNR/SSIM and perceptual quality (LPIPS) pull in opposite directions (Blau & Michaeli 2018), so a single ranking is misleading. Demonstrated empirically across 7 methods × 4 benchmarks × 3 metrics, plus a degradation-mismatch experiment.

| # | Section | Pages |
|---|---|---|
| 1 | Title / Abstract / TOC | 2 |
| 2 | Introduction | 2 |
| 3 | Background & Related Work | 5 |
| 4 | Methodology | 5 |
| 5 | Implementation | 4 |
| 6 | Experimental Results | 6 |
| 7 | Degradation-Mismatch Experiment | 2 |
| 8 | Discussion | 5 |
| 9 | Conclusion & Future Work | 1.5 |
| 10 | References | 2 |
| A–C | Appendices | 1.5 |
| | **Total** | **~36** |

---

## §1 — Title / Abstract / TOC (2 pp)
Course/topic ID (FPT MSc — Topic #2), title, author, date. 200-word abstract spotlighting the perception-distortion thesis and the three-point evidence chain: (a) ESRGAN's LPIPS is 3–4× better than SRCNN but worse PSNR on Set14/BSD100; (b) SRCNN beats bicubic on every metric × every set; (c) Real-ESRGAN's PSNR collapses on academic-LR test sets — the degradation-mismatch signature.

## §2 — Introduction (2 pp)
- Problem statement: SISR x4, recover HR from LR.
- Motivation: legacy media restoration, surveillance, scientific imaging, medical.
- Why it's hard: ill-posed inverse problem; infinite valid HR reconstructions for any LR.
- Central claim: the choice of method depends on the loss you optimize, which depends on what "good" means in your use case.
- Contributions list (5 methods compared, perception-distortion frame, degradation-mismatch experiment, latency analysis, reproducible pipeline with versioned models).

## §3 — Background & Related Work (5 pp)
- §3.1 SISR formal setup: `Y = HR, X = D(Y) + n` where `D` is the degradation operator. Bicubic-academic vs realistic `D`.
- §3.2 Classical interpolation: math behind nearest, bilinear, bicubic (Keys 1981), Lanczos. What each kernel actually computes and why bicubic is the de-facto baseline.
- §3.3 Learning-based SR: SRCNN (Dong 2014), VDSR/EDSR (skim), SRGAN/ESRGAN (Wang 2018), Real-ESRGAN (Wang 2021), SwinIR (Liang 2021 — mention).
- §3.4 The perception-distortion tradeoff (Blau & Michaeli 2018) — formal statement: optimizing distortion (low MSE) and perception (close to natural-image manifold) is provably impossible to do simultaneously past a certain point. This is the theoretical anchor of the whole report.

## §4 — Methodology (5 pp)
- §4.1 Degradation pipelines: `academic_bicubic` vs `realworld` (downsample + blur + noise + JPEG).
- §4.2 Datasets and the train/val/test discipline: DIV2K train → fit (800), DIV2K valid → select (100), Set5/14/BSD100/Urban100 → **test-only** (5/14/100/100). Explicit "why no leak" subsection.
- §4.3 Metrics & conventions: Y-channel YCbCr BT.601, border shave = scale, LPIPS AlexNet @ [-1,1] RGB. Show formulas, show the constants in `shared/metrics.py`.
- §4.4 Evaluation protocol: per-set mean over images, qualitative crops, paired comparisons.

## §5 — Implementation (4 pp)
- §5.1 Pipeline architecture: `classic/` vs `deeplearning/` vs `shared/`. File-tree diagram. Why the hard split matters for fair comparison.
- §5.2 Model versioning rule: every training run → new immutable `vN`. `registry.json` as single source of truth. Resolution order (explicit → latest → newest-on-disk). Sample registry block. This is unusually rigorous for a student project — worth highlighting.
- §5.3 SRCNN training recipe: DIV2K train, l2 loss, Adam, cosine schedule, 10 epochs CPU (acknowledging the paper trains for ~10^8 iterations).
- §5.4 Pretrained checkpoint registration: ESRGAN legacy-key remap (pre-BasicSR → BasicSR), Real-ESRGAN reuses same RRDBNet architecture.

## §6 — Experimental Results (6 pp)
- §6.1 Quantitative benchmark — full 7-method × 4-set × 3-metric table (the one in `results/benchmark_final.md`).
- §6.2 Per-set commentary: Set5 is the friendliest, Urban100 the hardest. Why (image content, structure).
- §6.3 **Perception-distortion scatter** — every (method, set) as a point on PSNR×LPIPS plane. The headline figure of the report.
- §6.4 Qualitative comparison: 3–4 representative HR crops across all methods.
- §6.5 Latency & parameters: bicubic 0.5 ms vs ESRGAN 836 ms (~1700×) on 64×64 LR. Cost-vs-quality plot.

## §7 — Degradation-Mismatch Experiment (2 pp)
*Promoted from §6.5 to its own section.*
- §7.1 Setup: generate LR via both `academic_bicubic` and `realworld`, score every model on both.
- §7.2 Result: Real-ESRGAN is worst-by-PSNR on academic-LR but best-by-perceptual on real-LR. Models inherit the degradation they were trained on.
- §7.3 Implication: the published "ESRGAN beats Real-ESRGAN" comparison on standard benchmarks is comparing models on a degradation Real-ESRGAN wasn't built for — academic comparisons systematically penalize real-world-robust methods.

## §8 — Discussion (5 pp)
- §8.1 Why bicubic > ESRGAN on Set14/BSD100 PSNR isn't a bug — perception-distortion in one paragraph.
- §8.2 SRCNN's modest gains: regression-to-mean and what that means for downstream applications.
- §8.3 Which model would you actually deploy? Depends on the question — diagnostic vs entertainment vs forensic.
- §8.4 Threats to validity: small Set5 (n=5), LPIPS is itself a learned metric (AlexNet bias), our 10-epoch SRCNN doesn't match the paper, no statistical tests, single random seed.
- §8.5 Limitations: x4 only, no SwinIR/diffusion baseline, CPU-only training for SRCNN.

## §9 — Conclusion & Future Work (1.5 pp)
- Restate the thesis: choose your metric, choose your method.
- Summarize evidence (one paragraph per top-line finding).
- Extensions: SwinIR transformer SR, diffusion-based SR (LDM/SR3), perceptual+distortion-balanced losses (LDL, PD-balanced GAN), text-conditioned SR.

## §10 — References (2 pp)
~15–20 BibTeX-style references in markdown footnote form:
- Dong et al. 2014 (SRCNN)
- Ledig et al. 2017 (SRGAN)
- Wang et al. 2018 (ESRGAN)
- Wang et al. 2021 (Real-ESRGAN)
- Liang et al. 2021 (SwinIR)
- Blau & Michaeli 2018 (perception-distortion)
- Zhang et al. 2018 (LPIPS)
- Wang et al. 2004 (SSIM)
- Keys 1981 (cubic interp)
- Mittal et al. 2013 (NIQE)
- DIV2K dataset (Agustsson & Timofte 2017)
- Set5/14/BSD100/Urban100 dataset papers
- BasicSR framework

## Appendices (1.5 pp)
- **A.** Per-image metric tables (one row per test image, for variance visibility).
- **B.** Reproduction command list (downloads → train → eval → grids → app).
- **C.** Hardware/env specs (Windows 11, Python 3.12, torch 2.12, CPU only).

---

## Figures to generate (tracked in task #7)

1. **F1** — Pipeline architecture diagram (classic vs deeplearning vs shared).
2. **F2** — Perception-distortion scatter (PSNR vs LPIPS, all methods × all sets). **Headline.**
3. **F3** — Latency vs LPIPS scatter (cost-vs-quality).
4. **F4** — Qualitative comparison grid (already exist in `results/qualitative_*`).
5. **F5** — Degradation-mismatch table-as-figure (rows: methods, cols: test degradation).

## Code references to keep in mind
Reference these inline using `file_path:line` format throughout:
- `shared/metrics.py:64` — `rgb_to_y` BT.601
- `shared/metrics.py:122` — `psnr` with border shave
- `shared/degrade.py` — degradation pipelines
- `deeplearning/registry.py:97` — `new_run` (versioning logic)
- `deeplearning/train.py:215` — main training loop
- `deeplearning/models/esrgan.py::_convert_legacy_xinntao_keys` — legacy key remap
