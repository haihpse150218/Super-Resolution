"""Degradation-mismatch experiment (Tier 2, CLAUDE.md).

The thesis: an SR model is only as good as the LR-HR distribution it was
trained on. If we test models on a degradation they were NOT trained on, they
break — sometimes catastrophically.

We have two pretrained models with different training degradations:

    esrgan@v1        trained on bicubic-LR DIV2K (the academic standard)
    realesrgan@v1    trained on synthetic real-world LR (blur + noise + JPEG +
                     bicubic_down, randomized)

We test each on two synthetically-generated LR sets (from the same HR ground
truth so the comparison is fair):

    academic_bicubic   X = bicubic_down(HR)
    realworld          X = jpeg(noise(bicubic_down(blur(HR))))

Expected pattern:

    | model        | on academic_bicubic | on realworld |
    | ------------ | ------------------- | ------------ |
    | esrgan       | best (training match) | crashes (mismatch) |
    | realesrgan   | worse (mismatch)      | best (training match) |

Outputs:
    results/degradation_mismatch.{md,csv}    full metric table
    results/grids/mismatch_<set>_<idx>.png   side-by-side panels

Usage:
    python scripts/degradation_mismatch.py
    python scripts/degradation_mismatch.py --set Set14 --limit 5
    python scripts/degradation_mismatch.py --methods bicubic esrgan realesrgan \
        --degradations academic_bicubic realworld
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from classic import bicubic as _bicubic                    # noqa: E402
from classic import interp as _interp                      # noqa: E402
from deeplearning import registry                          # noqa: E402
from shared import degrade as _degrade                     # noqa: E402
from shared import metrics as _metrics                     # noqa: E402
from shared.datasets import get_split                      # noqa: E402
from shared.viz import save_comparison_grid                # noqa: E402

DEFAULT_DEGRADATIONS = ("academic_bicubic", "realworld")
DEFAULT_METHODS = ("bicubic", "esrgan", "realesrgan")


def _parse_spec(spec: str) -> tuple[str, str | None]:
    if "@" in spec:
        name, version = spec.split("@", 1)
        return name, version
    return spec, None


def _build_method(spec: str, device: torch.device):
    name, version = _parse_spec(spec)
    if name in ("bicubic", "bilinear", "lanczos", "nearest"):
        if name == "bicubic":
            return spec, lambda lr: _bicubic.upscale(lr, scale=4)
        return spec, lambda lr, m=name: _interp.upscale(lr, scale=4, method=m)
    if name in ("esrgan", "realesrgan", "srcnn"):
        from deeplearning.infer import load_model, infer_image
        net, _cfg = load_model(name, version=version, device=device)
        resolved = registry.resolve(name, version).name
        label = f"{name}@{resolved}"
        return label, lambda lr, n=net, d=device: infer_image(n, lr, d)
    raise ValueError(f"unknown method '{spec}'")


def _apply_degradation(hr_pil: Image.Image, name: str, seed: int) -> Image.Image:
    if name == "academic_bicubic":
        return _degrade.academic_bicubic(hr_pil, scale=4)
    if name == "realworld":
        return _degrade.realworld(hr_pil, scale=4, seed=seed)
    raise ValueError(f"unknown degradation '{name}'")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Degradation-mismatch experiment")
    ap.add_argument("--set", default="Set5", help="HR ground-truth source")
    ap.add_argument("--limit", type=int, default=None,
                    help="number of HR images to use (default: all)")
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    ap.add_argument("--degradations", nargs="+", default=list(DEFAULT_DEGRADATIONS))
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed for the realworld degradation (noise + JPEG)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--out-prefix", default="degradation_mismatch")
    ap.add_argument("--make-grids", action="store_true", default=True)
    ap.add_argument("--no-grids", dest="make_grids", action="store_false")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[mismatch] device={device}  set={args.set}  limit={args.limit}")
    print(f"[mismatch] methods={args.methods}  degradations={args.degradations}")

    ds = get_split("test", name=args.set, scale=4)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    print(f"[mismatch] using {n} HR images from {args.set}")

    methods = [_build_method(s, device) for s in args.methods]

    # results[degradation][method_label] -> {metric: avg}
    sums: dict[str, dict[str, dict[str, float]]] = {
        d: {label: {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0} for label, _ in methods}
        for d in args.degradations
    }
    count = {d: 0 for d in args.degradations}

    grid_dir = REPO_ROOT / args.out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for i in range(n):
        item = ds[i]
        hr_pil = Image.fromarray(
            (item["hr"].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0)
            .round().astype("uint8")
        )

        # For each degradation, generate LR fresh from the HR (consistent comparison).
        for d in args.degradations:
            lr_pil = _apply_degradation(hr_pil, d, seed=args.seed + i)

            panels = []
            for label, fn in methods:
                sr_pil = fn(lr_pil)
                p = _metrics.psnr(sr_pil, hr_pil)
                s = _metrics.ssim(sr_pil, hr_pil)
                l = _metrics.lpips_dist(sr_pil, hr_pil, device=device)
                sums[d][label]["psnr"] += p
                sums[d][label]["ssim"] += s
                sums[d][label]["lpips"] += l
                panels.append({"name": f"{label}\nPSNR={p:.1f} LPIPS={l:.2f}",
                               "img": sr_pil})

            count[d] += 1

            # Save grid for the first 2 images in each degradation (visual evidence)
            if args.make_grids and i < 2:
                out = grid_dir / f"mismatch_{args.set}_{i+1:03d}_{d}.png"
                save_comparison_grid(
                    out, panels, hr=hr_pil, tile_size=256,
                )
                print(f"  [grid] -> {out.name}")

        if (i + 1) % 5 == 0 or i + 1 == n:
            print(f"  ... {i + 1}/{n}  ({time.time() - t0:.0f}s)")

    # Average + render
    rows = []
    for d in args.degradations:
        for label, _ in methods:
            row = {"degradation": d, "method": label}
            for m in ("psnr", "ssim", "lpips"):
                row[m] = sums[d][label][m] / max(count[d], 1)
            rows.append(row)

    # Pretty table
    header = ["degradation", "method", "PSNR", "SSIM", "LPIPS"]
    print()
    print("=" * 70)
    print("DEGRADATION-MISMATCH RESULTS")
    print("=" * 70)
    line = "  ".join(h.ljust(18) for h in header)
    print(line); print("-" * len(line))
    for r in rows:
        cells = [r["degradation"], r["method"],
                 f"{r['psnr']:.2f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}"]
        print("  ".join(c.ljust(18) for c in cells))

    # Write csv + md
    out_dir = REPO_ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.out_prefix}.csv"
    md_path = out_dir / f"{args.out_prefix}.md"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow([r["degradation"], r["method"],
                        f"{r['psnr']:.2f}", f"{r['ssim']:.4f}", f"{r['lpips']:.4f}"])

    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        md.append("| " + " | ".join([r["degradation"], r["method"],
                                     f"{r['psnr']:.2f}", f"{r['ssim']:.4f}",
                                     f"{r['lpips']:.4f}"]) + " |")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[mismatch] wrote {csv_path}  +  {md_path}  ({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
