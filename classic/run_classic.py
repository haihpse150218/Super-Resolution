"""CLI: apply a classical upscaling method to images, optionally compute
metrics if HR ground-truth is provided.

Examples:
    # Upscale one image and save the result
    python -m classic.run_classic --method bicubic --input lowres.png \
        --out results/lowres_bicubic_x4.png --scale 4

    # Upscale a whole folder
    python -m classic.run_classic --method lanczos --input data/test/Set5/LR_bicubic/X4 \
        --out results/Set5_lanczos --scale 4

    # Evaluate against HR (PSNR/SSIM/LPIPS)
    python -m classic.run_classic --method bicubic --input data/test/Set5/LR_bicubic/X4 \
        --hr data/test/Set5/HR --scale 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from classic import bicubic as _bicubic
from classic import interp as _interp
from shared import metrics as _metrics


def _upscale(method: str, lr: Image.Image, scale: int) -> Image.Image:
    if method == "bicubic":
        return _bicubic.upscale(lr, scale=scale)
    return _interp.upscale(lr, scale=scale, method=method)


_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _iter_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir()
                      if p.is_file() and p.suffix.lower() in _IMG_EXT)
    raise FileNotFoundError(input_path)


def _match_hr(lr_name: str, hr_dir: Path, scale: int) -> Path | None:
    """Mirror of shared.datasets pairing — for ad-hoc folders passed via CLI."""
    stem = Path(lr_name).stem
    if stem.endswith(f"x{scale}"):
        stem = stem[: -len(f"x{scale}")]
    for ext in _IMG_EXT:
        cand = hr_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Classical SR (no training)")
    ap.add_argument("--method", default="bicubic",
                    choices=("bicubic", "lanczos", "bilinear", "nearest"))
    ap.add_argument("--input", required=True, help="LR image or folder")
    ap.add_argument("--out", default=None, help="output image or folder")
    ap.add_argument("--hr", default=None, help="HR folder (for metrics)")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--no-lpips", action="store_true", help="skip LPIPS (faster)")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    files = _iter_inputs(inp)
    if not files:
        print(f"no images found in {inp}")
        return 1

    out_dir: Path | None = None
    out_file: Path | None = None
    if args.out:
        op = Path(args.out)
        if len(files) > 1 or op.suffix == "" or inp.is_dir():
            out_dir = op
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_file = op
            out_file.parent.mkdir(parents=True, exist_ok=True)

    hr_dir = Path(args.hr) if args.hr else None
    metric_names = ("psnr", "ssim") if args.no_lpips else ("psnr", "ssim", "lpips")
    pairs_for_metrics: list[tuple] = []

    for lr_path in files:
        lr = Image.open(lr_path).convert("RGB")
        sr = _upscale(args.method, lr, args.scale)

        if out_file is not None:
            sr.save(out_file)
            saved = out_file
        elif out_dir is not None:
            saved = out_dir / f"{lr_path.stem}_{args.method}_x{args.scale}.png"
            sr.save(saved)
        else:
            saved = None  # eval-only

        if hr_dir is not None:
            hr_path = _match_hr(lr_path.name, hr_dir, args.scale)
            if hr_path is None:
                print(f"  ! no HR match for {lr_path.name}")
            else:
                pairs_for_metrics.append((sr, Image.open(hr_path).convert("RGB")))

        print(f"  {lr_path.name} -> "
              f"{'(no save)' if saved is None else saved.name}")

    if pairs_for_metrics:
        print(f"\n[{args.method} x{args.scale}] over {len(pairs_for_metrics)} pairs:")
        results = _metrics.evaluate_pairs(pairs_for_metrics, scale=args.scale,
                                          metrics=metric_names)
        for k, v in results.items():
            if k == "n":
                continue
            print(f"  {k.upper():<6} {v:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
