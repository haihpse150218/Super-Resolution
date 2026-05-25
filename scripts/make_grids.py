"""Produce qualitative comparison grids for the report.

For each (test_set, image_index) tuple, run every method on the LR and
write a horizontal grid: bicubic | lanczos | (srcnn) | (esrgan) | HR.
The grid lives in results/grids/<set>_<idx>.png.

This is the "show, don't tell" companion to results/benchmark.md — paste
one or two of these into the report alongside the metric table to make
the perception-distortion tradeoff visceral.

Usage:
    # Auto-pick 1 representative image per set, all available methods:
    python scripts/make_grids.py

    # Custom picks (set:index, comma-separated). idx is 1-based for human ease.
    python scripts/make_grids.py --picks Set5:1 Set14:3 Urban100:10

    # Zoom into a region (useful for showing texture differences):
    python scripts/make_grids.py --picks Urban100:10 --crop 200,200,200,200

    # Subset of methods:
    python scripts/make_grids.py --methods bicubic esrgan

DL methods resolve to registry 'latest' unless pinned like esrgan@v1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from classic import bicubic as _bicubic                    # noqa: E402
from classic import interp as _interp                      # noqa: E402
from deeplearning import registry                          # noqa: E402
from shared.datasets import get_split                      # noqa: E402
from shared.viz import save_comparison_grid                # noqa: E402

DL_MODELS = ("srcnn", "swinir", "esrgan", "realesrgan")
CLASSIC_METHODS = ("bicubic", "bilinear", "lanczos", "nearest")


def _parse_spec(spec: str) -> tuple[str, str | None]:
    if "@" in spec:
        name, version = spec.split("@", 1)
        return name, version
    return spec, None


def _build_method(spec: str, device: torch.device):
    name, version = _parse_spec(spec)
    if name in CLASSIC_METHODS:
        if name == "bicubic":
            return ("bicubic", lambda lr: _bicubic.upscale(lr, scale=4))
        return (name, lambda lr, m=name: _interp.upscale(lr, scale=4, method=m))
    if name in DL_MODELS:
        from deeplearning.infer import load_model, infer_image
        net, _cfg = load_model(name, version=version, device=device)
        resolved = registry.resolve(name, version).name
        label = f"{name}@{resolved}"
        return (label, lambda lr, n=net, d=device: infer_image(n, lr, d))
    raise ValueError(f"unknown method '{spec}'")


def _available_methods(device) -> list[str]:
    """Pick the most useful default lineup: bicubic + lanczos + any DL latest."""
    methods = ["bicubic", "lanczos"]
    reg = registry.list_models()
    for m in DL_MODELS:
        if m in reg and reg[m].get("latest"):
            methods.append(m)
    return methods


def _parse_pick(pick: str) -> tuple[str, int]:
    if ":" not in pick:
        raise ValueError(f"--picks expects 'Set:idx' (got {pick!r})")
    s, i = pick.split(":", 1)
    return s, int(i) - 1                              # 1-based -> 0-based


def _auto_picks() -> list[tuple[str, int]]:
    """One representative image per set. Choices skew toward textured / repetitive
    content where the bicubic-vs-ESRGAN gap is most visible."""
    return [
        ("Set5", 2),       # butterfly (high-freq pattern)
        ("Set14", 4),      # zebra / pepper class
        ("BSD100", 9),     # natural texture
        ("Urban100", 19),  # building / window patterns — classic ESRGAN showcase
    ]


def _parse_crop(s: str | None) -> tuple[int, int, int, int] | None:
    if s is None:
        return None
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--crop expects x,y,w,h (got {s!r})")
    return tuple(parts)                                # type: ignore[return-value]


def _to_pil(t) -> Image.Image:
    import numpy as np
    if isinstance(t, Image.Image):
        return t
    arr = t.clamp(0, 1).permute(1, 2, 0).numpy() if hasattr(t, "permute") else t
    return Image.fromarray((arr * 255.0).round().astype("uint8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qualitative comparison grids")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="method specs (default: bicubic lanczos + any DL latest)")
    ap.add_argument("--picks", nargs="+", default=None,
                    help="Set:idx pairs (1-based). Default = auto.")
    ap.add_argument("--crop", default=None,
                    help="x,y,w,h crop applied to every panel (in HR space)")
    ap.add_argument("--tile-size", type=int, default=None,
                    help="resize each panel to this square size (default = native)")
    ap.add_argument("--out-dir", default="results/grids")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    method_specs = args.methods or _available_methods(device)
    print(f"[grids] device={device}  methods={method_specs}")

    methods = [_build_method(s, device=device) for s in method_specs]
    picks = ([_parse_pick(p) for p in args.picks] if args.picks else _auto_picks())
    crop = _parse_crop(args.crop)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for set_name, idx in picks:
        try:
            ds = get_split("test", name=set_name, scale=4)
        except FileNotFoundError as e:
            print(f"  skip {set_name}: {e}")
            continue
        if idx < 0 or idx >= len(ds):
            print(f"  skip {set_name}:{idx + 1}: out of range (set has {len(ds)} imgs)")
            continue
        item = ds[idx]
        lr_pil = _to_pil(item["lr"])
        hr_pil = _to_pil(item["hr"])
        panels = []
        for label, fn in methods:
            sr = fn(lr_pil)
            panels.append({"name": label, "img": sr})
        out_path = out_dir / f"{set_name}_{idx + 1:03d}.png"
        save_comparison_grid(
            out_path, panels, hr=hr_pil, crop=crop, tile_size=args.tile_size,
        )
        print(f"  wrote {out_path}  ({set_name}[{idx + 1}], {len(panels) + 1} panels)")
    print(f"[grids] done -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
