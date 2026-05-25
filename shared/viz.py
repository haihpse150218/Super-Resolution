"""Qualitative comparison grids for the report.

make_comparison_grid([{"name": "bicubic", "img": pil1}, {"name": "SRCNN", ...}],
                     hr=hr_pil, crop=(x, y, w, h)) -> PIL image

The grid is what visually sells the perception-distortion story: SRCNN looks
soft, ESRGAN looks sharp, PSNR/SSIM tell the opposite story — put them next
to each other and the tradeoff is undeniable.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _ensure_rgb(img) -> Image.Image:
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        img = Image.fromarray(img)
    return img.convert("RGB")


def _font(size: int = 18) -> ImageFont.ImageFont:
    """Best-effort font lookup; falls back to PIL default if no TrueType."""
    for path in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _crop(img: Image.Image, crop: tuple[int, int, int, int] | None) -> Image.Image:
    if crop is None:
        return img
    x, y, w, h = crop
    return img.crop((x, y, x + w, y + h))


def make_comparison_grid(panels: Sequence[dict], *,
                         hr: Image.Image | None = None,
                         crop: tuple[int, int, int, int] | None = None,
                         tile_size: int | None = None,
                         pad: int = 6,
                         label_h: int = 28,
                         bg: tuple[int, int, int] = (245, 245, 245),
                         fg: tuple[int, int, int] = (15, 15, 15)) -> Image.Image:
    """Compose a horizontal strip of labeled panels.

    panels: list of {"name": str, "img": PIL or array}.
    hr: optional ground-truth image appended at the end labeled "HR".
    crop: (x, y, w, h) — apply to each panel BEFORE resizing. Useful for
          zooming into a region where the model differences are obvious.
    tile_size: if set, all panels are resized to (tile_size, tile_size) for
          uniform tiles. If None, uses the first panel's size.
    """
    items: list[tuple[str, Image.Image]] = []
    for p in panels:
        items.append((p["name"], _crop(_ensure_rgb(p["img"]), crop)))
    if hr is not None:
        items.append(("HR", _crop(_ensure_rgb(hr), crop)))
    if not items:
        raise ValueError("no panels to render")

    # Uniform tile size
    if tile_size is None:
        tile_w, tile_h = items[0][1].size
    else:
        tile_w = tile_h = tile_size
    items = [(name, im.resize((tile_w, tile_h), Image.BICUBIC)) for name, im in items]

    n = len(items)
    grid_w = n * tile_w + (n + 1) * pad
    grid_h = tile_h + label_h + 2 * pad
    grid = Image.new("RGB", (grid_w, grid_h), bg)
    draw = ImageDraw.Draw(grid)
    font = _font(max(14, label_h - 12))

    for i, (name, im) in enumerate(items):
        x = pad + i * (tile_w + pad)
        grid.paste(im, (x, pad + label_h))
        # Centred label
        try:
            tb = draw.textbbox((0, 0), name, font=font)
            tw = tb[2] - tb[0]
        except AttributeError:                      # PIL < 9
            tw, _ = draw.textsize(name, font=font)  # type: ignore[attr-defined]
        draw.text((x + (tile_w - tw) // 2, pad + (label_h - font.size) // 2),
                  name, fill=fg, font=font)
    return grid


def save_comparison_grid(out_path, panels, **kwargs) -> None:
    grid = make_comparison_grid(panels, **kwargs)
    grid.save(out_path)
