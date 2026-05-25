"""Compose existing per-set grids into a single hero figure (F4 for the report).

Stacks one grid per benchmark set vertically. Adds a left-side label per row
naming the set + image index so the resulting figure is self-contained.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
GRID_DIR = ROOT / "results" / "grids"
OUT = ROOT / "report" / "figures" / "F4_qualitative_grid.png"

# Order: easy -> hard, smooth -> textured. Same set names as the benchmark.
ROWS = [
    ("Set5",     "Set5_003.png",     "Set5  #3"),
    ("Set14",    "Set14_005.png",    "Set14 #5"),
    ("BSD100",   "BSD100_010.png",   "BSD100 #10"),
    ("Urban100", "Urban100_020.png", "Urban100 #20"),
]

LABEL_W = 100        # left gutter for the row label
PADDING = 12         # white border around the whole figure


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Try a couple of common monospace TTFs; fall back to default bitmap.
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    rows = []
    for _set_name, fname, label in ROWS:
        img = Image.open(GRID_DIR / fname).convert("RGB")
        rows.append((img, label))

    panel_w = max(img.size[0] for img, _ in rows)
    panel_h = max(img.size[1] for img, _ in rows)
    total_w = LABEL_W + panel_w + PADDING * 2
    total_h = panel_h * len(rows) + PADDING * (len(rows) + 1)

    canvas = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(18)

    y = PADDING
    for img, label in rows:
        canvas.paste(img, (LABEL_W, y))
        # Vertically centre the label in the row
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            label_h = bbox[3] - bbox[1]
        except AttributeError:
            label_h = font.size if hasattr(font, "size") else 18
        draw.text((PADDING, y + (panel_h - label_h) // 2 - 2),
                  label, fill=(0, 0, 0), font=font)
        y += panel_h + PADDING

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, optimize=True)
    print(f"[ok] {OUT.relative_to(ROOT)}  ({canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()
