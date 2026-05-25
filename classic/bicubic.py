"""Bicubic interpolation baseline — the floor every SR method must beat."""
from __future__ import annotations

from PIL import Image


def upscale(lr: Image.Image, scale: int = 4) -> Image.Image:
    """LR -> SR by bicubic (cubic convolution over 16 neighbours).

    PIL.Image.BICUBIC is close to MATLAB's imresize 'bicubic' kernel; the
    difference vs DIV2K's official LR generation is <0.1 dB on most images
    and is consistent across all methods we compare here.
    """
    lr = lr.convert("RGB")
    w, h = lr.size
    return lr.resize((w * scale, h * scale), Image.BICUBIC)
