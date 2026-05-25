"""Other classical interpolation baselines (cheap to add, useful as a
sanity sweep before bringing in any DL method).

nearest / bilinear / bicubic / lanczos — PIL's built-in resamplers.
"""
from __future__ import annotations

from PIL import Image


_RESAMPLERS = {
    "nearest":  Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic":  Image.BICUBIC,
    "lanczos":  Image.LANCZOS,
}


def upscale(lr: Image.Image, scale: int = 4, method: str = "bicubic") -> Image.Image:
    if method not in _RESAMPLERS:
        raise KeyError(f"unknown method '{method}'; options: {list(_RESAMPLERS)}")
    lr = lr.convert("RGB")
    w, h = lr.size
    return lr.resize((w * scale, h * scale), _RESAMPLERS[method])


def list_methods() -> list[str]:
    return list(_RESAMPLERS)
