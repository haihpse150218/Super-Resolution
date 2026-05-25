"""Degradation pipelines: HR -> LR.

Two regimes the report compares:

  academic_bicubic(HR)         X = bicubic_down(HR)
  realworld(HR)                X = jpeg(noise(bicubic_down(blur(HR))))

Both are deterministic given a seed. The same pipeline MUST be used across
classic/, SRCNN, and ESRGAN — otherwise the comparison is invalid (CLAUDE.md
pitfall #5).

LR generated here matches DIV2K's official LR_bicubic protocol closely enough
for training, but for FINAL benchmark numbers prefer the bundled LR files
that ship with the test sets (Set5/14/BSD100/Urban100) — those are what
published PSNR/SSIM tables were computed against.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


# -- helpers ------------------------------------------------------------------

def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return Image.fromarray(img)
    raise TypeError(f"Unsupported image type: {type(img)}")


def _round_to_multiple(hr: Image.Image, scale: int) -> Image.Image:
    """Crop HR so its dims are multiples of scale — required for exact x4 LR."""
    w, h = hr.size
    w2, h2 = (w // scale) * scale, (h // scale) * scale
    if (w2, h2) == (w, h):
        return hr
    return hr.crop((0, 0, w2, h2))


# -- public API ---------------------------------------------------------------

def academic_bicubic(hr, scale: int = 4) -> Image.Image:
    """Standard SR benchmark degradation: pure bicubic downsample.

    Matches DIV2K_*_LR_bicubic_X{scale} files generated with MATLAB imresize,
    which PIL.Image.BICUBIC approximates closely (sub-0.1 dB difference for
    most images — fine for training, use the official LR for final eval).
    """
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    hr = _round_to_multiple(_to_pil(hr), scale)
    w, h = hr.size
    return hr.resize((w // scale, h // scale), Image.BICUBIC)


@dataclass
class RealWorldDegrader:
    """Tier-2 realistic degradation: blur -> bicubic_down -> noise -> JPEG.

    Used to show the degradation-mismatch failure: a model trained on
    academic_bicubic catastrophically fails on real_world(HR). The default
    parameters are intentionally moderate — strong enough to break
    bicubic-trained SR, light enough to remain visually plausible.
    """
    scale: int = 4
    blur_sigma: float = 1.5     # Gaussian blur applied to HR before downsample
    noise_sigma: float = 5.0    # Gaussian noise std on [0,255] LR
    jpeg_quality: int = 70      # JPEG compression quality [1, 95]
    seed: int | None = None

    def __call__(self, hr) -> Image.Image:
        rng = np.random.default_rng(self.seed)
        hr = _round_to_multiple(_to_pil(hr), self.scale)

        if self.blur_sigma > 0:
            hr = hr.filter(ImageFilter.GaussianBlur(radius=self.blur_sigma))

        w, h = hr.size
        lr = hr.resize((w // self.scale, h // self.scale), Image.BICUBIC)

        if self.noise_sigma > 0:
            arr = np.asarray(lr, dtype=np.float32)
            arr += rng.normal(0.0, self.noise_sigma, size=arr.shape).astype(np.float32)
            lr = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        if 0 < self.jpeg_quality < 100:
            buf = io.BytesIO()
            lr.save(buf, format="JPEG", quality=self.jpeg_quality)
            buf.seek(0)
            lr = Image.open(buf).convert("RGB")

        return lr


def realworld(hr, scale: int = 4, seed: int | None = None) -> Image.Image:
    """Convenience wrapper around RealWorldDegrader with default params."""
    return RealWorldDegrader(scale=scale, seed=seed)(hr)


# Registry of named pipelines, so configs can reference them by string.
PIPELINES = {
    "bicubic": academic_bicubic,
    "realworld": realworld,
}


def get_pipeline(name: str):
    if name not in PIPELINES:
        raise KeyError(f"unknown degradation '{name}'; options: {list(PIPELINES)}")
    return PIPELINES[name]
