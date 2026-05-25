"""SR metrics — Y-channel + border shave + LPIPS.

Conventions (CLAUDE.md "Metrics — don't skip"):

  * PSNR and SSIM are computed on the Y channel of YCbCr (BT.601), not RGB.
  * Borders of `scale` pixels are shaved off both SR and HR before measuring.
  * Both images are uint8 in [0, 255] when scoring (we go through float
    arithmetic but the published numbers assume 8-bit quantisation).
  * LPIPS uses the `lpips` package (AlexNet backbone by default), inputs
    normalised to [-1, 1] RGB tensors.

Get these wrong (RGB instead of Y, no shave, float vs uint8) and your numbers
won't match anything published — the comparison vs SRCNN/ESRGAN/etc papers
breaks. So everything funnels through `_prep_pair` below.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

# lpips is heavy; defer import until first call so eval scripts that only
# need PSNR/SSIM don't pay the AlexNet load cost.
_lpips_net = None


# -- conversions --------------------------------------------------------------

def _as_uint8_rgb(img) -> np.ndarray:
    """Accept torch tensor (CHW or NCHW, [0,1] or [0,255]), numpy array, or
    PIL Image. Return HWC uint8 RGB ndarray (single image only)."""
    if isinstance(img, torch.Tensor):
        if img.ndim == 4:
            if img.shape[0] != 1:
                raise ValueError("Batched tensors not supported here — pass one image at a time.")
            img = img[0]
        if img.ndim != 3:
            raise ValueError(f"Expected CHW or HWC tensor, got shape {tuple(img.shape)}")
        # Detect CHW vs HWC by channel count
        if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
            img = img.permute(1, 2, 0)
        arr = img.detach().cpu().numpy()
    else:
        # PIL Image path
        if hasattr(img, "mode"):
            img = np.asarray(img.convert("RGB"))
        arr = np.asarray(img)

    if arr.ndim == 2:                     # grayscale -> 3ch
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:              # drop alpha
        arr = arr[..., :3]

    if arr.dtype != np.uint8:
        # Heuristic: if max <= 1.5, treat as [0,1] float
        scale = 255.0 if arr.max() <= 1.5 else 1.0
        arr = np.clip(arr * scale, 0, 255).round().astype(np.uint8)
    return arr


def rgb_to_y(rgb_u8: np.ndarray) -> np.ndarray:
    """BT.601 RGB[0,255] uint8 -> Y[16,235] float64.

    Matches MATLAB rgb2ycbcr / BasicSR convention used by published SR
    PSNR/SSIM tables. Do NOT replace with scikit-image's rgb2ycbcr —
    it uses ITU BT.601 with full-range scaling and gives slightly
    different numbers.
    """
    if rgb_u8.dtype != np.uint8:
        raise TypeError("rgb_to_y expects uint8 input")
    r = rgb_u8[..., 0].astype(np.float64)
    g = rgb_u8[..., 1].astype(np.float64)
    b = rgb_u8[..., 2].astype(np.float64)
    y = (r * 65.738 + g * 129.057 + b * 25.064) / 256.0 + 16.0
    return y  # in [16, 235]


def _shave(arr: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return arr
    if arr.ndim == 2:
        return arr[border:-border, border:-border]
    return arr[border:-border, border:-border, ...]


def _prep_pair(sr, hr, scale: int) -> tuple[np.ndarray, np.ndarray]:
    """Common preprocessing: -> uint8 RGB -> Y channel -> shave `scale` px.

    Returns (sr_y, hr_y) as float64 arrays in [16, 235], same HxW.

    If SR and HR shapes differ by up to (scale-1) pixels per axis, both are
    cropped to the common top-left rectangle. This is the standard BasicSR
    behaviour: many benchmark HR images have dims not divisible by `scale`,
    and the LR was generated from floor(HR/scale)*scale, so SR (= scale*LR)
    ends up slightly smaller than the on-disk HR. Larger mismatches are a
    real bug and still raise.
    """
    sr_u8 = _as_uint8_rgb(sr)
    hr_u8 = _as_uint8_rgb(hr)
    if sr_u8.shape != hr_u8.shape:
        h = min(sr_u8.shape[0], hr_u8.shape[0])
        w = min(sr_u8.shape[1], hr_u8.shape[1])
        # tolerance: at most (scale-1) px per axis — anything larger means
        # the LR/HR pair is mispaired or the model produced wrong output.
        if (abs(sr_u8.shape[0] - hr_u8.shape[0]) >= scale
                or abs(sr_u8.shape[1] - hr_u8.shape[1]) >= scale):
            raise ValueError(
                f"SR/HR shape mismatch beyond scale tolerance: "
                f"SR={sr_u8.shape} HR={hr_u8.shape} scale={scale}")
        sr_u8 = sr_u8[:h, :w]
        hr_u8 = hr_u8[:h, :w]
    sr_y = _shave(rgb_to_y(sr_u8), scale)
    hr_y = _shave(rgb_to_y(hr_u8), scale)
    return sr_y, hr_y


# -- PSNR ---------------------------------------------------------------------

def psnr(sr, hr, scale: int = 4) -> float:
    """PSNR on Y channel with border shave = scale. Returns dB."""
    sr_y, hr_y = _prep_pair(sr, hr, scale)
    mse = np.mean((sr_y - hr_y) ** 2)
    if mse < 1e-10:
        return float("inf")
    # Data range is the full uint8 range (255), not Y's [16,235] span —
    # this is the convention used in SR literature.
    return 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)


# -- SSIM ---------------------------------------------------------------------

def _ssim_y(x: np.ndarray, y: np.ndarray) -> float:
    """SSIM on a single channel float image. 11x11 Gaussian window,
    sigma=1.5, K1=0.01, K2=0.03, data_range=255 — standard SR settings."""
    try:
        from skimage.metrics import structural_similarity as ssim_fn
    except ImportError as e:
        raise ImportError("scikit-image is required for SSIM (pip install scikit-image)") from e
    return float(ssim_fn(
        x, y,
        data_range=255.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    ))


def ssim(sr, hr, scale: int = 4) -> float:
    """SSIM on Y channel with border shave = scale."""
    sr_y, hr_y = _prep_pair(sr, hr, scale)
    return _ssim_y(sr_y, hr_y)


# -- LPIPS --------------------------------------------------------------------

def _get_lpips(net: str = "alex", device: str | torch.device | None = None):
    global _lpips_net
    if _lpips_net is not None and _lpips_net.net_name == net:
        return _lpips_net
    try:
        import lpips as _lpips
    except ImportError as e:
        raise ImportError("lpips is required for LPIPS (pip install lpips)") from e
    m = _lpips.LPIPS(net=net, verbose=False)
    m.net_name = net  # type: ignore[attr-defined]
    if device is not None:
        m = m.to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    _lpips_net = m
    return m


def lpips_dist(sr, hr, net: str = "alex", scale: int = 4,
               device: str | torch.device | None = None) -> float:
    """LPIPS perceptual distance (lower = better, ~0.0–0.5 typical).

    Tolerates up to (scale-1) px mismatch between SR and HR (Set14/BSD100
    have HR dims not divisible by scale — see _prep_pair docstring).
    """
    sr_u8 = _as_uint8_rgb(sr)
    hr_u8 = _as_uint8_rgb(hr)
    if sr_u8.shape != hr_u8.shape:
        if (abs(sr_u8.shape[0] - hr_u8.shape[0]) >= scale
                or abs(sr_u8.shape[1] - hr_u8.shape[1]) >= scale):
            raise ValueError(
                f"SR/HR shape mismatch beyond scale tolerance: "
                f"SR={sr_u8.shape} HR={hr_u8.shape} scale={scale}")
        h = min(sr_u8.shape[0], hr_u8.shape[0])
        w = min(sr_u8.shape[1], hr_u8.shape[1])
        sr_u8 = sr_u8[:h, :w]
        hr_u8 = hr_u8[:h, :w]

    # to NCHW float in [-1, 1]
    def _to_in(x):
        t = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0)
        return t.permute(2, 0, 1).unsqueeze(0)

    model = _get_lpips(net=net, device=device)
    s = _to_in(sr_u8); h = _to_in(hr_u8)
    if device is not None:
        s = s.to(device); h = h.to(device)
    with torch.no_grad():
        d = model(s, h).item()
    return float(d)


# -- aggregation --------------------------------------------------------------

def evaluate_pairs(pairs: Iterable[tuple], *, scale: int = 4,
                   metrics: tuple[str, ...] = ("psnr", "ssim", "lpips"),
                   lpips_net: str = "alex",
                   device: str | torch.device | None = None,
                   progress: bool = True) -> dict[str, float]:
    """Average requested metrics over an iterable of (sr, hr) pairs.

    Returns dict like {'psnr': 30.42, 'ssim': 0.871, 'lpips': 0.142, 'n': 5}.
    """
    pairs = list(pairs)
    if progress:
        try:
            from tqdm import tqdm
            pairs = tqdm(pairs, desc="metrics", leave=False)
        except ImportError:
            pass

    sums = {m: 0.0 for m in metrics}
    n = 0
    for sr, hr in pairs:
        if "psnr" in metrics:
            sums["psnr"] += psnr(sr, hr, scale=scale)
        if "ssim" in metrics:
            sums["ssim"] += ssim(sr, hr, scale=scale)
        if "lpips" in metrics:
            sums["lpips"] += lpips_dist(sr, hr, net=lpips_net, scale=scale, device=device)
        n += 1
    if n == 0:
        return {m: float("nan") for m in metrics} | {"n": 0}
    out = {m: sums[m] / n for m in metrics}
    out["n"] = n
    return out
