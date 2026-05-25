"""SwinIR — Liang et al. 2021, "Image Restoration Using Swin Transformer".

The modern (post-2020) reference SR architecture: shifted-window self-attention
instead of CNN-only feature extraction. We do NOT reimplement — BasicSR ships
the official architecture (`basicsr.archs.swinir_arch.SwinIR`); we just expose
a build_*/load_pretrained pair matching the rest of `deeplearning/models/`.

Standard "classical SR" configuration matching the released
`001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth` checkpoint:

    upscale=4, in_chans=3
    img_size=48,  window_size=8
    embed_dim=180, depths=[6]*6, num_heads=[6]*6
    mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv'
    img_range=1.0

The pretrained weights expect the LR input dims to be multiples of `window_size`
(=8). Our inference path (`deeplearning/infer.py::infer_image`) reflect-pads
inputs whose dims are not multiples of 8 — see `swinir_infer` below for the
pad-then-crop helper called by infer.py for this model.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# Defaults match the official classical-SR x4 release.
DEFAULT_CONFIG = dict(
    upscale=4,
    in_chans=3,
    img_size=48,
    window_size=8,
    img_range=1.0,
    depths=[6, 6, 6, 6, 6, 6],
    embed_dim=180,
    num_heads=[6, 6, 6, 6, 6, 6],
    mlp_ratio=2,
    upsampler="pixelshuffle",
    resi_connection="1conv",
)


def build_swinir(scale: int = 4, **overrides) -> nn.Module:
    """Build the official SwinIR architecture via BasicSR.

    Defaults match the classical-SR x4 release; overrides allow swapping in
    the lightweight or real-SR variants if their weights are loaded instead.
    """
    try:
        from basicsr.archs.swinir_arch import SwinIR
    except ImportError as e:
        raise ImportError(
            "basicsr is required for SwinIR (pip install basicsr). "
            "Patch may be needed — see scripts/patch_basicsr.py."
        ) from e
    cfg = {**DEFAULT_CONFIG, **overrides, "upscale": scale}
    return SwinIR(**cfg)


_NESTED_KEYS = ("params_ema", "params", "state_dict", "model")


def load_pretrained(net: nn.Module, ckpt_path: str | Path,
                    strict: bool = True) -> None:
    """Load a SwinIR checkpoint into `net`.

    Handles the common wrapper variants (`params_ema`, `params`, ...) that
    the official release uses.
    """
    state = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(state, dict):
        for k in _NESTED_KEYS:
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    result = net.load_state_dict(state, strict=strict)
    if not strict and (result.missing_keys or result.unexpected_keys):
        raise RuntimeError(
            f"checkpoint load mismatch:\n"
            f"  missing={result.missing_keys[:5]}\n"
            f"  unexpected={result.unexpected_keys[:5]}"
        )


@torch.no_grad()
def swinir_infer(net: nn.Module, lr_t: torch.Tensor,
                 window: int = 8) -> torch.Tensor:
    """SwinIR-specific inference wrapper.

    SwinIR's shifted-window attention requires input HxW to be multiples of
    `window`. Many test-set LR images don't satisfy this (Set5 #0 is 85×128
    at LR, for example), so we reflect-pad the input to the next multiple of
    `window`, run the model, then crop the output back to `scale × original`
    dimensions.

    Args:
        net: a built SwinIR with .upscale attribute set.
        lr_t: NCHW float tensor in [0, 1] on the model's device.
        window: window_size used in the SwinIR config (default 8).

    Returns:
        SR tensor in [0, 1], shape (N, 3, H*scale, W*scale).
    """
    _, _, h, w = lr_t.shape
    pad_h = (window - h % window) % window
    pad_w = (window - w % window) % window
    if pad_h or pad_w:
        lr_t = F.pad(lr_t, (0, pad_w, 0, pad_h), mode="reflect")
    sr = net(lr_t)
    scale = getattr(net, "upscale", 4)
    return sr[..., : h * scale, : w * scale]
