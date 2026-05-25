"""ESRGAN — Wang et al. 2018, "Enhanced Super-Resolution GAN".

We do NOT reimplement the architecture. ESRGAN's generator is BasicSR's
RRDBNet; loading the official pretrained weights (RRDB_ESRGAN_x4.pth) into
that class is the standard path used by every published comparison.

CLAUDE.md pitfall #1: don't train ESRGAN from scratch — use pretrained.

Usage:
    from deeplearning.models.esrgan import build_esrgan, load_pretrained
    net = build_esrgan(scale=4)
    load_pretrained(net, "path/to/RRDB_ESRGAN_x4.pth")
    sr = net(lr)   # LR in [0,1] NCHW, SR in [0,1] NCHW
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def build_esrgan(scale: int = 4, num_feat: int = 64, num_block: int = 23,
                 num_grow_ch: int = 32) -> nn.Module:
    """Build the official ESRGAN generator via BasicSR's RRDBNet.

    The defaults (64 features, 23 RRDB blocks, 32 grow channels) match the
    released ESRGAN-x4 weights — do not change them unless you also retrain.
    """
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
    except ImportError as e:
        raise ImportError(
            "basicsr is required for ESRGAN (pip install basicsr). "
            "See requirements.txt."
        ) from e
    return RRDBNet(
        num_in_ch=3, num_out_ch=3,
        num_feat=num_feat, num_block=num_block, num_grow_ch=num_grow_ch,
        scale=scale,
    )


# Common keys that wrap the actual generator state_dict inside a checkpoint.
_NESTED_KEYS = ("params_ema", "params", "state_dict", "model", "generator")


def _convert_legacy_xinntao_keys(state: dict) -> dict:
    """Rename old xinntao/ESRGAN keys to the BasicSR RRDBNet layout.

    The original xinntao release (RRDB_ESRGAN_x4.pth) and its mirrors
    (e.g. databuzzword/esrgan on HF) use the pre-BasicSR naming. BasicSR
    renamed everything circa 2020. Mapping:

        RRDB_trunk.{i}.RDB{j}.conv{k}.{w,b}  ->  body.{i}.rdb{j}.conv{k}.{w,b}
        trunk_conv.*                          ->  conv_body.*
        upconv1.*                             ->  conv_up1.*
        upconv2.*                             ->  conv_up2.*
        HRconv.*                              ->  conv_hr.*
        conv_first.*  /  conv_last.*          ->  unchanged
    """
    if not any(k.startswith("RRDB_trunk.") for k in state.keys()):
        return state                                # already BasicSR-style
    out = {}
    for k, v in state.items():
        nk = (k
              .replace("RRDB_trunk.", "body.")
              .replace(".RDB", ".rdb")
              .replace("trunk_conv.", "conv_body.")
              .replace("upconv1.", "conv_up1.")
              .replace("upconv2.", "conv_up2.")
              .replace("HRconv.", "conv_hr."))
        out[nk] = v
    return out


def load_pretrained(net: nn.Module, ckpt_path: str | Path,
                    strict: bool = True) -> None:
    """Load a BasicSR / xinntao ESRGAN checkpoint into `net` (RRDBNet).

    Handles both bare state-dicts and the common wrapper variants
    (`params_ema`, `params`, `state_dict`, ...), and the legacy xinntao
    key naming used by the original RRDB_ESRGAN_x4.pth release.
    """
    state = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(state, dict):
        for k in _NESTED_KEYS:
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    state = _convert_legacy_xinntao_keys(state)
    result = net.load_state_dict(state, strict=strict)
    if not strict and (result.missing_keys or result.unexpected_keys):
        raise RuntimeError(
            f"checkpoint load mismatch:\n"
            f"  missing={result.missing_keys[:5]}\n"
            f"  unexpected={result.unexpected_keys[:5]}"
        )
