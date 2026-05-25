"""SRCNN — Dong et al. 2014, "Image Super-Resolution Using Deep Convolutional Networks".

Architecture: pre-upsample (bicubic to HR resolution) -> 3 conv layers.
This is the simplest deep SR method and the canonical "high-PSNR/soft-texture"
exemplar in the perception-distortion comparison.

Two channel modes:
  channels=1  -> classic Y-only variant (paper's reported numbers)
  channels=3  -> RGB variant (simpler integration with the rest of the pipeline)

Default is channels=3 because:
  * the loss surface is similar;
  * skipping the YCbCr split/merge keeps the data path consistent with ESRGAN
    (also RGB), which makes the pipeline easier to reason about.

The Y-only path is provided so anyone wanting to reproduce Dong (2014) exactly
can flip the flag. PSNR/SSIM are computed on Y regardless — that's a metric
choice, not an architectural one (see shared/metrics.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """SRCNN: 9-1-5 conv stack on pre-upscaled input.

    `scale` is used only by the forward pass to bicubic-upsample LR before
    the convolutions. The network itself is fully convolutional and doesn't
    encode the scale.
    """

    def __init__(self, channels: int = 3, scale: int = 4,
                 f1: int = 64, f2: int = 32, k1: int = 9, k2: int = 1, k3: int = 5):
        super().__init__()
        if channels not in (1, 3):
            raise ValueError("channels must be 1 (Y-only) or 3 (RGB)")
        self.channels = channels
        self.scale = scale
        self.conv1 = nn.Conv2d(channels, f1, k1, padding=k1 // 2)
        self.conv2 = nn.Conv2d(f1, f2, k2, padding=k2 // 2)
        self.conv3 = nn.Conv2d(f2, channels, k3, padding=k3 // 2)
        self._init_weights()

    def _init_weights(self) -> None:
        # He init for ReLU layers, small Gaussian for the output (helps stability)
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.conv3.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """LR (NCHW, [0,1]) -> SR (NCHW, [0,1]).

        Bicubic pre-upsample then 3 convs. ReLU between layers, no activation
        on the output (the values clamp into [0,1] at the loss/eval step).
        """
        # If input is already at HR resolution (caller pre-upsampled), skip.
        # Otherwise upsample to HR by bicubic.
        # We assume LR resolution; callers wanting raw conv should call conv_only.
        x = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        x = F.relu(self.conv1(x), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        x = self.conv3(x)
        return x

    @torch.no_grad()
    def infer(self, lr: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """Inference helper — eval-mode forward + clamp to [0,1]."""
        was_training = self.training
        self.eval()
        sr = self.forward(lr)
        if clamp:
            sr = sr.clamp_(0.0, 1.0)
        if was_training:
            self.train()
        return sr


def build_srcnn(channels: int = 3, scale: int = 4, **kwargs) -> SRCNN:
    """Factory used by configs (so train.py / infer.py don't import the class directly)."""
    return SRCNN(channels=channels, scale=scale, **kwargs)
