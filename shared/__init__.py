"""Shared utilities used by both classic/ and deeplearning/ — single source of truth.

Modules:
    degrade  - degradation pipelines (bicubic + real-world)
    datasets - DIV2K + benchmark loaders, get_split('train'|'val'|'test', ...)
    metrics  - PSNR/SSIM (Y-channel + border shave), LPIPS
    viz      - qualitative LR/SR/HR comparison grids
"""
