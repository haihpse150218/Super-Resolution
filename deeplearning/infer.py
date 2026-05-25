"""Run a trained SR model on an image or folder.

Defaults to the `latest` version per the registry. Pass --version vN to use
a specific snapshot (useful for comparing two checkpoints, or after a rollback).

Examples:
    # Default: srcnn latest
    python -m deeplearning.infer --model srcnn --input lowres.png --out out.png
    # ESRGAN, with folder input/output
    python -m deeplearning.infer --model esrgan --input data/test/Set5/LR_bicubic/X4 \
        --out results/Set5_esrgan
    # Pin a specific version
    python -m deeplearning.infer --model srcnn --version v2 --input lr.png --out sr.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeplearning import registry                          # noqa: E402
from deeplearning.models.srcnn import build_srcnn          # noqa: E402

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# -- model building -----------------------------------------------------------

def load_model(name: str, version: str | None = None,
               device: torch.device | None = None) -> tuple[torch.nn.Module, dict]:
    """Resolve checkpoint dir via registry, build architecture from its
    frozen config.yaml, load weights.pth. Returns (net, frozen_config)."""
    ckpt_dir = registry.resolve(name, version)
    cfg_path = ckpt_dir / "config.yaml"
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {"model": {"name": name}, "scale": 4}

    scale = int(cfg.get("scale", 4))

    if name == "srcnn":
        mcfg = {k: v for k, v in cfg.get("model", {}).items() if k != "name"}
        net = build_srcnn(scale=scale, **mcfg)
    elif name in ("esrgan", "realesrgan"):
        # Both use the same RRDBNet architecture — the difference is only in
        # what training data the released weights were fit on (bicubic-LR vs
        # synthetic real-world LR).
        from deeplearning.models.esrgan import build_esrgan, load_pretrained
        mcfg = {k: v for k, v in cfg.get("model", {}).items() if k != "name"}
        net = build_esrgan(scale=scale, **mcfg)
    elif name == "swinir":
        from deeplearning.models.swinir import build_swinir
        mcfg = {k: v for k, v in cfg.get("model", {}).items() if k != "name"}
        net = build_swinir(scale=scale, **mcfg)
    else:
        raise ValueError(f"unknown model '{name}'")

    weights_path = ckpt_dir / "weights.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"missing weights at {weights_path}")

    if name in ("esrgan", "realesrgan"):
        # RRDBNet checkpoints often have nested keys / legacy naming; reuse the loader.
        from deeplearning.models.esrgan import load_pretrained
        load_pretrained(net, weights_path, strict=False)
    elif name == "swinir":
        from deeplearning.models.swinir import load_pretrained as _swin_load
        _swin_load(net, weights_path, strict=False)
    else:
        state = torch.load(str(weights_path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        net.load_state_dict(state, strict=True)

    if device is not None:
        net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, cfg


# -- inference ----------------------------------------------------------------

def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    if t.ndim == 4:
        t = t[0]
    arr = t.detach().cpu().clamp_(0.0, 1.0).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def _needs_window_pad(net: torch.nn.Module) -> bool:
    """SwinIR's shifted-window attention requires HxW divisible by window_size.
    Detect by class name to avoid an import-time dependency."""
    return type(net).__name__ == "SwinIR"


@torch.no_grad()
def infer_image(net: torch.nn.Module, lr: Image.Image,
                device: torch.device) -> Image.Image:
    x = _pil_to_tensor(lr).to(device, non_blocking=True)
    if _needs_window_pad(net):
        from deeplearning.models.swinir import swinir_infer
        sr = swinir_infer(net, x, window=getattr(net, "window_size", 8))
    else:
        sr = net(x)
    return _tensor_to_pil(sr)


# -- CLI ----------------------------------------------------------------------

def _iter_inputs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir()
                      if p.is_file() and p.suffix.lower() in _IMG_EXT)
    raise FileNotFoundError(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inference for a trained SR model")
    ap.add_argument("--model", required=True, help="srcnn | esrgan")
    ap.add_argument("--version", default=None,
                    help="vN; defaults to 'latest' in registry.json")
    ap.add_argument("--input", required=True, help="LR image or folder")
    ap.add_argument("--out", required=True, help="output image or folder")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net, cfg = load_model(args.model, version=args.version, device=device)
    resolved = registry.resolve(args.model, args.version).name
    print(f"[infer] {args.model}/{resolved}  device={device}")

    inp = Path(args.input)
    files = _iter_inputs(inp)
    op = Path(args.out)

    if len(files) > 1 or inp.is_dir() or op.suffix == "":
        op.mkdir(parents=True, exist_ok=True)
        for f in files:
            sr = infer_image(net, Image.open(f).convert("RGB"), device)
            tag = f"{args.model}_{resolved}"
            out_name = f"{f.stem}_{tag}_x{cfg.get('scale', 4)}.png"
            sr.save(op / out_name)
            print(f"  {f.name} -> {out_name}")
    else:
        op.parent.mkdir(parents=True, exist_ok=True)
        sr = infer_image(net, Image.open(files[0]).convert("RGB"), device)
        sr.save(op)
        print(f"  {files[0].name} -> {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
