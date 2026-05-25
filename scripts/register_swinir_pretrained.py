"""Register the official SwinIR-M x4 classical-SR pretrained checkpoint.

Mirrors `register_esrgan_pretrained.py` for SwinIR. Downloads the weights
from the official GitHub release on first run (if `--weights` not supplied
and the cached file is absent), then:

    1. registry.new_run('swinir') → reserves swinir/vN/
    2. load weights → re-save as BasicSR-compatible state dict
    3. freeze config.yaml + meta.json (with SHA256 of source)
    4. eval on Set5/Set14/BSD100/Urban100 → metrics.json
    5. registry.register_version('swinir', ...) → promotes to latest

Usage:
    python scripts/register_swinir_pretrained.py                      # auto-download
    python scripts/register_swinir_pretrained.py --weights /path/to/swinir.pth
    python scripts/register_swinir_pretrained.py --no-eval            # skip metrics
    python scripts/register_swinir_pretrained.py --no-promote         # don't bump latest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from deeplearning import registry                                  # noqa: E402
from deeplearning.models.swinir import (                            # noqa: E402
    DEFAULT_CONFIG, build_swinir, load_pretrained,
)


_SWINIR_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
)
_DEFAULT_WEIGHTS_PATH = REPO_ROOT / "data" / "weights" / "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[swinir] downloading {url}")
    print(f"          -> {dest}")
    last_pct = -1
    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        pct = int(block_num * block_size * 100 / total_size)
        if pct != last_pct and pct % 5 == 0:
            print(f"          {pct:>3}%  ({block_num * block_size / 1e6:.1f}/{total_size / 1e6:.1f} MB)")
            last_pct = pct
    urllib.request.urlretrieve(url, str(dest), _hook)
    print(f"          [ok] {dest.stat().st_size / 1e6:.1f} MB written")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _frozen_config(scale: int, source: str) -> dict:
    cfg_model = {"name": "swinir", **DEFAULT_CONFIG}
    cfg_model["upscale"] = scale
    return {
        "model": cfg_model,
        "scale": scale,
        "data": {},
        "train": {"pretrained_from": source},
        "eval": {
            "test_sets": ["Set5", "Set14", "BSD100", "Urban100"],
            "metrics": ["psnr", "ssim", "lpips"],
            "lpips_net": "alex",
        },
        "notes": "official SwinIR-M classical-SR x4 pretrained (Liang et al. 2021, DIV2K, bicubic-LR)",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register pretrained SwinIR-M x4 into the registry")
    ap.add_argument("--weights", type=Path, default=None,
                    help=f"path to .pth (default: cached at {_DEFAULT_WEIGHTS_PATH.relative_to(REPO_ROOT)}; "
                         f"downloaded on first run from the official GitHub release)")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--sets", nargs="+",
                    default=["Set5", "Set14", "BSD100", "Urban100"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-promote", action="store_true")
    args = ap.parse_args(argv)

    # --- 0. resolve / fetch weights -----------------------------------------
    src: Path = (args.weights or _DEFAULT_WEIGHTS_PATH).resolve()
    if not src.is_file():
        if args.weights is None:
            _download(_SWINIR_URL, src)
        else:
            print(f"weights file not found: {src}", file=sys.stderr)
            return 1

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[swinir] device={device}  weights={src}")

    # --- 1. reserve vN -------------------------------------------------------
    version, ckpt_dir = registry.new_run("swinir")
    print(f"[swinir] reserved swinir/{version} -> {ckpt_dir}")

    # --- 2. load + re-save ---------------------------------------------------
    net = build_swinir(scale=args.scale)
    load_pretrained(net, src, strict=False)
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    torch.save(net.state_dict(), ckpt_dir / "weights.pth")
    print(f"  [ok] wrote weights.pth")

    # --- 3. frozen config ----------------------------------------------------
    cfg = _frozen_config(args.scale, source=str(src))
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (ckpt_dir / "meta.json").write_text(json.dumps({
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scale": args.scale,
        "source_weights": str(src),
        "source_sha256": _sha256(src),
        "source_url": _SWINIR_URL,
        "notes": "pretrained (no training here)",
    }, indent=2))

    # --- 4. eval -------------------------------------------------------------
    headline: dict[str, dict[str, float]] = {m: {} for m in ("psnr", "ssim", "lpips")}
    if not args.no_eval:
        from shared.datasets import get_split
        from shared import metrics as _metrics
        from deeplearning.infer import infer_image
        from PIL import Image

        test_results: dict[str, dict[str, float]] = {}
        for set_name in args.sets:
            try:
                ds = get_split("test", name=set_name, scale=args.scale)
            except FileNotFoundError as e:
                print(f"  [test] {set_name}: skipped ({e})")
                continue
            pairs = []
            for i in range(len(ds)):
                item = ds[i]
                lr_pil = Image.fromarray(
                    (item["lr"].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0)
                    .round().astype("uint8")
                )
                sr = infer_image(net, lr_pil, device)
                pairs.append((sr, item["hr"]))
            r = _metrics.evaluate_pairs(pairs, scale=args.scale,
                                        metrics=("psnr", "ssim", "lpips"),
                                        device=device, progress=False)
            r.pop("n", None)
            test_results[set_name] = r
            for m, v in r.items():
                headline[m][set_name] = v
            print(f"  [test] {set_name}: "
                  + "  ".join(f"{m.upper()}={v:.4f}" for m, v in r.items()))

        (ckpt_dir / "metrics.json").write_text(json.dumps({
            "scale": args.scale, "test": test_results,
        }, indent=2))
    else:
        (ckpt_dir / "metrics.json").write_text(json.dumps({"skipped": True}, indent=2))

    # --- 5. register ---------------------------------------------------------
    registry.register_version(
        "swinir", metrics=headline if not args.no_eval else None,
        version=version,
        notes="official SwinIR-M x4 classical-SR pretrained (Liang et al. 2021)",
        promote=not args.no_promote,
        extra={"pretrained_from": str(src)},
    )
    print(f"[swinir] registered swinir/{version}  promoted={not args.no_promote}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
