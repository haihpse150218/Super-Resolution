"""Register an RRDBNet-based pretrained x4 checkpoint into the model registry.

Used for both `esrgan` (xinntao/ESRGAN, trained on bicubic-LR) and
`realesrgan` (xinntao/Real-ESRGAN, trained on synthetic real-world LR) —
same generator architecture, different training data.

CLAUDE.md pitfall #1: don't train ESRGAN from scratch — use pretrained.

Workflow:
    1. Reserve checkpoints/<model>/vN/ via registry.new_run(model)
    2. Copy the supplied weights file -> vN/weights.pth (verifying it loads)
    3. Freeze a minimal config.yaml + meta.json
    4. Run eval on the test sets (Set5/Set14/BSD100/Urban100) -> metrics.json
    5. registry.register_version(model, ...) — promotes to latest

Usage:
    python scripts/register_esrgan_pretrained.py --weights /path/to/RRDB_ESRGAN_x4.pth
    python scripts/register_esrgan_pretrained.py --weights ... --model realesrgan
    python scripts/register_esrgan_pretrained.py --weights ... --no-eval        # skip metrics
    python scripts/register_esrgan_pretrained.py --weights ... --no-promote     # don't bump latest

The weights file must be a BasicSR-compatible RRDBNet state-dict for the
x4 ESRGAN generator (num_feat=64, num_block=23, num_grow_ch=32). The
loader handles common wrapper keys (params_ema / params / state_dict) and
the legacy xinntao key naming (RRDB_trunk -> body, etc.).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from deeplearning import registry                          # noqa: E402
from deeplearning.models.esrgan import build_esrgan, load_pretrained   # noqa: E402


_MODEL_NOTES = {
    "esrgan": "official ESRGAN-x4 pretrained (Wang et al. 2018, bicubic-LR training)",
    "realesrgan": "official Real-ESRGAN-x4plus pretrained (Wang et al. 2021, synthetic real-world LR)",
}


def _frozen_config(model: str, scale: int, source: str) -> dict:
    return {
        "model": {
            "name": model,
            "num_feat": 64,
            "num_block": 23,
            "num_grow_ch": 32,
        },
        "scale": scale,
        "data": {},                # no training-time data config — pretrained
        "train": {                 # left empty — never trained here
            "pretrained_from": source,
        },
        "eval": {
            "test_sets": ["Set5", "Set14", "BSD100", "Urban100"],
            "metrics": ["psnr", "ssim", "lpips"],
            "lpips_net": "alex",
        },
        "notes": _MODEL_NOTES.get(model, f"pretrained {model}"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register an RRDBNet-based pretrained checkpoint")
    ap.add_argument("--model", default="esrgan", choices=("esrgan", "realesrgan"),
                    help="which registry slot to register into")
    ap.add_argument("--weights", required=True, type=Path,
                    help="path to the .pth file (RRDB_ESRGAN_x4.pth, RealESRGAN_x4plus.pth, etc.)")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--sets", nargs="+",
                    default=["Set5", "Set14", "BSD100", "Urban100"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-eval", action="store_true",
                    help="skip running test-set metrics (just register the weights)")
    ap.add_argument("--no-promote", action="store_true",
                    help="register without moving 'latest' to this version")
    args = ap.parse_args(argv)

    model = args.model
    src: Path = args.weights.resolve()
    if not src.is_file():
        print(f"weights file not found: {src}", file=sys.stderr)
        return 1

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[{model}] device={device}  weights={src}")

    # --- 1. reserve vN ------------------------------------------------------
    version, ckpt_dir = registry.new_run(model)
    print(f"[{model}] reserved {model}/{version} -> {ckpt_dir}")

    # --- 2. load + re-save weights ------------------------------------------
    net = build_esrgan(scale=args.scale)
    # Load with strict=False to tolerate legacy wrappers; load_pretrained
    # raises if there are real key mismatches.
    load_pretrained(net, src, strict=False)
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    torch.save(net.state_dict(), ckpt_dir / "weights.pth")
    print(f"  [ok] wrote weights.pth (state_dict, BasicSR-compatible)")

    # --- 3. frozen config ---------------------------------------------------
    cfg = _frozen_config(model, args.scale, source=str(src))
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (ckpt_dir / "meta.json").write_text(json.dumps({
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scale": args.scale,
        "source_weights": str(src),
        "source_sha256": _sha256(src),
        "notes": "pretrained (no training here)",
    }, indent=2))

    # --- 4. eval on test sets ----------------------------------------------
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

    # --- 5. register --------------------------------------------------------
    registry.register_version(
        model, metrics=headline if not args.no_eval else None,
        version=version, notes=_MODEL_NOTES.get(model, f"pretrained {model}"),
        promote=not args.no_promote,
        extra={"pretrained_from": str(src)},
    )
    print(f"[{model}] registered {model}/{version}  promoted={not args.no_promote}")
    return 0


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
