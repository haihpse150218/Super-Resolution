"""Deployment analysis — params + inference latency per method.

For the report's "deployment / model selection in production" angle (Tier 2,
CLAUDE.md). Quality (PSNR/SSIM/LPIPS) is one axis; cost is another. ESRGAN
gives better perceptual quality but costs ~800× more parameters than SRCNN
and orders of magnitude more compute. Decision-makers need both.

Reports for each method:
    * params  (M)        — total trainable parameter count (classical = 0)
    * latency p50 (ms)   — median single-image inference time on the chosen device
    * latency p90 (ms)   — tail latency
    * throughput (img/s) — 1 / p50

Latency is measured at three LR sizes (32x32 → 128x128 → 256x256 LR; SR is x4
of those). Each measurement is the median of `--repeats` runs after warmup.

Usage:
    python scripts/profile_methods.py                          # default lineup
    python scripts/profile_methods.py --methods bicubic esrgan
    python scripts/profile_methods.py --sizes 64 128 --repeats 10

Writes a table to results/profile.{md,csv}.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from classic import bicubic as _bicubic                    # noqa: E402
from classic import interp as _interp                      # noqa: E402
from deeplearning import registry                          # noqa: E402

DL_MODELS = ("srcnn", "swinir", "esrgan", "realesrgan")
CLASSIC_METHODS = ("bicubic", "bilinear", "lanczos", "nearest")
DEFAULT_SIZES = (32, 64, 128)        # LR sizes (HR = 4×)


def _parse_spec(spec: str) -> tuple[str, str | None]:
    if "@" in spec:
        name, version = spec.split("@", 1)
        return name, version
    return spec, None


def _build_method(spec: str, device: torch.device):
    name, version = _parse_spec(spec)
    if name in CLASSIC_METHODS:
        if name == "bicubic":
            fn = lambda lr: _bicubic.upscale(lr, scale=4)
        else:
            fn = lambda lr, m=name: _interp.upscale(lr, scale=4, method=m)
        return {"label": name, "kind": "classic", "params": 0, "fn": fn, "net": None}

    if name in DL_MODELS:
        from deeplearning.infer import load_model, infer_image
        net, _cfg = load_model(name, version=version, device=device)
        resolved = registry.resolve(name, version).name
        params = sum(p.numel() for p in net.parameters())
        label = f"{name}@{resolved}"
        fn = lambda lr, n=net, d=device: infer_image(n, lr, d)
        return {"label": label, "kind": "dl", "params": params, "fn": fn, "net": net}

    raise ValueError(f"unknown method '{spec}'")


def _random_lr(size: int) -> Image.Image:
    import numpy as np
    arr = (np.random.rand(size, size, 3) * 255).astype("uint8")
    return Image.fromarray(arr)


def _time_one(fn, lr) -> float:
    t0 = time.perf_counter()
    _ = fn(lr)
    return (time.perf_counter() - t0) * 1000.0          # ms


def _measure(method: dict, size: int, repeats: int, warmup: int) -> dict:
    lr = _random_lr(size)
    # Warmup (so the first slow call doesn't skew the median)
    for _ in range(warmup):
        _time_one(method["fn"], lr)
    samples = [_time_one(method["fn"], lr) for _ in range(repeats)]
    samples.sort()
    p50 = statistics.median(samples)
    p90 = samples[int(0.9 * (len(samples) - 1))]
    return {
        "label": method["label"],
        "lr_size": size,
        "sr_size": size * 4,
        "p50_ms": p50,
        "p90_ms": p90,
        "throughput_ips": 1000.0 / max(p50, 1e-6),
        "params": method["params"],
    }


def _available_methods() -> list[str]:
    """Default lineup: classical + registered DL latest."""
    out = ["bicubic", "lanczos"]
    reg = registry.list_models()
    for m in DL_MODELS:
        if m in reg and reg[m].get("latest"):
            out.append(m)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-method param + latency profile")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES),
                    help="LR sizes (SR is 4x). Default: 32 64 128.")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--out-prefix", default="profile")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    specs = args.methods or _available_methods()
    print(f"[profile] device={device}  methods={specs}  sizes={args.sizes}  "
          f"repeats={args.repeats}  warmup={args.warmup}")

    methods = [_build_method(s, device=device) for s in specs]

    rows: list[dict] = []
    for m in methods:
        params_str = "0" if m["params"] == 0 else f"{m['params'] / 1e6:.2f}M"
        print(f"  -- {m['label']}  ({m['kind']}, params={params_str})")
        for size in args.sizes:
            r = _measure(m, size=size, repeats=args.repeats, warmup=args.warmup)
            print(f"     LR={size:>3}x{size}  SR={r['sr_size']}x{r['sr_size']}  "
                  f"p50={r['p50_ms']:8.2f}ms  p90={r['p90_ms']:8.2f}ms  "
                  f"thru={r['throughput_ips']:6.2f} img/s")
            rows.append(r)

    # Write csv + md
    header = ["method", "LR", "SR", "p50_ms", "p90_ms", "throughput_ips", "params_M"]
    out_dir = REPO_ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.out_prefix}.csv"
    md_path = out_dir / f"{args.out_prefix}.md"

    def _fmt(row: dict) -> list[str]:
        return [
            row["label"],
            f"{row['lr_size']}x{row['lr_size']}",
            f"{row['sr_size']}x{row['sr_size']}",
            f"{row['p50_ms']:.2f}",
            f"{row['p90_ms']:.2f}",
            f"{row['throughput_ips']:.2f}",
            f"{row['params'] / 1e6:.2f}" if row["params"] else "0",
        ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(_fmt(r))

    md_lines = ["| " + " | ".join(header) + " |",
                "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        md_lines.append("| " + " | ".join(_fmt(r)) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[profile] wrote {csv_path}  +  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
