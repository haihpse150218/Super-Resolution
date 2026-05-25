"""Benchmark SR methods on the test sets and write a results table.

Reports PSNR / SSIM / LPIPS averaged over each test set, for each method.
Deep-learning methods default to the registry's `latest` per model.

Example — full Tier 1 table:
    python eval.py --methods bicubic lanczos srcnn esrgan --sets Set5 Set14 BSD100 Urban100

Example — compare two SRCNN versions side-by-side:
    python eval.py --methods srcnn@v1 srcnn@v2 --sets Set5

Output:
    * pretty table on stdout
    * results/benchmark.csv (machine-readable)
    * results/benchmark.md  (paste-into-report)

This is the file that produces the report's headline numbers — keep the
metric conventions (Y channel, border-shave = scale, uint8) identical to
shared/metrics.py. Anything else and the numbers won't match published work.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from classic import bicubic as _bicubic                    # noqa: E402
from classic import interp as _interp                      # noqa: E402
from deeplearning import registry                          # noqa: E402
from shared import metrics as _metrics                     # noqa: E402
from shared.datasets import get_split                      # noqa: E402

DL_MODELS = ("srcnn", "esrgan", "realesrgan", "swinir")
CLASSIC_METHODS = ("bicubic", "bilinear", "lanczos", "nearest")
DEFAULT_SETS = ("Set5", "Set14", "BSD100", "Urban100")
DEFAULT_METRICS = ("psnr", "ssim", "lpips")


# -- method registry ---------------------------------------------------------

class _Method:
    """Lightweight handle for either a classic resampler or a loaded DL net."""

    def __init__(self, label: str, kind: str, fn=None, net=None,
                 device: torch.device | None = None):
        self.label = label
        self.kind = kind
        self.fn = fn
        self.net = net
        self.device = device

    def upscale(self, lr: Image.Image, scale: int) -> Image.Image:
        if self.kind == "classic":
            return self.fn(lr, scale=scale) if self.fn is _bicubic.upscale \
                else self.fn(lr, scale=scale, method=self.label.split("@")[0])
        # DL
        from deeplearning.infer import infer_image
        return infer_image(self.net, lr, self.device)


def _parse_method_spec(spec: str) -> tuple[str, str | None]:
    """'srcnn' -> ('srcnn', None); 'srcnn@v2' -> ('srcnn', 'v2')."""
    if "@" in spec:
        name, version = spec.split("@", 1)
        return name, version
    return spec, None


def _build_method(spec: str, device: torch.device) -> _Method:
    name, version = _parse_method_spec(spec)
    if name in CLASSIC_METHODS:
        if version is not None:
            raise ValueError(f"{name} is a classic method, no version pinning makes sense")
        fn = _bicubic.upscale if name == "bicubic" else _interp.upscale
        return _Method(name, "classic", fn=fn)

    if name in DL_MODELS:
        from deeplearning.infer import load_model
        net, _cfg = load_model(name, version=version, device=device)
        resolved = registry.resolve(name, version).name
        return _Method(f"{name}@{resolved}", "dl", net=net, device=device)

    raise ValueError(f"unknown method '{spec}'; known: {CLASSIC_METHODS + DL_MODELS}")


# -- evaluation core ---------------------------------------------------------

def evaluate_method(m: _Method, set_name: str, scale: int,
                    metric_names: tuple[str, ...], lpips_net: str,
                    device: torch.device, *, limit: int | None = None,
                    per_image_rows: list[dict] | None = None
                    ) -> dict[str, float]:
    """Score `m` on `set_name`; return per-metric mean. If `per_image_rows` is
    a list, also append one dict per image with {method, set, idx, psnr, ssim,
    lpips} keys — used by --per-image to produce Appendix A's variance CSVs."""
    ds = get_split("test", name=set_name, scale=scale)
    n = len(ds) if limit is None else min(limit, len(ds))
    pairs: list[tuple] = []
    for i in range(n):
        item = ds[i]
        # ds returns tensors; convert LR to PIL for the uniform method API.
        lr_pil = Image.fromarray(
            (item["lr"].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0)
            .round().astype("uint8")
        )
        sr = m.upscale(lr_pil, scale)
        hr = item["hr"]
        pairs.append((sr, hr))
        if per_image_rows is not None:
            row = {"method": m.label, "set": set_name, "idx": i + 1}
            if "psnr" in metric_names:
                row["psnr"] = _metrics.psnr(sr, hr, scale=scale)
            if "ssim" in metric_names:
                row["ssim"] = _metrics.ssim(sr, hr, scale=scale)
            if "lpips" in metric_names:
                row["lpips"] = _metrics.lpips_dist(
                    sr, hr, net=lpips_net, scale=scale, device=device,
                )
            per_image_rows.append(row)
    return _metrics.evaluate_pairs(
        pairs, scale=scale, metrics=metric_names, lpips_net=lpips_net,
        device=device if "lpips" in metric_names else None,
        progress=False,
    )


# -- table rendering ---------------------------------------------------------

def _fmt(v: float, metric: str) -> str:
    if v != v:                       # NaN
        return "  -  "
    if metric == "lpips":
        return f"{v:.4f}"
    if metric == "ssim":
        return f"{v:.4f}"
    return f"{v:.2f}"                # psnr in dB


def render_table(results: dict[str, dict[str, dict[str, float]]],
                 methods: list[str], sets: list[str],
                 metric_names: tuple[str, ...]) -> tuple[str, list[list[str]]]:
    """results[method][set][metric] -> (markdown_table, csv_rows)."""
    header = ["method"]
    for s in sets:
        for m in metric_names:
            header.append(f"{s}/{m.upper()}")

    rows: list[list[str]] = [header]
    for method in methods:
        row = [method]
        for s in sets:
            cell = results.get(method, {}).get(s, {})
            for m in metric_names:
                row.append(_fmt(cell.get(m, float("nan")), m))
        rows.append(row)

    # Markdown
    md_lines = ["| " + " | ".join(rows[0]) + " |",
                "|" + "|".join(["---"] * len(rows[0])) + "|"]
    for r in rows[1:]:
        md_lines.append("| " + " | ".join(r) + " |")
    return "\n".join(md_lines), rows


def _print_pretty(rows: list[list[str]]) -> None:
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    line = "  ".join(rows[0][c].ljust(widths[c]) for c in range(len(rows[0])))
    print(line); print("-" * len(line))
    for r in rows[1:]:
        print("  ".join(r[c].ljust(widths[c]) for c in range(len(r))))


# -- main ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark SR methods on the test sets")
    ap.add_argument("--methods", nargs="+", default=["bicubic", "srcnn", "esrgan"],
                    help="method specs, e.g. bicubic, lanczos, srcnn, srcnn@v2, esrgan")
    ap.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS),
                    help="benchmark sets to evaluate on")
    ap.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS),
                    choices=("psnr", "ssim", "lpips"))
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--lpips-net", default="alex")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--out-prefix", default="benchmark")
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate only the first N images per set (smoke test)")
    ap.add_argument("--per-image", action="store_true",
                    help="also write results/per_image_<set>.csv with one row per "
                         "(method, image_index) pair — useful for Appendix A variance analysis")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    metric_names = tuple(args.metrics)
    print(f"[eval] device={device}  metrics={metric_names}  scale=x{args.scale}")
    print(f"[eval] methods={args.methods}  sets={args.sets}")

    # Build all methods first so we fail fast on missing checkpoints, before
    # spending compute on the easy methods.
    methods = []
    for spec in args.methods:
        m = _build_method(spec, device=device)
        methods.append(m)

    results: dict[str, dict[str, dict[str, float]]] = {}
    per_image_by_set: dict[str, list[dict]] = {s: [] for s in args.sets} if args.per_image else {}
    t0 = time.time()
    for m in methods:
        results[m.label] = {}
        for set_name in args.sets:
            try:
                pi_rows = per_image_by_set[set_name] if args.per_image else None
                r = evaluate_method(m, set_name, scale=args.scale,
                                    metric_names=metric_names, lpips_net=args.lpips_net,
                                    device=device, limit=args.limit,
                                    per_image_rows=pi_rows)
                results[m.label][set_name] = {k: v for k, v in r.items() if k != "n"}
                summary = "  ".join(f"{k.upper()}={_fmt(v, k)}"
                                    for k, v in results[m.label][set_name].items())
                print(f"  {m.label:<24}  {set_name:<10}  {summary}")
            except FileNotFoundError as e:
                print(f"  {m.label:<24}  {set_name:<10}  skipped ({e})")
                results[m.label][set_name] = {k: float("nan") for k in metric_names}

    md, rows = render_table(results, [m.label for m in methods], args.sets, metric_names)
    print(); print("RESULTS:"); _print_pretty(rows)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    md_path  = out_dir / f"{args.out_prefix}.md"
    csv_path = out_dir / f"{args.out_prefix}.csv"
    md_path.write_text(md + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\n[eval] wrote {md_path}  +  {csv_path}  ({time.time()-t0:.1f}s total)")

    if args.per_image:
        for set_name, rows_pi in per_image_by_set.items():
            if not rows_pi:
                continue
            pi_path = out_dir / f"per_image_{set_name}.csv"
            header = ["method", "set", "idx"] + [m for m in metric_names]
            with pi_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                for r in rows_pi:
                    w.writerow([r.get(k, "") for k in header])
            print(f"[eval] wrote {pi_path}  ({len(rows_pi)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
