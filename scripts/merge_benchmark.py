"""Merge the existing classical-methods benchmark.csv with DL model metrics
read from registry.json, producing a single consolidated results table.

Why not just re-run eval.py? Because evaluating LPIPS on the classical methods
costs ~70 min on CPU, and we already have those numbers in benchmark.csv from
the previous run. The DL models store their per-set metrics in registry.json
(written by train.py / register_esrgan_pretrained.py at registration time),
so we can just stitch the two together without recomputing.

If you want a fully fresh re-run from scratch, use:
    python eval.py --methods bicubic lanczos esrgan --sets Set5 Set14 BSD100 Urban100

Usage:
    python scripts/merge_benchmark.py
    python scripts/merge_benchmark.py --models esrgan srcnn --out-prefix benchmark_final
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SETS = ("Set5", "Set14", "BSD100", "Urban100")
DEFAULT_METRICS = ("PSNR", "SSIM", "LPIPS")


def _fmt(v: float | None, metric: str) -> str:
    if v is None:
        return "  -  "
    if metric in ("SSIM", "LPIPS"):
        return f"{v:.4f}"
    return f"{v:.2f}"


def _read_classical(csv_path: Path) -> list[dict]:
    if not csv_path.is_file():
        return []
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def _read_dl_metrics(model: str, sets: tuple[str, ...]) -> dict | None:
    """Return latest-version per-set metrics for `model` from registry.json,
    in the same {col: cell} shape as the classical CSV rows."""
    reg_path = REPO_ROOT / "registry.json"
    if not reg_path.is_file():
        return None
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    if model not in reg:
        return None
    latest = reg[model].get("latest")
    if not latest:
        return None
    entry = reg[model]["versions"].get(latest, {})
    metrics = entry.get("metrics", {})
    out: dict = {"method": f"{model}@{latest}"}
    for s in sets:
        for m in DEFAULT_METRICS:
            key = f"{s}/{m}"
            v = metrics.get(m.lower(), {}).get(s)
            out[key] = _fmt(v, m) if v is not None else "  -  "
    return out


def _render(rows: list[dict], sets: tuple[str, ...]) -> tuple[str, list[list[str]]]:
    header = ["method"]
    for s in sets:
        for m in DEFAULT_METRICS:
            header.append(f"{s}/{m}")
    table: list[list[str]] = [header]
    for r in rows:
        table.append([str(r.get(c, "  -  ")).strip() for c in header])

    md = ["| " + " | ".join(table[0]) + " |",
          "|" + "|".join(["---"] * len(table[0])) + "|"]
    for row in table[1:]:
        md.append("| " + " | ".join(row) + " |")
    return "\n".join(md), table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge classical CSV + DL registry into one table")
    ap.add_argument("--classical-csv", default="results/benchmark.csv",
                    help="existing CSV with classical-method numbers")
    ap.add_argument("--models", nargs="+", default=["srcnn", "esrgan", "realesrgan", "swinir"],
                    help="DL model names to pull from registry.json")
    ap.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--out-prefix", default="benchmark_final")
    args = ap.parse_args(argv)

    sets = tuple(args.sets)
    rows = _read_classical(REPO_ROOT / args.classical_csv)
    print(f"[merge] classical rows: {len(rows)} from {args.classical_csv}")

    for m in args.models:
        dl_row = _read_dl_metrics(m, sets)
        if dl_row is None:
            print(f"[merge] {m}: no registered version found — skip")
            continue
        rows.append(dl_row)
        print(f"[merge] {m}: added row {dl_row['method']}")

    md, table = _render(rows, sets)
    out_dir = REPO_ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{args.out_prefix}.md"
    csv_path = out_dir / f"{args.out_prefix}.csv"
    md_path.write_text(md + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(table)
    print(f"[merge] wrote {md_path}  +  {csv_path}")

    # Pretty print
    widths = [max(len(r[c]) for r in table) for c in range(len(table[0]))]
    line = "  ".join(table[0][c].ljust(widths[c]) for c in range(len(table[0])))
    print()
    print(line); print("-" * len(line))
    for r in table[1:]:
        print("  ".join(r[c].ljust(widths[c]) for c in range(len(r))))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
