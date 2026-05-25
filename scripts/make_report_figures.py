"""Generate report figures F2, F3, F5 from the existing result CSVs.

F2 - perception-distortion scatter (PSNR x LPIPS, every method x every set)
F3 - cost vs quality scatter (latency x LPIPS at 64x64 LR)
F5 - degradation-mismatch grouped bars (academic vs realworld)

Outputs go to report/figures/. PNG only (300 dpi) so they embed cleanly in the
report markdown via standard image syntax.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# Single colour palette + marker map reused across all figures so methods are
# visually consistent across F2/F3/F5. Order = a rough "more learning" axis.
METHOD_ORDER = [
    "nearest", "bilinear", "bicubic", "lanczos",
    "srcnn@v2", "swinir@v1", "realesrgan@v1", "esrgan@v1",
]
METHOD_COLOURS = {
    "nearest":       "#7f7f7f",
    "bilinear":      "#9b9b9b",
    "bicubic":       "#1f77b4",
    "lanczos":       "#17becf",
    "srcnn@v2":      "#2ca02c",
    "swinir@v1":     "#ff7f0e",
    "realesrgan@v1": "#d62728",
    "esrgan@v1":     "#9467bd",
}
SET_MARKERS = {"Set5": "o", "Set14": "s", "BSD100": "^", "Urban100": "D"}


def _load_benchmark() -> list[dict]:
    rows = []
    with (RESULTS / "benchmark_final.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def figure_2_perception_distortion() -> Path:
    rows = _load_benchmark()
    fig, ax = plt.subplots(figsize=(8, 6))

    for r in rows:
        method = r["method"]
        colour = METHOD_COLOURS.get(method, "#000")
        for name in ("Set5", "Set14", "BSD100", "Urban100"):
            psnr = float(r[f"{name}/PSNR"])
            lpips = float(r[f"{name}/LPIPS"])
            ax.scatter(psnr, lpips,
                       marker=SET_MARKERS[name], s=110,
                       facecolor=colour, edgecolor="black", linewidth=0.6,
                       alpha=0.9, zorder=3)

    # Method legend (colours)
    method_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=METHOD_COLOURS[m], markeredgecolor="black",
                   markersize=9, label=m)
        for m in METHOD_ORDER
    ]
    leg1 = ax.legend(handles=method_handles, title="method",
                     loc="upper right", frameon=True, fontsize=8, title_fontsize=9)
    ax.add_artist(leg1)

    # Set legend (markers)
    set_handles = [
        plt.Line2D([0], [0], marker=SET_MARKERS[s], linestyle="",
                   markerfacecolor="white", markeredgecolor="black",
                   markersize=9, label=s)
        for s in ("Set5", "Set14", "BSD100", "Urban100")
    ]
    ax.legend(handles=set_handles, title="benchmark set",
              loc="lower left", frameon=True, fontsize=8, title_fontsize=9)

    ax.set_xlabel("PSNR (dB) — higher = better distortion fidelity")
    ax.set_ylabel("LPIPS — lower = better perceptual quality")
    ax.set_title("Perception–Distortion plane (×4, Y-channel)\n"
                 "Top-right = better on both. Reality: methods cluster on a tradeoff curve.")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.invert_yaxis()  # so "better perception" is upward
    fig.tight_layout()

    out = FIG_DIR / "F2_perception_distortion.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def figure_3_cost_vs_quality() -> Path:
    # Latency at 64x64 LR (matches CLAUDE.md profile section)
    lat = {}
    with (RESULTS / "profile.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["LR"] == "64x64":
                lat[row["method"]] = float(row["p50_ms"])

    # Mean LPIPS per method across the 4 sets
    mean_lpips = {}
    for r in _load_benchmark():
        vals = [float(r[f"{s}/LPIPS"]) for s in ("Set5", "Set14", "BSD100", "Urban100")]
        mean_lpips[r["method"]] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(8, 6))
    for method, ms in lat.items():
        if method not in mean_lpips:
            continue
        ax.scatter(ms, mean_lpips[method],
                   s=180,
                   facecolor=METHOD_COLOURS.get(method, "#000"),
                   edgecolor="black", linewidth=0.7, zorder=3)
        ax.annotate(method,
                    xy=(ms, mean_lpips[method]),
                    xytext=(6, 6), textcoords="offset points",
                    fontsize=9)

    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Inference latency at 64×64 LR (ms, p50, CPU) — log scale")
    ax.set_ylabel("Mean LPIPS across Set5/Set14/BSD100/Urban100 (lower = better)")
    ax.set_title("Cost vs perceptual quality\nOrders of magnitude separate classical and GAN methods.")
    ax.grid(True, which="both", alpha=0.3, linestyle="--")
    fig.tight_layout()

    out = FIG_DIR / "F3_cost_vs_quality.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def figure_5_degradation_mismatch() -> Path:
    rows = []
    with (RESULTS / "degradation_mismatch.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    methods = ["bicubic", "esrgan@v1", "realesrgan@v1"]
    degradations = ["academic_bicubic", "realworld"]

    psnr = {(d, m): None for d in degradations for m in methods}
    lpips = {(d, m): None for d in degradations for m in methods}
    for r in rows:
        psnr[(r["degradation"], r["method"])] = float(r["PSNR"])
        lpips[(r["degradation"], r["method"])] = float(r["LPIPS"])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(methods))
    width = 0.36

    # PSNR panel
    for i, deg in enumerate(degradations):
        vals = [psnr[(deg, m)] for m in methods]
        axL.bar(x + (i - 0.5) * width, vals, width,
                label=deg, edgecolor="black", linewidth=0.6,
                color=("#1f77b4" if deg == "academic_bicubic" else "#d62728"))
    axL.set_xticks(x)
    axL.set_xticklabels(methods)
    axL.set_ylabel("PSNR (dB) — higher = better")
    axL.set_title("Distortion under degradation mismatch (Set5)")
    axL.legend(title="test degradation", fontsize=8)
    axL.grid(axis="y", alpha=0.3, linestyle="--")

    # LPIPS panel
    for i, deg in enumerate(degradations):
        vals = [lpips[(deg, m)] for m in methods]
        axR.bar(x + (i - 0.5) * width, vals, width,
                label=deg, edgecolor="black", linewidth=0.6,
                color=("#1f77b4" if deg == "academic_bicubic" else "#d62728"))
    axR.set_xticks(x)
    axR.set_xticklabels(methods)
    axR.set_ylabel("LPIPS — lower = better")
    axR.set_title("Perception under degradation mismatch (Set5)")
    axR.legend(title="test degradation", fontsize=8)
    axR.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Models inherit the degradation they were trained on",
                 fontsize=12, y=1.02)
    fig.tight_layout()

    out = FIG_DIR / "F5_degradation_mismatch.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        figure_2_perception_distortion(),
        figure_3_cost_vs_quality(),
        figure_5_degradation_mismatch(),
    ]
    for p in paths:
        print(f"[ok] {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
