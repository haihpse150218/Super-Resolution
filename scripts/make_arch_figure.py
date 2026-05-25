"""F1: pipeline architecture diagram for the report (§4.1).

Three columns — classic/ | shared/ | deeplearning/ — with arrows showing
which modules use which. Pure matplotlib, no Graphviz dep.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures" / "F1_architecture.png"


def _box(ax, x, y, w, h, text, *, face, edge="black", fontsize=9, bold=False):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.3, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize, fontweight=weight,
            family="monospace")


def _arrow(ax, x0, y0, x1, y1, *, color="#444", style="-|>"):
    ax.annotate("",
                xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.0, alpha=0.7))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")

    # Column headers
    ax.text(2.0, 7.6, "classic/", ha="center", fontsize=13, fontweight="bold",
            family="monospace", color="#1f77b4")
    ax.text(7.0, 7.6, "shared/", ha="center", fontsize=13, fontweight="bold",
            family="monospace", color="#444")
    ax.text(12.0, 7.6, "deeplearning/", ha="center", fontsize=13, fontweight="bold",
            family="monospace", color="#9467bd")

    ax.text(2.0, 7.15, "no training, deterministic", ha="center", fontsize=8, color="#666", style="italic")
    ax.text(7.0, 7.15, "single source of truth", ha="center", fontsize=8, color="#666", style="italic")
    ax.text(12.0, 7.15, "trained, versioned", ha="center", fontsize=8, color="#666", style="italic")

    # classic/ column boxes
    _box(ax, 0.7, 5.6, 2.7, 0.7, "bicubic.py",      face="#cfe2f3")
    _box(ax, 0.7, 4.6, 2.7, 0.7, "interp.py",       face="#cfe2f3")
    _box(ax, 0.7, 3.6, 2.7, 0.7, "run_classic.py",  face="#e2eef8")
    ax.text(2.05, 4.95, "nearest / bilinear /\nlanczos",
            ha="center", va="center", fontsize=7, color="#234", style="italic",
            family="monospace")

    # shared/ column boxes (middle, three boxes stacked)
    _box(ax, 5.5, 5.8, 3.0, 0.7, "degrade.py",  face="#eeeeee", bold=True)
    ax.text(7.0, 5.45, "academic_bicubic / realworld",
            ha="center", fontsize=7, color="#222", style="italic", family="monospace")

    _box(ax, 5.5, 4.5, 3.0, 0.7, "datasets.py", face="#eeeeee", bold=True)
    ax.text(7.0, 4.15, "DIV2K + Set5/14/BSD100/Urban100",
            ha="center", fontsize=7, color="#222", style="italic", family="monospace")

    _box(ax, 5.5, 3.2, 3.0, 0.7, "metrics.py",  face="#eeeeee", bold=True)
    ax.text(7.0, 2.85, "PSNR / SSIM / LPIPS (Y, shave)",
            ha="center", fontsize=7, color="#222", style="italic", family="monospace")

    _box(ax, 5.5, 1.9, 3.0, 0.7, "viz.py",      face="#eeeeee")
    ax.text(7.0, 1.55, "qualitative grids",
            ha="center", fontsize=7, color="#222", style="italic", family="monospace")

    # deeplearning/ column boxes
    _box(ax, 10.6, 5.8, 2.8, 0.7, "models/",      face="#e0d4ef")
    ax.text(12.0, 5.45, "srcnn.py, esrgan.py", ha="center", fontsize=7, color="#222",
            style="italic", family="monospace")

    _box(ax, 10.6, 4.7, 2.8, 0.7, "configs/*.yaml", face="#e0d4ef")
    _box(ax, 10.6, 3.6, 2.8, 0.7, "train.py",       face="#e0d4ef", bold=True)
    _box(ax, 10.6, 2.5, 2.8, 0.7, "registry.py",    face="#e0d4ef", bold=True)
    _box(ax, 10.6, 1.4, 2.8, 0.7, "infer.py",       face="#e0d4ef")
    _box(ax, 10.6, 0.3, 2.8, 0.7, "checkpoints/vN", face="#f7eef7")

    # Bottom row: shared evaluation surface
    _box(ax, 4.0, 0.3, 6.0, 0.7,
         "eval.py    —    apples-to-apples benchmark for every method",
         face="#fff4d6", edge="#a07000", bold=True)

    # Arrows: shared -> classic
    _arrow(ax, 5.5, 6.05, 3.4, 5.95)   # degrade -> bicubic
    _arrow(ax, 5.5, 4.75, 3.4, 4.95)   # datasets -> interp
    _arrow(ax, 5.5, 3.45, 3.4, 4.0)    # metrics -> run_classic

    # Arrows: shared -> deeplearning
    _arrow(ax, 8.5, 6.05, 10.6, 6.05)  # degrade -> models
    _arrow(ax, 8.5, 4.75, 10.6, 3.85)  # datasets -> train
    _arrow(ax, 8.5, 3.45, 10.6, 2.7)   # metrics  -> registry/infer

    # Arrows: classic + deeplearning -> eval.py
    _arrow(ax, 2.05, 3.55, 5.0, 1.0)   # classic -> eval
    _arrow(ax, 12.0, 1.35, 10.0, 1.0)  # infer   -> eval

    # Arrows inside deeplearning: train -> registry -> checkpoints, infer reads checkpoints
    _arrow(ax, 12.0, 3.55, 12.0, 3.25, style="->")   # train -> registry
    _arrow(ax, 12.0, 2.45, 12.0, 1.0,  style="->")   # registry -> checkpoints
    _arrow(ax, 11.4, 1.0, 11.4, 1.35, style="->")    # checkpoints -> infer

    fig.suptitle("Pipeline architecture: hard split keeps the comparison fair",
                 fontsize=13, y=0.97)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
