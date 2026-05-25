"""Fetch benchmark test sets via direct HF Hub downloads (Windows-friendly).

The `datasets.load_dataset('eugenesiow/<Set>')` loading-script path is broken
on modern `datasets` (>=2.21 silently produces unreadable server paths;
>=3.0 refuses scripts outright). So we pull the tar.gz files from the dataset
repo directly via huggingface_hub.

Layout produced (matches download_data.sh):

    data/test/<Set>/HR/<name>.png
    data/test/<Set>/LR_bicubic/X<scale>/<name>x<scale>.png

Usage:
    python scripts/fetch_set5.py                          # Set5 only, x4
    python scripts/fetch_set5.py Set5 Set14 BSD100 Urban100
    SCALE=2 python scripts/fetch_set5.py Set5             # different scale
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

SCALE = int(os.environ.get("SCALE", "4"))
ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
SETS = sys.argv[1:] or ["Set5"]


def _extract(tar_path: Path, dest: Path) -> list[Path]:
    """Extract all images from tar_path into dest/ (flat). Returns the new files."""
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            out = dest / name
            with tf.extractfile(member) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(out)
    return extracted


def _rename_lr(files: list[Path], scale: int) -> None:
    """eugenesiow LR files are named `<stem>.png` -> rename to `<stem>x<scale>.png`
    to match the pairing convention in shared/datasets.py."""
    for p in files:
        new = p.with_name(f"{p.stem}x{scale}{p.suffix}")
        if new != p:
            p.rename(new)


def fetch_set(name: str, scale: int, root: Path) -> int:
    print(f"[fetch] {name} (x{scale})")
    dest = root / "test" / name
    hr_dir = dest / "HR"
    lr_dir = dest / "LR_bicubic" / f"X{scale}"

    repo_id = f"eugenesiow/{name}"
    hr_tar = hf_hub_download(repo_id, f"data/{name}_HR.tar.gz", repo_type="dataset")
    lr_tar = hf_hub_download(repo_id, f"data/{name}_LR_x{scale}.tar.gz",
                             repo_type="dataset")

    hr_files = _extract(Path(hr_tar), hr_dir)
    lr_files = _extract(Path(lr_tar), lr_dir)
    _rename_lr(lr_files, scale)

    n_hr, n_lr = len(hr_files), len(lr_files)
    if n_hr != n_lr:
        print(f"  ! warning: {n_hr} HR vs {n_lr} LR files (mismatch)")
    print(f"  -> {n_hr} pairs into {dest}")
    return n_hr


def main() -> int:
    total = 0
    for name in SETS:
        total += fetch_set(name, SCALE, ROOT)
    print(f"[fetch] done. {total} pairs total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
