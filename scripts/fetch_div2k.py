"""Fetch DIV2K (HR + LR_bicubic) from the ETH mirror — Windows-friendly Python
equivalent of download_data.sh Route B.

Lays the data out exactly as shared/datasets.py expects:

    data/train/HR/0001.png ..
    data/train/LR_bicubic/X{scale}/0001x{scale}.png ..
    data/val/HR/0801.png ..                        (DIV2K names valid 0801-0900)
    data/val/LR_bicubic/X{scale}/0801x{scale}.png ..

Resumes interrupted downloads via HTTP Range. Skips already-extracted dirs.

Usage:
    python scripts/fetch_div2k.py                        # both train + val, x4
    python scripts/fetch_div2k.py --splits val           # val only (~470 MB)
    python scripts/fetch_div2k.py --splits train         # train only (~3.5 GB)
    python scripts/fetch_div2k.py --scale 2              # x2 instead of x4
    python scripts/fetch_div2k.py --root /elsewhere/data

The val/ split contains DIV2K's 100 *validation* images (0801-0900) — those
are our model-selection set, NOT test (CLAUDE.md hard rule). Set5/Set14/etc
remain TEST-ONLY.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

BASE = "http://data.vision.ee.ethz.ch/cvl/DIV2K"

# Per-split zips, the directory inside the zip, and where it lands in our layout.
def _zips_for(scale: int) -> dict[str, list[tuple[str, str, str]]]:
    """Return {split: [(url, zip_inner_subdir, dest_subdir), ...]}."""
    s = scale
    return {
        "train": [
            (f"{BASE}/DIV2K_train_HR.zip",            "DIV2K_train_HR",                 "train/HR"),
            (f"{BASE}/DIV2K_train_LR_bicubic_X{s}.zip", f"DIV2K_train_LR_bicubic/X{s}", f"train/LR_bicubic/X{s}"),
        ],
        "val": [
            (f"{BASE}/DIV2K_valid_HR.zip",            "DIV2K_valid_HR",                 "val/HR"),
            (f"{BASE}/DIV2K_valid_LR_bicubic_X{s}.zip", f"DIV2K_valid_LR_bicubic/X{s}", f"val/LR_bicubic/X{s}"),
        ],
    }


def _download(url: str, out_path: Path, chunk: int = 1 << 20) -> None:
    """HTTP GET with resume + progress. chunk=1MB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        # Try to get the remote size to decide if we have it all.
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                total = int(r.headers.get("Content-Length", "0"))
            local = out_path.stat().st_size
            if total > 0 and local == total:
                print(f"  [cached] {out_path.name} ({local / 1e6:.1f} MB)")
                return
            if total > 0 and local < total:
                start = local
                print(f"  [resume] {out_path.name} at {start / 1e6:.1f} / {total / 1e6:.1f} MB")
            else:
                start = 0
        except Exception:
            start = out_path.stat().st_size
            total = 0
    else:
        start = 0
        total = 0

    req = urllib.request.Request(url)
    if start > 0:
        req.add_header("Range", f"bytes={start}-")

    mode = "ab" if start > 0 else "wb"
    print(f"  [dl] {url}  ->  {out_path.name}  (from byte {start})")
    # Shorter timeout = faster detection of a stalled connection. urllib's
    # timeout applies per-recv, so a hanging server triggers a retry quickly.
    with urllib.request.urlopen(req, timeout=30) as resp, out_path.open(mode) as f:
        if total == 0:
            total = int(resp.headers.get("Content-Length", "0")) + start
        done = start
        last_pct = -1
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total > 0:
                pct = int(done * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    print(f"    {pct:>3}%  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                    last_pct = pct
    final_size = out_path.stat().st_size
    if total > 0 and final_size < total:
        # Server closed mid-stream — caller can retry; raise so we don't
        # try to unzip an incomplete file.
        raise IOError(
            f"download truncated: {final_size}/{total} bytes for {out_path.name}. "
            f"Re-run the same command to resume."
        )
    print(f"  [ok] {out_path.name} ({final_size / 1e6:.1f} MB)")


def _extract_zip(zip_path: Path, inner_subdir: str, dest_dir: Path) -> int:
    """Extract everything under `inner_subdir/` from the zip into dest_dir (flat).

    The DIV2K zips wrap files inside a top-level folder (e.g.
    `DIV2K_train_HR/0001.png`) — we strip that wrapper so files land directly
    under our `train/HR/0001.png`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    prefix = inner_subdir.rstrip("/") + "/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not name.startswith(prefix):
                # Some zips don't have the wrapper folder — just take the basename.
                rel = Path(name).name
            else:
                rel = name[len(prefix):]
            # Flatten — we don't care about sub-paths beyond the wrapper.
            out = dest_dir / Path(rel).name
            if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                continue
            with zf.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def _download_with_retry(url: str, out_path: Path, attempts: int = 8) -> None:
    """Wrap _download with retry-on-truncation. Each retry resumes from the
    bytes already on disk via _download's HTTP Range support."""
    last_err: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            _download(url, out_path)
            return
        except (IOError, urllib.error.URLError, TimeoutError) as e:
            last_err = e
            print(f"  [retry {i}/{attempts}] {type(e).__name__}: {e}")
    raise RuntimeError(f"download failed after {attempts} attempts: {url}") from last_err


def fetch_split(split: str, scale: int, root: Path, tmp: Path) -> int:
    print(f"[fetch_div2k] {split} (x{scale}) ->  {root / split}")
    entries = _zips_for(scale)[split]
    total = 0
    for url, inner_subdir, dest_subdir in entries:
        dest_dir = root / dest_subdir
        # Skip if already extracted (file count > 0 is a heuristic).
        if dest_dir.is_dir() and any(p.suffix.lower() == ".png" for p in dest_dir.iterdir()):
            n = sum(1 for p in dest_dir.iterdir() if p.suffix.lower() == ".png")
            print(f"  [skip] {dest_dir}  already has {n} PNGs")
            total += n
            continue
        zip_path = tmp / Path(url).name
        _download_with_retry(url, zip_path)
        n = _extract_zip(zip_path, inner_subdir, dest_dir)
        print(f"  [unzip] {n} images -> {dest_dir}")
        total += n
    print(f"[fetch_div2k] {split}: {total} files")
    return total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch DIV2K HR + LR_bicubic")
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    choices=["train", "val"])
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--tmp", type=Path, default=Path("data/_div2k_tmp"),
                    help="where to stash the .zip files between download + extract")
    ap.add_argument("--keep-zips", action="store_true",
                    help="don't delete the downloaded zips after extracting")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    tmp = args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    print(f"[fetch_div2k] root={root}  tmp={tmp}  scale=x{args.scale}  splits={args.splits}")

    total = 0
    try:
        for split in args.splits:
            total += fetch_split(split, args.scale, root, tmp)
    finally:
        if not args.keep_zips and tmp.is_dir():
            # Remove zips but leave the dir (in case caller wants to re-use it).
            for z in tmp.glob("*.zip"):
                try:
                    z.unlink()
                except OSError:
                    pass

    print(f"[fetch_div2k] done. {total} files in total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
