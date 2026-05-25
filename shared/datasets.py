"""Dataset loaders for SR train/val/test.

Layout (see CLAUDE.md):

    data/train/{HR, LR_bicubic/X{scale}}        DIV2K train (800)   - fit
    data/val/{HR, LR_bicubic/X{scale}}          DIV2K valid (100)   - select
    data/test/<Set>/{HR, LR_bicubic/X{scale}}   Set5/14/BSD100/Urban100/RealSR

Pairing rule: HR `0001.png` -> LR `0001x{scale}.png`. This matches both the
DIV2K ETH naming and the dump() helper in download_data.sh that lays out HF
benchmark sets.

Public API:

    paths = list_pairs(split, name=None, scale=4)        -> list[(hr, lr)]
    ds    = SRDataset(split, name=None, scale=4, ...)    -> torch Dataset
    ds    = get_split(split, name=None, scale=4, ...)    -> alias for above

`split='test'` requires a `name` (Set5/Set14/BSD100/Urban100/RealSR). The
benchmark sets are TEST-ONLY — they must never be used for training or
checkpoint selection (CLAUDE.md "hard rules").
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


Split = Literal["train", "val", "test"]
TEST_SETS = ("Set5", "Set14", "BSD100", "Urban100", "RealSR")


# -- path resolution ----------------------------------------------------------

def _data_root(custom_root: str | os.PathLike | None = None) -> Path:
    """Resolve data/ — env var DATA_ROOT overrides, else <repo>/data."""
    if custom_root is not None:
        return Path(custom_root)
    env = os.environ.get("DATA_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data"


def split_dirs(split: Split, name: str | None, scale: int,
               root: str | os.PathLike | None = None) -> tuple[Path, Path]:
    """Return (HR_dir, LR_dir) for the given split. Raises if split='test'
    and name is missing (CLAUDE.md hard rule: test sets are explicit)."""
    base = _data_root(root)
    if split == "test":
        if name is None:
            raise ValueError(
                "split='test' requires name= (one of Set5/Set14/BSD100/Urban100/RealSR). "
                "This is the leak guard from CLAUDE.md — there is no default test set."
            )
        sub = base / "test" / name
    elif split in ("train", "val"):
        if name is not None:
            raise ValueError(f"split='{split}' takes no name= (got {name!r}).")
        sub = base / split
    else:
        raise ValueError(f"unknown split '{split}'")
    return sub / "HR", sub / "LR_bicubic" / f"X{scale}"


# -- pairing ------------------------------------------------------------------

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _iter_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in _IMG_EXT)


def _match_lr(hr_path: Path, lr_dir: Path, scale: int) -> Path | None:
    """Pair an HR file with its LR. Tries `<stem>x{scale}.<ext>` first
    (DIV2K / our HF dumper convention), then `<stem>.<ext>` (some sets
    store LR with the same stem)."""
    stem, ext = hr_path.stem, hr_path.suffix
    candidates = [
        lr_dir / f"{stem}x{scale}{ext}",
        lr_dir / f"{stem}x{scale}.png",
        lr_dir / f"{stem}{ext}",
        lr_dir / f"{stem}.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def list_pairs(split: Split, name: str | None = None, scale: int = 4,
               root: str | os.PathLike | None = None,
               *, require_lr: bool = True) -> list[tuple[Path, Path | None]]:
    """List (hr, lr) path pairs for a split.

    require_lr=True (default): raise if any HR has no matching LR. This is
        the safe default — silent mismatches are a top source of bugs.
    require_lr=False: return None for LR when missing, used by the
        degradation pipeline path where LR is generated on-the-fly.
    """
    hr_dir, lr_dir = split_dirs(split, name, scale, root)
    if not hr_dir.is_dir():
        raise FileNotFoundError(
            f"HR directory missing: {hr_dir}\n"
            f"Run download_data.sh on the training box first (see CLAUDE.md)."
        )
    hr_files = _iter_images(hr_dir)
    if not hr_files:
        raise FileNotFoundError(f"No HR images in {hr_dir}")

    pairs: list[tuple[Path, Path | None]] = []
    missing: list[str] = []
    for hr in hr_files:
        lr = _match_lr(hr, lr_dir, scale) if lr_dir.is_dir() else None
        if require_lr and lr is None:
            missing.append(hr.name)
        pairs.append((hr, lr))

    if missing:
        sample = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise FileNotFoundError(
            f"{len(missing)} HR file(s) have no matching LR in {lr_dir}: {sample}\n"
            f"Expected naming: <stem>x{scale}.<ext>. Either re-run download_data.sh "
            f"or set require_lr=False to generate LR on-the-fly via shared.degrade."
        )
    return pairs


# -- transforms ---------------------------------------------------------------

def _to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB uint8 -> float tensor in [0, 1], CHW."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _paired_random_crop(hr: Image.Image, lr: Image.Image, hr_patch: int,
                        scale: int, rng: random.Random
                        ) -> tuple[Image.Image, Image.Image]:
    """Crop matching HR/LR patches. hr_patch must be a multiple of scale."""
    if hr_patch % scale != 0:
        raise ValueError(f"hr_patch ({hr_patch}) must be a multiple of scale ({scale})")
    lr_patch = hr_patch // scale
    lw, lh = lr.size
    if lw < lr_patch or lh < lr_patch:
        raise ValueError(f"LR image {lr.size} smaller than required patch {lr_patch}")
    lx = rng.randint(0, lw - lr_patch)
    ly = rng.randint(0, lh - lr_patch)
    hx, hy = lx * scale, ly * scale
    lr_c = lr.crop((lx, ly, lx + lr_patch, ly + lr_patch))
    hr_c = hr.crop((hx, hy, hx + hr_patch, hy + hr_patch))
    return hr_c, lr_c


def _paired_augment(hr: Image.Image, lr: Image.Image, rng: random.Random
                    ) -> tuple[Image.Image, Image.Image]:
    """h-flip / v-flip / 90-rot — all geometric, applied identically to HR & LR."""
    if rng.random() < 0.5:
        hr = hr.transpose(Image.FLIP_LEFT_RIGHT); lr = lr.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.FLIP_TOP_BOTTOM); lr = lr.transpose(Image.FLIP_TOP_BOTTOM)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.ROTATE_90); lr = lr.transpose(Image.ROTATE_90)
    return hr, lr


# -- Dataset ------------------------------------------------------------------

class SRDataset(Dataset):
    """Generic paired SR dataset.

    Train: returns random HR/LR patch pairs with augmentation.
    Val/Test: returns full HR/LR pairs (one image per index, batch_size=1).

    Items: dict {'hr': tensor[CHW,0-1], 'lr': tensor[CHW,0-1],
                 'hr_path': str, 'lr_path': str}
    """

    def __init__(self, split: Split, name: str | None = None, *,
                 scale: int = 4, hr_patch: int = 128,
                 augment: bool | None = None, seed: int = 0,
                 root: str | os.PathLike | None = None,
                 limit: int | None = None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split '{split}'")
        self.split = split
        self.name = name
        self.scale = scale
        self.hr_patch = hr_patch
        self.augment = (split == "train") if augment is None else augment
        self.pairs = list_pairs(split, name=name, scale=scale, root=root)
        if limit is not None:
            self.pairs = self.pairs[:limit]
        # Per-worker RNG (seeded by index so eval is deterministic but train is varied)
        self._base_seed = seed

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        hr_path, lr_path = self.pairs[idx]
        hr = Image.open(hr_path).convert("RGB")
        lr = Image.open(lr_path).convert("RGB")

        if self.split == "train":
            rng = random.Random(self._base_seed * 100003 + idx)
            hr, lr = _paired_random_crop(hr, lr, self.hr_patch, self.scale, rng)
            if self.augment:
                hr, lr = _paired_augment(hr, lr, rng)

        return {
            "hr": _to_tensor(hr),
            "lr": _to_tensor(lr),
            "hr_path": str(hr_path),
            "lr_path": str(lr_path),
        }


# -- public factory -----------------------------------------------------------

def get_split(split: Split, name: str | None = None, *, scale: int = 4,
              **kwargs) -> SRDataset:
    """Canonical entry point used by train.py / eval.py / classic / infer.

    Examples:
        train = get_split('train', scale=4, hr_patch=128)
        val   = get_split('val',   scale=4)
        test  = get_split('test',  name='Set5', scale=4)
    """
    return SRDataset(split, name=name, scale=scale, **kwargs)
