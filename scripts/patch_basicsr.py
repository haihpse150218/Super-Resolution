"""Patch basicsr 1.4.2 for torchvision >= 0.17 compatibility.

basicsr/data/degradations.py imports
    `torchvision.transforms.functional_tensor.rgb_to_grayscale`
which was deleted in torchvision 0.17. Any `import basicsr` (and thus our
ESRGAN/RRDBNet code path) crashes until this is fixed.

Idempotent: re-running on an already-patched file is a no-op.

Usage:
    python scripts/patch_basicsr.py            # patch + verify
    python scripts/patch_basicsr.py --check    # just report current state
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path

OLD = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
NEW = (
    "try:\n"
    "    from torchvision.transforms.functional_tensor import rgb_to_grayscale  # tv<0.17\n"
    "except ImportError:\n"
    "    from torchvision.transforms.functional import rgb_to_grayscale         # tv>=0.17"
)


def _find_degradations_py() -> Path:
    spec = importlib.util.find_spec("basicsr")
    if spec is None or spec.origin is None:
        raise FileNotFoundError("basicsr is not installed (pip install basicsr).")
    pkg_root = Path(spec.origin).parent
    target = pkg_root / "data" / "degradations.py"
    if not target.is_file():
        raise FileNotFoundError(f"expected file not found: {target}")
    return target


def _state(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    if "from torchvision.transforms.functional_tensor" in src and "except ImportError" in src:
        return "patched"
    if "from torchvision.transforms.functional_tensor import rgb_to_grayscale" in src:
        return "needs-patch"
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="report state without modifying")
    args = ap.parse_args(argv)

    target = _find_degradations_py()
    state = _state(target)
    print(f"[patch_basicsr] {target} :: {state}")

    if args.check:
        return 0 if state in ("patched", "unknown") else 1

    if state == "patched":
        print("  already patched — nothing to do.")
        return 0
    if state == "unknown":
        print("  unexpected file contents — refusing to patch automatically.", file=sys.stderr)
        return 2

    src = target.read_text(encoding="utf-8")
    new_src = src.replace(OLD, NEW, 1)
    if new_src == src:
        print("  failed to locate the old import (file may have been edited).", file=sys.stderr)
        return 3
    target.write_text(new_src, encoding="utf-8")

    # Verify the patched module imports cleanly
    try:
        if "basicsr.data.degradations" in sys.modules:
            importlib.reload(sys.modules["basicsr.data.degradations"])
        else:
            importlib.import_module("basicsr.data.degradations")
        print("  patched OK; basicsr.data.degradations imports cleanly.")
        return 0
    except Exception as e:
        print(f"  patched but import still fails: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
