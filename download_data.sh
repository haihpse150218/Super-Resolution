#!/usr/bin/env bash
# download_data.sh — fetch SR datasets and lay them out as train / val / test (x4).
# Run on the training box (Hetzner/Colab) where ETH + HuggingFace are reachable.
#
# Layout produced:
#   data/train/{HR, LR_bicubic/X4}     <- DIV2K train  (800)  [fit weights]
#   data/val/{HR, LR_bicubic/X4}       <- DIV2K valid  (100)  [model selection]
#   data/test/<Set>/{HR, LR_bicubic/X4} <- Set5/Set14/BSD100/Urban100  [final eval ONLY]
#
# Usage:
#   bash download_data.sh            # full: DIV2K (ETH) -> train/val ; benchmarks (HF) -> test
#   SCALE=2 bash download_data.sh    # change scale factor (default 4)
#   bash download_data.sh --hf-only  # skip ETH wget, pull DIV2K too from HuggingFace
set -euo pipefail

SCALE="${SCALE:-4}"
ROOT="${ROOT:-data}"
BASE="http://data.vision.ee.ethz.ch/cvl/DIV2K"
HF_ONLY=0
[[ "${1:-}" == "--hf-only" ]] && HF_ONLY=1

mkdir -p "$ROOT"/{train,val,test}

dl() {  # dl <url> <outfile> — resumable, skip if present
  local url="$1" out="$2"
  if [[ -f "$out" ]]; then echo "  ✓ $out (cached)"; return; fi
  echo "  ↓ $url"; wget -c -q --show-progress "$url" -O "$out"
}

# place_dir <src_glob_dir> <dest_dir> — move extracted folder contents into dest
place() { mkdir -p "$2"; mv "$1"/* "$2"/ 2>/dev/null || true; rmdir "$1" 2>/dev/null || true; }

# ---------------------------------------------------------------------------
# Route B: DIV2K from ETH -> data/train, data/val
# ---------------------------------------------------------------------------
if [[ "$HF_ONLY" -eq 0 ]]; then
  echo "[1/3] DIV2K (scale x$SCALE) from ETH -> train/ + val/ ..."
  TMP="$ROOT/_div2k_tmp"; mkdir -p "$TMP"; pushd "$TMP" >/dev/null
  dl "$BASE/DIV2K_train_HR.zip"                   "DIV2K_train_HR.zip"
  dl "$BASE/DIV2K_valid_HR.zip"                   "DIV2K_valid_HR.zip"
  dl "$BASE/DIV2K_train_LR_bicubic_X${SCALE}.zip" "DIV2K_train_LR_bicubic_X${SCALE}.zip"
  dl "$BASE/DIV2K_valid_LR_bicubic_X${SCALE}.zip" "DIV2K_valid_LR_bicubic_X${SCALE}.zip"
  # Tier 2 harder track (uncomment):
  # dl "$BASE/DIV2K_train_LR_unknown_X${SCALE}.zip" "DIV2K_train_LR_unknown_X${SCALE}.zip"
  for z in *.zip; do echo "  unzip $z"; unzip -n -q "$z"; done
  popd >/dev/null

  # reorganize extracted folders into train/val
  place "$TMP/DIV2K_train_HR"                       "$ROOT/train/HR"
  place "$TMP/DIV2K_train_LR_bicubic/X${SCALE}"     "$ROOT/train/LR_bicubic/X${SCALE}"
  place "$TMP/DIV2K_valid_HR"                       "$ROOT/val/HR"
  place "$TMP/DIV2K_valid_LR_bicubic/X${SCALE}"     "$ROOT/val/LR_bicubic/X${SCALE}"
  rm -rf "$TMP/DIV2K_train_LR_bicubic" "$TMP/DIV2K_valid_LR_bicubic" "$TMP"
  echo "  ✓ train=$(ls $ROOT/train/HR | wc -l) imgs, val=$(ls $ROOT/val/HR | wc -l) imgs"
else
  echo "[1/3] Skipping ETH (--hf-only); DIV2K will come from HF below."
fi

# ---------------------------------------------------------------------------
# Route A: benchmark TEST sets via HuggingFace (auto HR-LR pairs)
# ---------------------------------------------------------------------------
echo "[2/3] Benchmark TEST sets (Set5/Set14/BSD100/Urban100) via HuggingFace ..."
HF_DIV2K="$HF_ONLY" python3 - "$SCALE" "$ROOT" <<'PY'
import sys, os, shutil
scale, root = sys.argv[1], sys.argv[2]
cfg = f"bicubic_x{scale}"
try:
    from datasets import load_dataset
except ImportError:
    sys.exit("  ! pip install datasets  (then re-run)")

def dump(ds, dst, scale):
    hr_dir = os.path.join(dst, "HR"); lr_dir = os.path.join(dst, f"LR_bicubic/X{scale}")
    os.makedirs(hr_dir, exist_ok=True); os.makedirs(lr_dir, exist_ok=True)
    for i, it in enumerate(ds):
        shutil.copy(it["hr"], os.path.join(hr_dir, f"{i:04d}.png"))
        shutil.copy(it["lr"], os.path.join(lr_dir, f"{i:04d}x{scale}.png"))
    return len(ds)

# NOTE: eugenesiow stores benchmark sets under the HF 'validation' split —
# that is an HF naming quirk; semantically these are our TEST sets.
for name in ["Set5", "Set14", "BSD100", "Urban100"]:
    print(f"  ↓ eugenesiow/{name} [{cfg}] -> test/{name}")
    n = dump(load_dataset(f"eugenesiow/{name}", cfg, split="validation"),
             os.path.join(root, "test", name), scale)
    print(f"    → {n} pairs")

# If --hf-only, also pull DIV2K train/valid from HF into train/ and val/
if os.environ.get("HF_DIV2K") == "1":
    print("  ↓ eugenesiow/Div2k -> train/ + val/")
    dump(load_dataset("eugenesiow/Div2k", cfg, split="train"),      os.path.join(root, "train"), scale)
    dump(load_dataset("eugenesiow/Div2k", cfg, split="validation"), os.path.join(root, "val"),   scale)
print("  ✓ test sets ready")
PY

echo "[3/3] Done. Final layout under '$ROOT/':"
echo "  train/{HR, LR_bicubic/X${SCALE}}   (DIV2K train — fit)"
echo "  val/{HR, LR_bicubic/X${SCALE}}     (DIV2K valid — model selection)"
echo "  test/<Set>/{HR, LR_bicubic/X${SCALE}}  (Set5/Set14/BSD100/Urban100 — final eval ONLY)"
