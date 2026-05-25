"""Finalize the half-finished srcnn/v2 checkpoint.

Prior session trained 10 epochs (val PSNR 28.447 dB @ epoch 10, saved as best),
then the process died mid-epoch-11 before writing metrics.json / meta.json /
history.json or registering the version. The weights.pth on disk is the real
best checkpoint, so the cheap path is to finish what's missing rather than
retrain from scratch.

What this script does:
  1. Loads v2/weights.pth into a fresh SRCNN built from v2/config.yaml.
  2. Reconstructs history.json by parsing v2/train.log.
  3. Runs the full test eval (Set5/Set14/BSD100/Urban100) at scale=4 with
     PSNR + SSIM + LPIPS, just like train.py does at the end.
  4. Writes metrics.json + meta.json + history.json into v2/.
  5. Calls registry.register_version with promote=True so srcnn.latest -> v2.

Run from repo root:
    python scripts/finalize_srcnn_v2.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from deeplearning import registry
from deeplearning.models.srcnn import build_srcnn
from shared import metrics as M
from shared.datasets import get_split


CKPT = REPO / "deeplearning" / "checkpoints" / "srcnn" / "v2"


# -- log -> history reconstruction --------------------------------------------

_RE_ITER = re.compile(
    r"^\S+ \S+ \| INFO \| epoch\s+(\d+)/(\d+)\s+iter\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+lr=([0-9.eE+-]+)"
)
_RE_VAL = re.compile(
    r"^(\S+ \S+) \| INFO \| \[val\] epoch\s+(\d+)\s+PSNR=([0-9.]+)dB"
)


def reconstruct_history(log_path: Path) -> tuple[list[dict], int, float]:
    """Parse train.log to recover per-epoch records. Returns (history, best_epoch, best_psnr)."""
    text = log_path.read_text(encoding="utf-8").splitlines()
    # last iter loss / lr per epoch
    last_iter: dict[int, dict] = {}
    val_psnr: dict[int, float] = {}
    for line in text:
        m = _RE_ITER.match(line)
        if m:
            ep = int(m.group(1))
            last_iter[ep] = {"loss": float(m.group(5)),
                             "lr": float(m.group(6)),
                             "iter_done": int(m.group(3)),
                             "iter_total": int(m.group(4))}
            continue
        m = _RE_VAL.match(line)
        if m:
            val_psnr[int(m.group(2))] = float(m.group(3))

    # Only include completed epochs (iter_done == iter_total).
    completed = sorted([ep for ep, rec in last_iter.items()
                        if rec["iter_done"] == rec["iter_total"]])
    history = []
    for ep in completed:
        rec = {"epoch": ep,
               "loss": last_iter[ep]["loss"],
               "lr": last_iter[ep]["lr"]}
        if ep in val_psnr:
            rec["val_psnr"] = val_psnr[ep]
        history.append(rec)

    if not val_psnr:
        raise RuntimeError("no [val] entries found in train.log — cannot determine best epoch")
    best_epoch = max(val_psnr, key=val_psnr.get)
    return history, best_epoch, val_psnr[best_epoch]


# -- final eval ---------------------------------------------------------------

@torch.no_grad()
def eval_test_set(net, set_name: str, scale: int,
                  device: torch.device, lpips_net: str) -> dict:
    ds = get_split("test", name=set_name, scale=scale)
    pairs = []
    for i in range(len(ds)):
        item = ds[i]
        lr = item["lr"].unsqueeze(0).to(device)
        sr = net.infer(lr).squeeze(0).cpu()
        pairs.append((sr, item["hr"]))
    return M.evaluate_pairs(pairs, scale=scale,
                            metrics=("psnr", "ssim", "lpips"),
                            lpips_net=lpips_net,
                            device=device,
                            progress=False)


def main() -> int:
    cfg = yaml.safe_load((CKPT / "config.yaml").read_text(encoding="utf-8"))
    scale = int(cfg["scale"])
    mcfg = {k: v for k, v in cfg["model"].items() if k != "name"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finalize] device={device}, scale=x{scale}")

    # 1. Build + load model
    net = build_srcnn(scale=scale, **mcfg).to(device)
    sd = torch.load(CKPT / "weights.pth", map_location=device)
    net.load_state_dict(sd, strict=True)
    net.eval()
    print(f"[finalize] loaded weights ({sum(p.numel() for p in net.parameters()):,} params)")

    # 2. History reconstruction
    history, best_epoch, best_val_psnr = reconstruct_history(CKPT / "train.log")
    print(f"[finalize] reconstructed history: {len(history)} completed epochs, "
          f"best val PSNR={best_val_psnr:.3f}dB @ epoch {best_epoch}")

    # 3. Test eval
    test_results: dict[str, dict] = {}
    lpips_net = cfg["eval"].get("lpips_net", "alex")
    for name in cfg["eval"]["test_sets"]:
        t0 = time.time()
        try:
            r = eval_test_set(net, name, scale, device, lpips_net)
            test_results[name] = {k: v for k, v in r.items() if k != "n"}
            print(f"[finalize] {name:9s} ({r['n']:3d} imgs, {time.time()-t0:.1f}s)  "
                  + "  ".join(f"{k.upper()}={v:.4f}" for k, v in test_results[name].items()))
        except FileNotFoundError as e:
            print(f"[finalize] {name}: skipped ({e})")

    # 4. Write artifacts
    headline = {m: {s: r[m] for s, r in test_results.items() if m in r}
                for m in ("psnr", "ssim", "lpips")}

    (CKPT / "metrics.json").write_text(json.dumps({
        "scale": scale,
        "val_psnr": best_val_psnr,
        "best_epoch": best_epoch,
        "test": test_results,
    }, indent=2))

    (CKPT / "meta.json").write_text(json.dumps({
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": None,
        "scale": scale,
        "train_set": "DIV2K_train",
        "epochs_actually_completed": len(history),
        "epochs_in_config": int(cfg["train"]["epochs"]),
        "seed": int(cfg["train"].get("seed", 42)),
        "notes": "10-epoch CPU train (run died mid-epoch-11); finalized retroactively",
        "interrupted_at_epoch": 11,
        "best_epoch": best_epoch,
    }, indent=2))

    (CKPT / "history.json").write_text(json.dumps(history, indent=2))

    # 5. Register + promote
    version = registry.register_version(
        "srcnn",
        metrics=headline,
        version="v2",
        notes="10 epochs CPU DIV2K_train (v2 finalized from interrupted run)",
        promote=True,
        extra={"best_epoch": best_epoch, "val_psnr": best_val_psnr},
    )
    print(f"[finalize] registered srcnn/{version} as latest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
