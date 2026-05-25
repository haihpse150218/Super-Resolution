"""End-to-end smoke test for the SRCNN training loop on this Windows box.

We can't reliably download DIV2K train (~3.5 GB, ETH connection drops repeatedly
from a home connection), so the real training run goes to Colab/Hetzner.
This script proves the *pipeline* runs end-to-end on the val data we already
have: build dataset + dataloader, model, loss, optimizer, run a few batches,
compute val PSNR, save a checkpoint, load it back.

It does NOT touch the registry — successful training runs go through
`deeplearning/train.py` once real train data is available.

Usage:
    python scripts/smoke_srcnn_train.py                 # 5 batches, CPU
    python scripts/smoke_srcnn_train.py --batches 20    # longer smoke

Output: prints loss curve + val PSNR. Writes nothing to disk (other than a
tmp checkpoint round-tripped in /tmp).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from deeplearning.models.srcnn import build_srcnn   # noqa: E402
from shared import metrics as _metrics              # noqa: E402
from shared.datasets import SRDataset               # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=5,
                    help="number of training mini-batches to run")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hr-patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-limit", type=int, default=5,
                    help="how many val images to evaluate PSNR on (full eval is slow)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[smoke] device={device}  batches={args.batches}  bs={args.batch_size}")

    # --- Build datasets ---------------------------------------------------------
    # Use val both as a fake-train (with random crops + augment) and as val
    # (full images). This isn't a real training methodology — it's just
    # exercising every code path the real train.py will use.
    train_ds = SRDataset("val", scale=4, hr_patch=args.hr_patch, augment=True)
    train_ds.split = "train"                          # trick: hit the train branch in __getitem__
    val_ds = SRDataset("val", scale=4)
    val_subset = Subset(val_ds, list(range(min(args.val_limit, len(val_ds)))))

    print(f"[smoke] fake-train pairs: {len(train_ds)}, val pairs: {len(val_subset)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0)                 # 0 workers for Windows simplicity
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, num_workers=0)

    # --- Model + opt + loss ----------------------------------------------------
    net = build_srcnn(channels=3, scale=4).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    print(f"[smoke] SRCNN params: {sum(p.numel() for p in net.parameters())}")

    # --- Mini training loop -----------------------------------------------------
    net.train()
    t0 = time.time()
    seen = 0
    losses = []
    for batch in train_loader:
        if seen >= args.batches:
            break
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        sr = net(lr)
        loss = loss_fn(sr, hr)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        seen += 1
        print(f"  batch {seen:>2}/{args.batches}  loss={loss.item():.5f}", flush=True)
    print(f"[smoke] train took {time.time() - t0:.1f}s  "
          f"loss: {losses[0]:.5f} -> {losses[-1]:.5f}")

    # --- Val PSNR loop ---------------------------------------------------------
    net.eval()
    total_psnr = 0.0; n = 0
    t0 = time.time()
    with torch.no_grad():
        for batch in val_loader:
            lr = batch["lr"].to(device)
            hr = batch["hr"]
            sr = net(lr).clamp_(0.0, 1.0).cpu()
            for b in range(sr.shape[0]):
                total_psnr += _metrics.psnr(sr[b], hr[b], scale=4)
                n += 1
    val_psnr = total_psnr / max(n, 1)
    print(f"[smoke] val PSNR (random-init SRCNN, n={n}) = {val_psnr:.3f} dB  "
          f"({time.time() - t0:.1f}s)")
    print(f"[smoke] (sanity check: bicubic baseline PSNR on DIV2K val ~26-29 dB; "
          f"random-init SRCNN should be lower because no training signal yet)")

    # --- Checkpoint round-trip --------------------------------------------------
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        ckpt = f.name
    torch.save(net.state_dict(), ckpt)
    net2 = build_srcnn(channels=3, scale=4)
    net2.load_state_dict(torch.load(ckpt, map_location="cpu"))
    Path(ckpt).unlink()
    print(f"[smoke] checkpoint save/load round-trip OK")

    print("[smoke] PIPELINE OK — train.py will work once real DIV2K train data is in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
