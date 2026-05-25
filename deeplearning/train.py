"""Train an SR model.

Workflow (CLAUDE.md "model versioning — RULE, not optional"):
    1. registry.new_run(model) reserves checkpoints/<model>/vN/
    2. Freeze a copy of the resolved config into vN/config.yaml.
    3. Train, validate on data/val/ (DIV2K valid). Keep best-on-val weights.pth.
    4. Final eval on data/test/<Set>/ for each test set in eval.test_sets.
    5. Write metrics.json + meta.json + train.log into vN/.
    6. registry.register_version(...) — promotes vN to latest unless --no-promote.

Usage:
    python -m deeplearning.train --config deeplearning/configs/srcnn.yaml
    python -m deeplearning.train --config ... --no-promote --notes "lr sweep, lr=2e-4"
    python -m deeplearning.train --config ... --epochs 10        # override quickly
    python -m deeplearning.train --config ... --device cpu       # smoke test
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# Make `python deeplearning/train.py` work in addition to `-m deeplearning.train`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deeplearning import registry                          # noqa: E402
from deeplearning.models.srcnn import build_srcnn          # noqa: E402
from shared import metrics as _metrics                     # noqa: E402
from shared.datasets import get_split                      # noqa: E402


# -- utilities ----------------------------------------------------------------

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        return out or None
    except Exception:
        return None


def _build_logger(log_path: Path) -> logging.Logger:
    log = logging.getLogger("sr.train")
    log.setLevel(logging.INFO)
    # Reset handlers in case train() is re-entered in the same process
    for h in list(log.handlers):
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt); log.addHandler(fh)
    return log


def _build_model(cfg: dict) -> torch.nn.Module:
    name = cfg["model"]["name"]
    scale = cfg["scale"]
    mcfg = {k: v for k, v in cfg["model"].items() if k != "name"}
    if name == "srcnn":
        return build_srcnn(scale=scale, **mcfg)
    raise ValueError(f"unsupported model '{name}' — only srcnn is wired up in train.py")


def _build_loss(name: str) -> torch.nn.Module:
    name = name.lower()
    if name == "l1":
        return torch.nn.L1Loss()
    if name in ("l2", "mse"):
        return torch.nn.MSELoss()
    raise ValueError(f"unknown loss '{name}'")


def _build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    name = t.get("optimizer", "adam").lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=float(t["lr"]),
                                betas=tuple(t.get("betas", (0.9, 0.999))),
                                weight_decay=float(t.get("weight_decay", 0.0)))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=float(t["lr"]),
                                 betas=tuple(t.get("betas", (0.9, 0.999))),
                                 weight_decay=float(t.get("weight_decay", 0.0)))
    if name == "sgd":
        return torch.optim.SGD(params, lr=float(t["lr"]),
                               momentum=float(t.get("momentum", 0.9)),
                               weight_decay=float(t.get("weight_decay", 0.0)))
    raise ValueError(f"unknown optimizer '{name}'")


def _build_scheduler(opt, cfg: dict):
    s = cfg["train"].get("scheduler")
    if not s:
        return None
    t = s.get("type", "cosine").lower()
    if t == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=int(s.get("T_max", cfg["train"]["epochs"])),
            eta_min=float(s.get("eta_min", 0.0)))
    if t == "step":
        return torch.optim.lr_scheduler.StepLR(
            opt, step_size=int(s["step_size"]), gamma=float(s.get("gamma", 0.5)))
    if t == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=list(s["milestones"]), gamma=float(s.get("gamma", 0.5)))
    raise ValueError(f"unknown scheduler '{t}'")


# -- val / final eval ---------------------------------------------------------

@torch.no_grad()
def _eval_psnr(net: torch.nn.Module, loader: DataLoader, scale: int,
               device: torch.device) -> float:
    """Cheap PSNR-only loop for val/early-stop. Full metrics happen at the end."""
    net.eval()
    total = 0.0; n = 0
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"]                                  # keep on CPU for metrics
        sr = net(lr).clamp_(0.0, 1.0).cpu()
        # Iterate the batch (val loader uses batch_size=1 by convention, but be safe)
        for b in range(sr.shape[0]):
            total += _metrics.psnr(sr[b], hr[b], scale=scale)
            n += 1
    return total / max(n, 1)


@torch.no_grad()
def _eval_test_set(net: torch.nn.Module, set_name: str, scale: int,
                   device: torch.device, metric_names: tuple[str, ...],
                   lpips_net: str) -> dict[str, float]:
    ds = get_split("test", name=set_name, scale=scale)
    pairs = []
    for i in range(len(ds)):
        item = ds[i]
        lr = item["lr"].unsqueeze(0).to(device, non_blocking=True)
        sr = net(lr).clamp_(0.0, 1.0).squeeze(0).cpu()
        pairs.append((sr, item["hr"]))
    return _metrics.evaluate_pairs(pairs, scale=scale, metrics=metric_names,
                                   lpips_net=lpips_net,
                                   device=device if "lpips" in metric_names else None,
                                   progress=False)


# -- main training loop -------------------------------------------------------

def train(cfg: dict, ckpt_dir: Path, *, device: torch.device,
          notes: str, promote: bool) -> dict[str, Any]:
    log = _build_logger(ckpt_dir / "train.log")
    _set_seed(int(cfg["train"].get("seed", 42)))

    # --- data ---------------------------------------------------------------
    scale = int(cfg["scale"])
    data_root = cfg.get("data", {}).get("root")
    train_ds = get_split("train", scale=scale,
                         hr_patch=int(cfg["data"]["hr_patch"]),
                         seed=int(cfg["train"].get("seed", 42)),
                         root=data_root)
    val_ds = get_split("val", scale=scale, root=data_root)
    log.info(f"train pairs = {len(train_ds)}, val pairs = {len(val_ds)}, scale = x{scale}")

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
        drop_last=True, persistent_workers=cfg["data"].get("num_workers", 4) > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=2, pin_memory=True)

    # --- model + opt --------------------------------------------------------
    net = _build_model(cfg).to(device)
    loss_fn = _build_loss(cfg["train"]["loss"])
    opt = _build_optimizer(net.parameters(), cfg)
    sched = _build_scheduler(opt, cfg)

    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    grad_clip = cfg["train"].get("grad_clip")

    epochs = int(cfg["train"]["epochs"])
    val_every = int(cfg["train"].get("val_every", 1))
    log_interval = int(cfg["train"].get("log_interval", 50))

    best_psnr = float("-inf")
    best_epoch = -1
    history: list[dict] = []
    t0 = time.time()
    log.info(f"starting training: epochs={epochs}, device={device}, amp={amp}")

    for epoch in range(1, epochs + 1):
        net.train()
        running = 0.0; iters = 0; ep_t0 = time.time()
        for it, batch in enumerate(train_loader, 1):
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                sr = net(lr)
                loss = loss_fn(sr, hr)

            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), float(grad_clip))
            scaler.step(opt)
            scaler.update()

            running += loss.item(); iters += 1
            if it % log_interval == 0:
                log.info(f"epoch {epoch:>3}/{epochs}  iter {it:>5}/{len(train_loader)}  "
                         f"loss={running/iters:.5f}  lr={opt.param_groups[0]['lr']:.2e}")

        if sched is not None:
            sched.step()

        record = {"epoch": epoch, "loss": running / max(iters, 1),
                  "lr": opt.param_groups[0]["lr"],
                  "epoch_time_s": round(time.time() - ep_t0, 2)}

        if epoch % val_every == 0:
            val_psnr = _eval_psnr(net, val_loader, scale=scale, device=device)
            record["val_psnr"] = val_psnr
            improved = val_psnr > best_psnr
            log.info(f"[val] epoch {epoch:>3}  PSNR={val_psnr:.3f}dB"
                     f"  {'(new best)' if improved else f'(best {best_psnr:.3f}@{best_epoch})'}")
            if improved:
                best_psnr = val_psnr
                best_epoch = epoch
                torch.save(net.state_dict(), ckpt_dir / "weights.pth")

        history.append(record)

    torch.save(net.state_dict(), ckpt_dir / "last.pth")
    train_time_s = round(time.time() - t0, 1)
    log.info(f"training done in {train_time_s}s; best val PSNR={best_psnr:.3f} @ epoch {best_epoch}")

    # --- final test eval (load BEST, not last) -----------------------------
    if (ckpt_dir / "weights.pth").exists():
        net.load_state_dict(torch.load(ckpt_dir / "weights.pth", map_location=device))
    metric_names = tuple(cfg["eval"].get("metrics", ("psnr", "ssim", "lpips")))
    lpips_net = cfg["eval"].get("lpips_net", "alex")
    test_results: dict[str, dict[str, float]] = {}
    for set_name in cfg["eval"]["test_sets"]:
        try:
            r = _eval_test_set(net, set_name, scale, device, metric_names, lpips_net)
            test_results[set_name] = {k: v for k, v in r.items() if k != "n"}
            log.info(f"[test] {set_name}: " +
                     "  ".join(f"{k.upper()}={v:.4f}" for k, v in test_results[set_name].items()))
        except FileNotFoundError as e:
            log.warning(f"[test] {set_name}: skipped ({e})")

    # --- write the immutable artifacts --------------------------------------
    headline = {m: {s: r[m] for s, r in test_results.items() if m in r}
                for m in metric_names}
    (ckpt_dir / "metrics.json").write_text(json.dumps({
        "scale": scale, "val_psnr": best_psnr, "best_epoch": best_epoch,
        "test": test_results,
    }, indent=2))
    (ckpt_dir / "meta.json").write_text(json.dumps({
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "scale": scale,
        "train_set": "DIV2K_train",
        "epochs": epochs,
        "seed": int(cfg["train"].get("seed", 42)),
        "notes": notes,
        "train_time_s": train_time_s,
    }, indent=2))
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))

    # --- registry ----------------------------------------------------------
    registry.register_version(cfg["model"]["name"], metrics=headline,
                              version=ckpt_dir.name, notes=notes,
                              promote=promote,
                              extra={"best_epoch": best_epoch, "val_psnr": best_psnr})
    log.info(f"registered {cfg['model']['name']}/{ckpt_dir.name}"
             f"  promoted_to_latest={promote}")

    return {"version": ckpt_dir.name, "best_psnr": best_psnr, "test": test_results}


# -- CLI ----------------------------------------------------------------------

def _load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = copy.deepcopy(cfg)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train an SR model (registry-aware)")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--device", default=None,
                    help="cuda | cpu | cuda:0 ... default = cuda if available")
    ap.add_argument("--notes", default=None, help="override the config's 'notes' field")
    ap.add_argument("--no-promote", action="store_true",
                    help="register the new version but DON'T move 'latest' to it")
    # Quick overrides
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = _apply_overrides(_load_cfg(args.config), args)
    notes = args.notes if args.notes is not None else cfg.get("notes", "")
    model_name = cfg["model"]["name"]

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    version, ckpt_dir = registry.new_run(model_name)
    print(f"[train] reserved {model_name}/{version} -> {ckpt_dir}")
    # Persist the config snapshot immediately so a crash still leaves a trail
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    try:
        result = train(cfg, ckpt_dir, device=device, notes=notes,
                       promote=not args.no_promote)
        print(f"[train] done. version={result['version']}  best_val_psnr={result['best_psnr']:.3f}")
        return 0
    except Exception:
        # On failure, keep the partial dir but rename it to _failed_ so a
        # subsequent run reserves a fresh vN.
        failed_name = f"_failed_{ckpt_dir.name}_{int(time.time())}"
        shutil.move(str(ckpt_dir), str(ckpt_dir.parent / failed_name))
        print(f"[train] FAILED — moved partial artifacts to {failed_name}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
