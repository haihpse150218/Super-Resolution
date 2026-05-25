"""Model version registry — the source of truth for trained checkpoints.

Rules (CLAUDE.md):
  * Every training run reserves a NEW immutable version dir checkpoints/<model>/vN/.
  * A version dir is FROZEN once written — never overwrite.
  * `registry.json` at the repo root records each model's `latest` pointer
    and per-version headline metrics. All default code (infer.py / eval.py /
    app.py) resolves to `latest` unless --version vN is passed.
  * Resolution order: explicit version -> registry.json[model].latest ->
    newest dir on disk.

Python API:
    v, ckpt_dir = new_run("srcnn")
    register_version("srcnn", metrics={...}, version=v, notes="more epochs")
    set_latest("srcnn", "v2")          # rollback
    ckpt_dir = resolve("srcnn")         # or resolve("srcnn", "v1")
    info     = list_models()

CLI:
    python -m deeplearning.registry list
    python -m deeplearning.registry resolve srcnn [--version v2]
    python -m deeplearning.registry set-latest srcnn v2
    python -m deeplearning.registry promote srcnn v3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path

# Repo root = parent of deeplearning/
REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "registry.json"
CKPT_ROOT = REPO_ROOT / "deeplearning" / "checkpoints"

_VERSION_RE = re.compile(r"^v(\d+)$")


# -- registry.json I/O --------------------------------------------------------

def _load() -> dict:
    if not REGISTRY_PATH.exists():
        return {}
    with REGISTRY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, REGISTRY_PATH)


# -- helpers ------------------------------------------------------------------

def _model_dir(model: str) -> Path:
    return CKPT_ROOT / model


def _existing_versions(model: str) -> list[str]:
    """List vN dirs on disk, sorted numerically ascending."""
    d = _model_dir(model)
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        if not p.is_dir():
            continue
        m = _VERSION_RE.match(p.name)
        if m:
            out.append((int(m.group(1)), p.name))
    out.sort()
    return [name for _, name in out]


def _next_version(model: str) -> str:
    """vN+1 where N = max(disk versions, registered versions)."""
    data = _load()
    nums = [int(_VERSION_RE.match(v).group(1)) for v in _existing_versions(model)]
    if model in data:
        for v in data[model].get("versions", {}):
            m = _VERSION_RE.match(v)
            if m:
                nums.append(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    return f"v{nxt}"


# -- public API ---------------------------------------------------------------

def new_run(model: str) -> tuple[str, Path]:
    """Reserve the next vN and create its directory. Returns (version, dir).

    The directory is created here so concurrent runs cannot reserve the same
    number — first to mkdir wins. Train.py should then write
    weights.pth / config.yaml / metrics.json / train.log / meta.json into it.
    """
    if not model or "/" in model or model.startswith("."):
        raise ValueError(f"invalid model name: {model!r}")

    while True:
        v = _next_version(model)
        ckpt_dir = _model_dir(model) / v
        try:
            ckpt_dir.mkdir(parents=True, exist_ok=False)
            return v, ckpt_dir
        except FileExistsError:
            # race: another process took this number — try again
            continue


def register_version(model: str, *, metrics: dict | None = None,
                     version: str | None = None, notes: str = "",
                     promote: bool = True, extra: dict | None = None) -> str:
    """Record a (model, version) in registry.json. Promotes to latest by default.

    metrics: nested dict like {'psnr': {'Set5': 30.1}, 'ssim': {...}, 'lpips': {...}}
    extra:   any additional fields (e.g. {'pretrained_from': URL})
    """
    if version is None:
        # Caller didn't reserve — pick the newest on disk for this model
        existing = _existing_versions(model)
        if not existing:
            raise RuntimeError(
                f"no checkpoint dirs found for '{model}'; call new_run() first.")
        version = existing[-1]

    ckpt_dir = _model_dir(model) / version
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"version dir missing: {ckpt_dir} — call new_run() first.")

    data = _load()
    entry = data.setdefault(model, {"latest": None, "versions": {}})
    if version in entry["versions"]:
        # Allow re-registering only if metrics weren't filled yet; otherwise
        # this is an attempt to mutate a frozen version — refuse.
        prev = entry["versions"][version]
        if prev.get("metrics") and metrics:
            raise RuntimeError(
                f"{model}/{version} already registered with metrics — "
                f"version dirs are FROZEN (CLAUDE.md rule). Bump to a new vN.")

    record = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
    }
    if metrics:
        record["metrics"] = metrics
    if extra:
        record.update(extra)
    entry["versions"][version] = record

    if promote or entry.get("latest") is None:
        entry["latest"] = version

    _save(data)
    return version


def set_latest(model: str, version: str) -> None:
    """Move the 'latest' pointer for `model` to `version`. Used for rollback."""
    if not _VERSION_RE.match(version):
        raise ValueError(f"expected vN form, got {version!r}")
    data = _load()
    if model not in data or version not in data[model].get("versions", {}):
        ckpt_dir = _model_dir(model) / version
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(
                f"{model}/{version} not in registry and not on disk")
        # Allow setting latest to an unregistered but on-disk version
        data.setdefault(model, {"latest": None, "versions": {}})
        data[model]["versions"].setdefault(version, {
            "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "notes": "discovered-on-disk",
        })
    data[model]["latest"] = version
    _save(data)


def resolve(model: str, version: str | None = None) -> Path:
    """Return the checkpoint dir for (model, version).

    Resolution order:
      1. explicit `version` arg (if given)
      2. registry.json[model].latest
      3. newest vN directory on disk
    """
    if version is not None:
        if not _VERSION_RE.match(version):
            raise ValueError(f"expected vN, got {version!r}")
        d = _model_dir(model) / version
        if not d.is_dir():
            raise FileNotFoundError(d)
        return d

    data = _load()
    latest = data.get(model, {}).get("latest")
    if latest:
        d = _model_dir(model) / latest
        if d.is_dir():
            return d
        # Stale pointer — fall through to disk scan
    existing = _existing_versions(model)
    if not existing:
        raise FileNotFoundError(
            f"no checkpoints for '{model}' under {_model_dir(model)}")
    return _model_dir(model) / existing[-1]


def list_models() -> dict:
    """Return a snapshot of registry.json (plus on-disk versions not yet registered)."""
    data = _load()
    snapshot = {}
    seen = set()
    # Registered
    for model, entry in data.items():
        snapshot[model] = {
            "latest": entry.get("latest"),
            "versions": dict(entry.get("versions", {})),
        }
        seen.add(model)
    # Plus any on-disk models with no registry entries
    if CKPT_ROOT.is_dir():
        for d in CKPT_ROOT.iterdir():
            if d.is_dir() and d.name not in seen:
                vs = _existing_versions(d.name)
                if vs:
                    snapshot[d.name] = {
                        "latest": None,
                        "versions": {v: {"notes": "(unregistered)"} for v in vs},
                    }
    return snapshot


# -- CLI ----------------------------------------------------------------------

def _fmt_metrics(m: dict | None) -> str:
    if not m:
        return ""
    parts = []
    for metric_name, by_set in m.items():
        if isinstance(by_set, dict):
            inner = " ".join(f"{k}={v:.3f}" for k, v in by_set.items()
                             if isinstance(v, (int, float)))
            parts.append(f"{metric_name}[{inner}]")
        elif isinstance(by_set, (int, float)):
            parts.append(f"{metric_name}={by_set:.3f}")
    return "  " + "  ".join(parts) if parts else ""


def _cmd_list(_args) -> int:
    snap = list_models()
    if not snap:
        print("(no models registered — train one or register a pretrained checkpoint)")
        return 0
    for model, info in snap.items():
        print(f"{model}  (latest={info['latest']})")
        for v, rec in info["versions"].items():
            marker = " *" if v == info["latest"] else "  "
            notes = rec.get("notes", "")
            print(f" {marker} {v}  {rec.get('date', '')}  {notes}{_fmt_metrics(rec.get('metrics'))}")
    return 0


def _cmd_resolve(args) -> int:
    print(resolve(args.model, args.version))
    return 0


def _cmd_set_latest(args) -> int:
    set_latest(args.model, args.version)
    print(f"{args.model}.latest -> {args.version}")
    return 0


def _cmd_promote(args) -> int:                       # alias of set-latest
    return _cmd_set_latest(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Model version registry")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list").set_defaults(func=_cmd_list)

    p_res = sub.add_parser("resolve", help="print checkpoint dir for (model, [version])")
    p_res.add_argument("model")
    p_res.add_argument("--version", default=None)
    p_res.set_defaults(func=_cmd_resolve)

    p_sl = sub.add_parser("set-latest", help="move latest pointer (rollback)")
    p_sl.add_argument("model"); p_sl.add_argument("version")
    p_sl.set_defaults(func=_cmd_set_latest)

    p_pr = sub.add_parser("promote", help="alias of set-latest")
    p_pr.add_argument("model"); p_pr.add_argument("version")
    p_pr.set_defaults(func=_cmd_promote)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
