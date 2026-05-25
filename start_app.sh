#!/usr/bin/env bash
# Start the Super-Resolution Lab demo (Gradio app).
#
# Usage:
#   ./start_app.sh                  # default: 127.0.0.1:7862
#   ./start_app.sh --port 7860      # custom port
#   ./start_app.sh --share          # public Gradio URL (anyone can connect)
#   SR_HOST=0.0.0.0 ./start_app.sh  # LAN-accessible
#
# Works on Linux, macOS, and Windows under Git Bash / WSL.
# Auto-activates .venv or venv if present; otherwise uses system python.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# --- Pick a python: venv > .venv > python on PATH -----------------------------
PYTHON=""
for cand in ".venv/bin/python" ".venv/Scripts/python.exe" \
            "venv/bin/python"  "venv/Scripts/python.exe"; do
  if [ -x "$cand" ]; then PYTHON="$cand"; break; fi
done
if [ -z "$PYTHON" ]; then
  if command -v python >/dev/null 2>&1; then PYTHON="python"
  elif command -v python3 >/dev/null 2>&1; then PYTHON="python3"
  else
    echo "error: no python found (looked in .venv, venv, and PATH)" >&2
    exit 1
  fi
fi

HOST="${SR_HOST:-127.0.0.1}"
PORT="${SR_PORT:-7862}"

# --- Quick preflight ----------------------------------------------------------
"$PYTHON" - <<'PY' || { echo "error: missing dependencies — run: pip install -r requirements.txt" >&2; exit 1; }
import importlib, sys
for m in ("gradio", "torch", "PIL"):
    if importlib.util.find_spec(m) is None:
        sys.exit(f"missing module: {m}")
PY

cat <<EOF
=== Super-Resolution Lab ===
repo    $REPO_ROOT
python  $("$PYTHON" --version 2>&1)
url     http://${HOST}:${PORT}
tip     Ctrl+C to stop · pass --share for a public URL · pass --port N to change port
---
EOF

exec "$PYTHON" app.py --host "$HOST" --port "$PORT" "$@"
