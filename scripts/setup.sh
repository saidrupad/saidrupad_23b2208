#!/usr/bin/env bash
# One-shot setup (Linux / macOS / Git Bash on Windows): venv, dependencies, models, web UI.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
command -v "$PYTHON" >/dev/null || PYTHON=python
"$PYTHON" -m venv .venv
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements-dev.txt
# torch/onnx are only needed once, to convert the LLM to int4 ONNX
"$PY" -m pip install -r requirements-build.txt --extra-index-url https://download.pytorch.org/whl/cpu
"$PY" scripts/download_models.py
"$PY" -m benchmarks.gen_test_media
(cd frontend && npm ci --no-audit --no-fund && npm run build)
echo
echo "Setup complete. Start the server with:"
echo "  $PY -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
echo "and open http://127.0.0.1:8000"
