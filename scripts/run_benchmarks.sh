#!/usr/bin/env bash
# Runs every benchmark against a freshly started local server; results go to benchmarks/results/.
#   bash scripts/run_benchmarks.sh [label]
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=${1:-local-cpu}
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python
"$PY" -m benchmarks.bench_vad   --label "$LABEL"            # offline (no server needed)
"$PY" -m benchmarks.bench_video --label "$LABEL" --caption  # offline
bash scripts/restart_server.sh
"$PY" -m benchmarks.bench_transport --label "$LABEL"
"$PY" -m benchmarks.bench_ttfab     --label "$LABEL" --runs 30
bash scripts/restart_server.sh
"$PY" -m benchmarks.bench_bargein   --label "$LABEL" --runs 20 --echo-runs 10
"$PY" -m benchmarks.bench_bargein   --label "${LABEL}-doubletalk" --runs 10 --echo-runs 0 --double-talk-db -20
"$PY" -m benchmarks.bench_multiturn --label "$LABEL" --repeats 3
"$PY" -m benchmarks.report
