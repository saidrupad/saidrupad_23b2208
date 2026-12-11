#!/usr/bin/env bash
# Dev helper: (re)start the backend in the background and wait until models are loaded.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
if command -v powershell >/dev/null 2>&1; then
  powershell -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*uvicorn backend.app.main*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
else
  pkill -f "uvicorn backend.app.main" || true
fi
sleep 1
nohup "$PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port "${PORT:-8000}" > server.log 2>&1 &
for i in $(seq 1 90); do
  sleep 2
  s=$(curl -s "localhost:${PORT:-8000}/api/health")
  case "$s" in *'"status":"ready"'*) echo "server ready"; exit 0;; *'"status":"error"'*) echo "$s"; exit 1;; esac
done
echo "timeout waiting for server"; exit 1
