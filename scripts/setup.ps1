# One-shot setup for Windows PowerShell: venv, dependencies, models, web UI.
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python -m venv .venv
$py = ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements-dev.txt
# torch/onnx are only needed once, to convert the LLM to int4 ONNX
& $py -m pip install -r requirements-build.txt --extra-index-url https://download.pytorch.org/whl/cpu
& $py scripts\download_models.py
& $py -m benchmarks.gen_test_media
Push-Location frontend
npm ci --no-audit --no-fund
npm run build
Pop-Location
Write-Host ""
Write-Host "Setup complete. Start the server with:"
Write-Host "  .venv\Scripts\python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
Write-Host "and open http://127.0.0.1:8000"
