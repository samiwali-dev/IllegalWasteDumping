# Start the Wastewatch v4 server on this PC.
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1            # http://localhost:8100
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1 -Port 8200
# Labelling page: http://localhost:<port>/label/
param([int]$Port = 8100)
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $root
& $python -m uvicorn wastewatch.api.app:app --app-dir wastewatch/backend --host 127.0.0.1 --port $Port --proxy-headers
