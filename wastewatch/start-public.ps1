# Run Wastewatch v4 on this PC (GPU) and share it through a Cloudflare quick tunnel.
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\start-public.ps1             # public link
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\start-public.ps1 -LocalOnly  # no tunnel; this PC and the local network (phones)
# Ctrl+C stops the tunnel and the server. Anyone with the link reaches the sign-in page; an account is needed to use it.
param([int]$Port = 8000, [switch]$LocalOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Missing $python (see wastewatch/README.md)." }
if (-not (Test-Path (Join-Path $PSScriptRoot 'web\dist\index.html'))) {
    throw 'Website not built. Run: cd wastewatch\web; node node_modules/expo/bin/cli export -p web'
}
$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) {
    $cloudflared = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
}

$env:PYTHONIOENCODING = 'utf-8'
$hostIp = if ($LocalOnly) { '0.0.0.0' } else { '127.0.0.1' }
$server = Start-Process -FilePath $python -WorkingDirectory $root -PassThru -NoNewWindow -ArgumentList @(
    '-m', 'uvicorn', 'wastewatch.api.app:app', '--app-dir', 'wastewatch/backend', '--host', $hostIp,
    '--port', $Port, '--proxy-headers', '--forwarded-allow-ips', '127.0.0.1')
try {
    $ready = $false
    for ($i = 0; $i -lt 120 -and -not $ready; $i++) {
        Start-Sleep -Seconds 1
        if ($server.HasExited) { throw 'The server stopped during start-up; see the messages above.' }
        try { $ready = (Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/api/health" -TimeoutSec 2).StatusCode -eq 200 } catch {}
    }
    if (-not $ready) { throw 'The server did not answer within 120 seconds.' }
    Write-Host "Local:  http://localhost:$Port" -ForegroundColor Green
    if ($LocalOnly) { Wait-Process -Id $server.Id }
    elseif ($cloudflared) {
        Write-Host 'Opening a Cloudflare quick tunnel; the https://...trycloudflare.com link is printed below.' -ForegroundColor Cyan
        & $cloudflared tunnel --no-autoupdate --url "http://localhost:$Port"
    }
    else { throw 'cloudflared not found (winget install --id Cloudflare.cloudflared) - or use -LocalOnly.' }
}
finally {
    if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force -Confirm:$false }
    Write-Host 'Server stopped.'
}
