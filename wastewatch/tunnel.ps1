# Keeps a Cloudflare quick tunnel to the local server (port 8000) running.
# Quick tunnels can be refused for a while (HTTP 429) and get a new address every time they start:
# this retries every 30 seconds and starts again if the tunnel stops. Stop it with Ctrl+C.
$exe = 'C:\Program Files (x86)\cloudflared\cloudflared.exe'
while ($true) {
    & $exe tunnel --no-autoupdate --url http://localhost:8000
    Write-Host "Tunnel stopped or was refused; retrying in 30 s (Ctrl+C to quit)..."
    Start-Sleep -Seconds 30
}
