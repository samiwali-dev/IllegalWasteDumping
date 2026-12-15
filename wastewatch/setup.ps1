# One-time setup after cloning: makes .venv in the repository root and installs everything the server needs.
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\setup.ps1          # NVIDIA GPU if one is found, else CPU
#   powershell -ExecutionPolicy Bypass -File .\wastewatch\setup.ps1 -Cpu     # force the CPU build of PyTorch
# Then start it with: powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1   (http://localhost:8100)
param([switch]$Cpu)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'

function Invoke-Checked([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE): $exe $($arguments -join ' ')" }
}

if (-not (Test-Path $python)) {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) { $base = @('py', '-3.13') } else { $base = @('python') }
    Write-Host "Creating $venv ..."
    Invoke-Checked $base[0] (@($base | Select-Object -Skip 1) + @('-m', 'venv', $venv))
}
$version = & $python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$version -lt [version]'3.11') { throw "Python $version is too old: install Python 3.13 (tested) from python.org." }

Invoke-Checked $python @('-m', 'pip', 'install', '--upgrade', 'pip')

# PyTorch first, so the requirements below keep this build instead of pulling the default one.
$gpu = -not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$index = if ($gpu) { 'https://download.pytorch.org/whl/cu130' } else { 'https://download.pytorch.org/whl/cpu' }
Write-Host ("Installing PyTorch for " + $(if ($gpu) { 'NVIDIA GPU (CUDA 13.0)' } else { 'CPU' }) + ' ...')
Invoke-Checked $python @('-m', 'pip', 'install', 'torch==2.11.0', 'torchvision==0.26.0', '--index-url', $index)

Write-Host 'Installing the other requirements ...'
Push-Location $PSScriptRoot        # requirements.txt names ../third_party/... relative to this folder
try { Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements.txt') } finally { Pop-Location }

& $python -c "import torch; print('PyTorch', torch.__version__, '| device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
Write-Host ''
Write-Host 'Done. Start the server with:'
Write-Host '  powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1'
Write-Host 'then open http://localhost:8100'
