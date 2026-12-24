<#
.SYNOPSIS
    Runs d2m.check_env inside the ASCII-safe venv and propagates exit code.
#>
param(
    [string]$CacheDir = "C:\d2m_cache",
    [string]$VenvDir = "C:\d2m_cache\venv",
    [string]$JsonOut = ""
)

$ErrorActionPreference = "Stop"

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Venv python not found at '$VenvPy'. Run scripts\setup_env.ps1 first."
}

if (-not $JsonOut) {
    $JsonOut = Join-Path $CacheDir "env_report.json"
}

$env:D2M_CACHE_DIR = $CacheDir
& $VenvPy -m d2m.check_env --json $JsonOut
exit $LASTEXITCODE
