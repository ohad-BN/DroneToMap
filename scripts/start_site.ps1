# Backwards-compatible wrapper forwarding to scripts\launch_app.ps1
# Usage: .\scripts\start_site.ps1 [-NoBrowser] [-StopExisting] [-SkipEnvCheck]
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "launch_app.ps1") @args
exit $LASTEXITCODE
