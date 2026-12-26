# Launch DroneToMap 360 backend API (127.0.0.1:8000) and Vite frontend (127.0.0.1:5173).
# Usage: .\scripts\start_site.ps1
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $RepoRoot "frontend"
$VenvApi = "C:\d2m_cache\venv\Scripts\d2m-api.exe"
$ApiUrl = "http://127.0.0.1:8000"
$SiteUrl = "http://127.0.0.1:5173"

if (-not (Test-Path $VenvApi)) {
    throw "Backend executable not found at $VenvApi"
}

$env:HF_HOME = "C:\d2m_cache\hf_cache"
$env:D2M_CACHE_DIR = "C:\d2m_cache"

$apiProc = $null
$viteProc = $null

function Stop-ProcessTree([System.Diagnostics.Process]$Proc) {
    if ($null -eq $Proc) { return }
    try {
        if (-not $Proc.HasExited) {
            & taskkill.exe /PID $Proc.Id /T /F 2>$null | Out-Null
        }
    } catch {
        # Best effort cleanup
    }
}

try {
    Write-Host "[DroneToMap] Starting API server at $ApiUrl ..." -ForegroundColor Cyan
    $apiProc = Start-Process -FilePath $VenvApi `
        -ArgumentList @("serve", "--host", "127.0.0.1", "--port", "8000") `
        -WorkingDirectory $RepoRoot `
        -NoNewWindow -PassThru

    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($apiProc.HasExited) {
            throw "API server exited prematurely with code $($apiProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri "$ApiUrl/api/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        throw "Timed out waiting for API health endpoint at $ApiUrl/api/health."
    }
    Write-Host "[DroneToMap] API is ready." -ForegroundColor Green

    Write-Host "[DroneToMap] Starting Vite dev server at $SiteUrl ..." -ForegroundColor Cyan
    $viteProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "5173") `
        -WorkingDirectory $FrontendDir `
        -NoNewWindow -PassThru

    $uiReady = $false
    for ($i = 0; $i -lt 40; $i++) {
        if ($viteProc.HasExited) {
            throw "Vite dev server exited prematurely with code $($viteProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri $SiteUrl -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $uiReady = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if ($uiReady) {
        Write-Host "[DroneToMap] Opening $SiteUrl in your browser ..." -ForegroundColor Green
        Start-Process $SiteUrl | Out-Null
    } else {
        Write-Host "[DroneToMap] Vite did not respond yet; open $SiteUrl manually." -ForegroundColor Yellow
    }

    Write-Host "[DroneToMap] Running. Press Ctrl+C to stop both servers." -ForegroundColor Yellow
    while (-not $apiProc.HasExited -and -not $viteProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host "`n[DroneToMap] Shutting down servers ..." -ForegroundColor Cyan
    Stop-ProcessTree $viteProc
    Stop-ProcessTree $apiProc
    Write-Host "[DroneToMap] Stopped cleanly." -ForegroundColor Green
}
