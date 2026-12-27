<#
.SYNOPSIS
    One-click launcher for DroneToMap 360 Studio (FastAPI backend + Vite 6DOF web app).
.DESCRIPTION
    Runs check_env.ps1, prints a GPU/RAM/disk banner, checks ports 8000/5173 for
    stale listeners (supports -StopExisting), starts both servers, opens your browser,
    and cleanly shuts down both process trees on exit / Ctrl+C.
#>
param(
    [string]$CacheDir = "C:\d2m_cache",
    [string]$VenvDir = "C:\d2m_cache\venv",
    [int]$ApiPort = 8000,
    [int]$UiPort = 5173,
    [switch]$SkipEnvCheck,
    [switch]$StopExisting,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
$VenvApi = Join-Path $VenvDir "Scripts\d2m-api.exe"
$CheckEnvScript = Join-Path $PSScriptRoot "check_env.ps1"
$ApiUrl = "http://127.0.0.1:$ApiPort"
$SiteUrl = "http://127.0.0.1:$UiPort"

if (-not (Test-Path $VenvApi)) {
    throw "Backend executable not found at $VenvApi. Run scripts\setup_env.ps1 first."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    throw "Frontend dependencies missing in $FrontendDir\node_modules. Run scripts\setup_env.ps1 (or npm ci in frontend)."
}

$env:HF_HOME = Join-Path $CacheDir "hf_cache"
$env:D2M_CACHE_DIR = $CacheDir

Write-Host "=== DroneToMap 360 Studio Launcher ===" -ForegroundColor Cyan

# Hardware & disk banner
try {
    $gpuLine = nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader 2>$null
    if ($gpuLine) { Write-Host "GPU      : $gpuLine" }
} catch {}
try {
    $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($osInfo) {
        $totRam = [math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1)
        $freeRam = [math]::Round($osInfo.FreePhysicalMemory / 1MB, 1)
        Write-Host "RAM      : $freeRam / $totRam GB free"
    }
} catch {}
try {
    $driveName = ([System.IO.Path]::GetPathRoot($CacheDir)).TrimEnd("\").TrimEnd(":")
    $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -ne $null) {
        $freeGb = [math]::Round($drive.Free / 1GB, 2)
        Write-Host "DiskFree : $freeGb GB on ${driveName}: ($CacheDir)"
    }
} catch {}

if (-not $SkipEnvCheck -and (Test-Path $CheckEnvScript)) {
    Write-Host "[DroneToMap] Running environment check..." -ForegroundColor Cyan
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $CheckEnvScript -CacheDir $CacheDir -VenvDir $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Environment check failed (exit code $LASTEXITCODE). Fix issues above or pass -SkipEnvCheck."
    }
}

function Stop-ProcessTreeByPid([int]$TargetPid) {
    try {
        & taskkill.exe /PID $TargetPid /T /F 2>$null | Out-Null
    } catch {}
}

function Stop-ProcessTree([System.Diagnostics.Process]$Proc) {
    if ($null -eq $Proc) { return }
    try {
        if (-not $Proc.HasExited) {
            Stop-ProcessTreeByPid $Proc.Id
        }
    } catch {}
}

# Stale port check on ApiPort & UiPort
foreach ($port in @($ApiPort, $UiPort)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if (-not $conns) { continue }
    $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($ownerPid in $pids) {
        $procObj = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
        $pname = if ($procObj) { $procObj.ProcessName } else { "unknown" }
        if ($StopExisting -and ($pname -match "^(d2m-api|python|node|vite)$")) {
            Write-Host "[DroneToMap] Stopping stale listener '$pname' (PID $ownerPid) on port $port..." -ForegroundColor Yellow
            Stop-ProcessTreeByPid $ownerPid
            Start-Sleep -Milliseconds 400
        } else {
            throw "Port $port is already in use by '$pname' (PID $ownerPid). Stop it or re-run with -StopExisting."
        }
    }
}

$apiProc = $null
$viteProc = $null

try {
    Write-Host "[DroneToMap] Starting API server at $ApiUrl ..." -ForegroundColor Cyan
    $apiProc = Start-Process -FilePath $VenvApi `
        -ArgumentList @("serve", "--host", "127.0.0.1", "--port", "$ApiPort") `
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
    Write-Host "[DroneToMap] API is ready ($ApiUrl/docs)." -ForegroundColor Green

    Write-Host "[DroneToMap] Starting Vite dev server at $SiteUrl ..." -ForegroundColor Cyan
    $viteProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$UiPort") `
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
    if ($uiReady -and -not $NoBrowser) {
        Write-Host "[DroneToMap] Opening $SiteUrl in your browser ..." -ForegroundColor Green
        Start-Process $SiteUrl | Out-Null
    } elseif ($uiReady) {
        Write-Host "[DroneToMap] UI is ready at $SiteUrl (-NoBrowser)." -ForegroundColor Green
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
