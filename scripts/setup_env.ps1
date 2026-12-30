<#
.SYNOPSIS
    Creates or updates an ASCII-safe Python virtual environment for DroneToMap(360MoreBetter)
    with PyTorch 2.7.1 (and prebuilt gsplat 1.5.3 on computers with an NVIDIA card), Spirula Studio,
    full FastAPI/OpenCV runtime dependencies, and optional frontend npm install.
.DESCRIPTION
    Does NOT modify system PATH, registry, or global Python packages.
    Safe to re-run (idempotent checks skip completed steps).
#>
param(
    [string]$CacheDir = "C:\d2m_cache",
    [string]$VenvDir = "C:\d2m_cache\venv",
    [string]$PythonExe = "",
    [switch]$PatchGsplatOpacityReset,
    [switch]$SkipOpacityPatch,
    [switch]$WithDepth,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"

function Test-CleanAsciiPath {
    param([string]$PathToCheck)
    if ($PathToCheck -match "[^\x20-\x7E]") { return $false }
    if ($PathToCheck -match "[\s\(\)]") { return $false }
    return $true
}

if (-not (Test-CleanAsciiPath $CacheDir)) {
    throw "CacheDir '$CacheDir' must be pure ASCII without spaces or parentheses."
}
if (-not (Test-CleanAsciiPath $VenvDir)) {
    throw "VenvDir '$VenvDir' must be pure ASCII without spaces or parentheses."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
Write-Host "=== DroneToMap(360MoreBetter) Environment Setup ==="
Write-Host "RepoRoot : $RepoRoot"
Write-Host "CacheDir : $CacheDir"
Write-Host "VenvDir  : $VenvDir"

# Ensure cache dirs exist and isolate build/pip temp paths
foreach ($sub in @("tmp", "wheels", "pip_cache", "torch_ext", "extracted", "depth", "runs", "reports", "poses", "jobs", "uploads")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $CacheDir $sub) | Out-Null
}
$env:TMP = Join-Path $CacheDir "tmp"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip_cache"
$env:TORCH_EXTENSIONS_DIR = Join-Path $CacheDir "torch_ext"

# Advisory disk-space check (>= 20 GB recommended)
try {
    $driveName = ([System.IO.Path]::GetPathRoot($CacheDir)).TrimEnd("\").TrimEnd(":")
    $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -ne $null) {
        $freeGb = [math]::Round($drive.Free / 1GB, 2)
        Write-Host "DiskFree : $freeGb GB on ${driveName}:"
        if ($freeGb -lt 20) {
            Write-Warning "Less than 20 GB free on ${driveName}: ($freeGb GB). Recommend >= 20 GB for venv + extracted keyframes."
        }
    }
} catch {
    # Non-fatal advisory check
}

# Verify NVIDIA GPU presence
$HasNvidia = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuLine = & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    $HasNvidia = ($LASTEXITCODE -eq 0) -and [bool]$gpuLine
}
if ($HasNvidia) {
    Write-Host "GPU      : $gpuLine"
} else {
    Write-Host "GPU      : no NVIDIA card. Models will be trained by Spirula, and scenes drawn by your browser."
}
$Arm = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") -or ($env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
if ($Arm) {
    Write-Warning "Windows on ARM can only view finished scenes: neither engine exists for it."
}

# The video tools are needed on every computer
foreach ($tool in @("ffmpeg", "ffprobe")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool not found. Install it with: winget install Gyan.FFmpeg   Then open a new window and run this again."
    }
}

# Locate Python 3.10 - 3.12 (prefer 3.12 to match prebuilt gsplat cp312 wheel)
if (-not $PythonExe) {
    $candidates = @(
        (Get-Command python -ErrorAction SilentlyContinue).Source
    )
    foreach ($c in $candidates) {
        if ($c) {
            $ver = & $c -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and ($ver -in @("3.10","3.11","3.12"))) {
                $PythonExe = $c
                break
            }
        }
    }
}
if (-not $PythonExe) {
    throw "Python 3.10, 3.11 or 3.12 not found. Install it with: winget install Python.Python.3.12   Then open a new window and run this again."
}
$PyVer = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
$PyTag = "cp" + ($PyVer -replace "\.", "")
Write-Host "Python   : $PythonExe ($PyVer / $PyTag)"

# Create venv if missing
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "== Creating venv at $VenvDir"
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create venv at $VenvDir" }
} else {
    Write-Host "== Reusing existing venv at $VenvDir"
}

Write-Host "== Upgrading pip, wheel, setuptools"
& $VenvPy -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

# Helper to safely probe optional Python imports under PowerShell 5.1 ($ErrorActionPreference="Stop")
function Invoke-PyProbe {
    param([string]$Code)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $VenvPy -c $Code 2>$null
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    return @{ Ok = ($rc -eq 0); Output = ($out | Out-String).Trim() }
}

# Install PyTorch 2.7.1 + CUDA 12.8 if not already installed
$TorchProbe = Invoke-PyProbe "import torch; print(torch.__version__)"
$TorchBuild = if ($HasNvidia) { "cu128" } else { "cpu" }
if ($TorchProbe.Ok -and $TorchProbe.Output -like "2.7.*+$TorchBuild") {
    Write-Host "== PyTorch already installed: $($TorchProbe.Output)"
} else {
    Write-Host "== Installing PyTorch 2.7.1 ($TorchBuild)"
    & $VenvPy -m pip install "torch==2.7.1+$TorchBuild" --index-url "https://download.pytorch.org/whl/$TorchBuild"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
}

# Install prebuilt gsplat Windows wheel from nagadomi/gsplat-windows-builds
$GsplatProbe = Invoke-PyProbe "import gsplat; print(getattr(gsplat, '__version__', 'installed'))"
if (-not $HasNvidia) {
    Write-Host "== gsplat skipped: it needs an NVIDIA card"
} elseif ($GsplatProbe.Ok) {
    Write-Host "== gsplat already installed: $($GsplatProbe.Output)"
} else {
    Write-Host "== Querying nagadomi/gsplat-windows-builds for $PyTag + pt27cu128 wheel"
    $WheelName = "gsplat-1.5.3+pt27cu128-${PyTag}-${PyTag}-win_amd64.whl"
    $WheelPath = Join-Path $CacheDir "wheels\$WheelName"
    if (-not (Test-Path $WheelPath)) {
        $ReleasesUrl = "https://api.github.com/repos/nagadomi/gsplat-windows-builds/releases"
        $Headers = @{ "User-Agent" = "d2m-setup-script" }
        $Releases = Invoke-RestMethod -Uri $ReleasesUrl -Headers $Headers
        $DownloadUrl = $null
        foreach ($rel in $Releases) {
            foreach ($asset in $rel.assets) {
                if ($asset.name -eq $WheelName) {
                    $DownloadUrl = $asset.browser_download_url
                    break
                }
            }
            if ($DownloadUrl) { break }
        }
        if (-not $DownloadUrl) {
            throw "Prebuilt wheel '$WheelName' not found on nagadomi/gsplat-windows-builds. Check Python/PyTorch version matrix."
        }
        Write-Host "== Downloading $WheelName"
        Invoke-WebRequest -Uri $DownloadUrl -OutFile $WheelPath -Headers $Headers
    }
    Write-Host "== Installing $WheelPath"
    & $VenvPy -m pip install $WheelPath
    if ($LASTEXITCODE -ne 0) { throw "gsplat wheel installation failed" }
}

# Install core + pose + api + dev dependencies and editable d2m
Write-Host "== Installing core, pose, api, and dev dependencies"
& $VenvPy -m pip install `
    "numpy" "scipy" "pydantic>=2.0" "pillow" `
    "opencv-python-headless" `
    "fastapi>=0.115" "uvicorn[standard]>=0.30" "python-multipart>=0.0.9" `
    "pytest" "pytest-cov" "httpx"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

if ($WithDepth) {
    Write-Host "== Installing optional legacy M2 depth dependencies (-WithDepth)"
    $env:HF_HOME = Join-Path $CacheDir "hf_cache"
    & $VenvPy -m pip install "transformers>=4.44" "huggingface_hub" "safetensors"
    if ($LASTEXITCODE -ne 0) { throw "Optional depth dependency installation failed" }
}

Write-Host "== Installing editable d2m package"
& $VenvPy -m pip install --no-build-isolation --no-deps -e $RepoRoot
if ($LASTEXITCODE -ne 0) { throw "Editable install of d2m failed" }

# Default-enable opacity-reset patch unless -SkipOpacityPatch is passed (-PatchGsplatOpacityReset kept as alias)
if ($HasNvidia -and (-not $SkipOpacityPatch -or $PatchGsplatOpacityReset)) {
    Write-Host "== Checking / patching gsplat opacity-reset precedence bug (if present)"
    & $VenvPy -c @"
import inspect, pathlib, gsplat.strategy.default as d
p = pathlib.Path(inspect.getfile(d))
text = p.read_text(encoding='utf-8')
old = 'if step % self.reset_every == 0 & step > 0:'
new = 'if step % self.reset_every == 0 and step > 0:  # d2m opacity-reset patch'
if old in text:
    p.write_text(text.replace(old, new), encoding='utf-8')
    print(f'PATCHED: {p}')
else:
    print(f'NO PATCH NEEDED: {p}')
"@
    if ($LASTEXITCODE -ne 0) { throw "Opacity-reset patch step failed" }
}

# Frontend dependencies
if (-not $SkipFrontend) {
    $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    $nodeModules = Join-Path $FrontendDir "node_modules"
    if (-not $npmCmd) {
        throw "Node.js not found. Install it with: winget install OpenJS.NodeJS.LTS   Then open a new window and run this again."
    } elseif ([int]((& node -p "process.versions.node.split('.')[0]")) -lt 20) {
        throw "Node.js 20 or newer is needed. Install it with: winget install OpenJS.NodeJS.LTS   Then open a new window and run this again."
    } elseif (Test-Path $nodeModules) {
        Write-Host "== Frontend node_modules already present (skipping npm ci)"
    } elseif (Test-Path (Join-Path $FrontendDir "package-lock.json")) {
        Write-Host "== Installing frontend dependencies (npm ci)"
        Push-Location $FrontendDir
        try {
            & npm.cmd ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed in $FrontendDir" }
        } finally {
            Pop-Location
        }
    }
}

# The Spirula engine: the official program, checked against its published checksum
$env:D2M_CACHE_DIR = $CacheDir
Write-Host "== Downloading Spirula Studio and checking this computer"
& $VenvPy -m d2m.cli.spirula install
if ($LASTEXITCODE -ne 0) { Write-Warning "Spirula Studio was not installed (reason above). It is tried again when first used." }
& $VenvPy -m d2m.cli.spirula check
if ($HasNvidia -and -not (Test-Path (Join-Path $CacheDir "native_build\bin\d2m.exe"))) {
    Write-Host "The faster C++/CUDA engine is not built yet: see native\README.md. Until then training uses Spirula."
}

Write-Host "=== Setup complete. Run scripts\check_env.ps1 or double-click start.bat next. ==="
exit 0
