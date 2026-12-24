<#
.SYNOPSIS
    Creates an ASCII-safe Python virtual environment for DroneToMap(360MoreBetter)
    with PyTorch 2.7.1+cu128 and prebuilt Windows gsplat 1.5.3 wheel.
.DESCRIPTION
    Does NOT modify system PATH, registry, or global Python packages.
    Safe to re-run (idempotent checks skip completed steps).
#>
param(
    [string]$CacheDir = "C:\d2m_cache",
    [string]$VenvDir = "C:\d2m_cache\venv",
    [string]$PythonExe = "",
    [switch]$PatchGsplatOpacityReset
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
Write-Host "=== DroneToMap(360MoreBetter) Environment Setup ==="
Write-Host "RepoRoot : $RepoRoot"
Write-Host "CacheDir : $CacheDir"
Write-Host "VenvDir  : $VenvDir"

# Ensure cache dirs exist and isolate build/pip temp paths
foreach ($sub in @("tmp", "wheels", "pip_cache", "torch_ext", "extracted", "depth", "runs", "reports")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $CacheDir $sub) | Out-Null
}
$env:TMP = Join-Path $CacheDir "tmp"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip_cache"
$env:TORCH_EXTENSIONS_DIR = Join-Path $CacheDir "torch_ext"

# Verify NVIDIA GPU presence
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. An NVIDIA driver is required."
}
Write-Host ("GPU      : " + (nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader))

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
    throw "Could not find Python 3.10-3.12. Pass -PythonExe explicitly."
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
if ($TorchProbe.Ok -and $TorchProbe.Output -like "2.7.*+cu128") {
    Write-Host "== PyTorch already installed: $($TorchProbe.Output)"
} else {
    Write-Host "== Installing PyTorch 2.7.1 + CUDA 12.8 (cu128)"
    & $VenvPy -m pip install "torch==2.7.1" --index-url "https://download.pytorch.org/whl/cu128"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch cu128 installation failed" }
}

# Install prebuilt gsplat Windows wheel from nagadomi/gsplat-windows-builds
$GsplatProbe = Invoke-PyProbe "import gsplat; print(getattr(gsplat, '__version__', 'installed'))"
if ($GsplatProbe.Ok) {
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

# Install core + dev dependencies and editable d2m
Write-Host "== Installing project dependencies & editable d2m"
& $VenvPy -m pip install "numpy" "scipy" "pydantic>=2.0" "pillow" "pytest" "pytest-cov" "httpx"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

& $VenvPy -m pip install --no-build-isolation --no-deps -e $RepoRoot
if ($LASTEXITCODE -ne 0) { throw "Editable install of d2m failed" }

if ($PatchGsplatOpacityReset) {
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

Write-Host "=== Setup complete. Run scripts\check_env.ps1 next. ==="
exit 0
