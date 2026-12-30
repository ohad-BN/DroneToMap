# Configure and build the native engine. Usage: native\build.ps1 [-Clean]
param(
    [string]$BuildDir = 'C:\d2m_cache\native_build',
    [string]$Architectures = 'native',   # the card in this computer; '86;89' for RTX 30xx and 40xx
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'

# Pick up tools installed after this shell was opened.
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')

$cuda = [Environment]::GetEnvironmentVariable('CUDA_PATH_V12_8', 'Machine')
if (-not $cuda) { $cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8' }
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
if (-not (Test-Path $nvcc)) { throw "CUDA Toolkit 12.8 not found at $cuda" }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw 'Visual Studio Build Tools not found' }
$env:Path += ";$(Split-Path $vswhere)"  # vcvars64.bat calls vswhere by name
$vs = & $vswhere -latest -products * -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio 2022 C++ tools not found' }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    $k, $v = $_ -split '=', 2
    if ($v) { Set-Item -Path "env:$k" -Value $v }
}

if ($Clean -and (Test-Path "$BuildDir\CMakeCache.txt")) { cmake --build $BuildDir --target clean }
cmake -S $PSScriptRoot -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCMAKE_CUDA_ARCHITECTURES=$Architectures"
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
cmake --build $BuildDir
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
