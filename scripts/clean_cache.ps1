<#
.SYNOPSIS
    Safe, dry-run-by-default cache hygiene helper for DroneToMap(360MoreBetter).
.DESCRIPTION
    Reports disk usage inside C:\d2m_cache and optionally deletes selected temporary
    caches when -Apply is passed. Never deletes venv, wheels, pip_cache, torch_ext,
    ..\data, or protected demo runs (including m10_5_hero_0006_25s).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\clean_cache.ps1
    powershell -ExecutionPolicy Bypass -File scripts\clean_cache.ps1 -CleanExtracted -CleanDepth -Apply
#>
param(
    [string]$CacheDir = "C:\d2m_cache",
    [switch]$CleanExtracted,
    [switch]$CleanDepth,
    [switch]$CleanJobs,
    [switch]$CleanTemp,
    [string[]]$KeepRuns = @("m10_5_hero_0006_25s"),
    [switch]$Apply
)

$ErrorActionPreference = "Stop"

$ProtectedDirs = @("venv", "wheels", "pip_cache", "torch_ext", "hf_cache")
$AlwaysProtectedRuns = @("m10_5_hero_0006_25s")
$AllKeepRuns = @($AlwaysProtectedRuns + $KeepRuns) | Select-Object -Unique

function Get-DirSizeBytes([string]$PathToMeasure) {
    if (-not (Test-Path $PathToMeasure)) { return 0L }
    $sum = (Get-ChildItem -Path $PathToMeasure -Recurse -File -Force -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { return 0L }
    return [long]$sum
}

function Format-GB([long]$Bytes) {
    return ("{0:N2} GB" -f ($Bytes / 1GB))
}

if (-not (Test-Path $CacheDir)) {
    Write-Host "Cache directory not found: $CacheDir" -ForegroundColor Yellow
    exit 0
}

Write-Host "=== DroneToMap Cache Inventory ($CacheDir) ===" -ForegroundColor Cyan
if (-not $Apply) {
    Write-Host "Mode: DRY RUN (no files will be deleted; pass -Apply to execute)" -ForegroundColor Yellow
} else {
    Write-Host "Mode: APPLY (selected targets will be deleted)" -ForegroundColor Red
}

$totalBytes = 0L
Get-ChildItem -Path $CacheDir -Directory -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object {
    $sz = Get-DirSizeBytes $_.FullName
    $totalBytes += $sz
    $tag = if ($ProtectedDirs -contains $_.Name) { "[PROTECTED]" } else { "           " }
    Write-Host ("  {0} {1,-16} : {2,10}" -f $tag, $_.Name, (Format-GB $sz))
}
Write-Host ("  TOTAL CACHE SIZE             : {0,10}" -f (Format-GB $totalBytes))
Write-Host ("  Protected runs               : " + ($AllKeepRuns -join ", "))

$targets = @()
if ($CleanExtracted) { $targets += (Join-Path $CacheDir "extracted") }
if ($CleanDepth)     { $targets += (Join-Path $CacheDir "depth") }
if ($CleanJobs)      { $targets += (Join-Path $CacheDir "jobs") }
if ($CleanTemp)      { $targets += (Join-Path $CacheDir "tmp") }

if ($targets.Count -eq 0) {
    Write-Host "`nNo cleanup flags specified (-CleanExtracted, -CleanDepth, -CleanJobs, -CleanTemp). Inventory only." -ForegroundColor Cyan
    exit 0
}

$reclaimBytes = 0L
Write-Host "`nPlanned cleanup targets:" -ForegroundColor Cyan
foreach ($t in $targets) {
    $leaf = Split-Path -Leaf $t
    if ($ProtectedDirs -contains $leaf) {
        Write-Host "  SKIP (protected): $t" -ForegroundColor Green
        continue
    }
    if (-not (Test-Path $t)) {
        Write-Host "  SKIP (missing)  : $t" -ForegroundColor DarkGray
        continue
    }
    $sz = Get-DirSizeBytes $t
    $reclaimBytes += $sz
    Write-Host ("  {0} {1} ({2})" -f ($(if ($Apply) { "DELETE" } else { "WOULD DELETE" }), $t, (Format-GB $sz)))
    if ($Apply) {
        Get-ChildItem -Path $t -Force -ErrorAction SilentlyContinue | ForEach-Object {
            if ($leaf -eq "runs" -and ($AllKeepRuns -contains $_.Name)) {
                Write-Host "    KEEP protected run: $($_.Name)" -ForegroundColor Green
            } else {
                Remove-Item -Path $_.FullName -Recurse -Force -ErrorAction Stop
            }
        }
    }
}

Write-Host ("`nEstimated reclaimable: {0}" -f (Format-GB $reclaimBytes)) -ForegroundColor Cyan
exit 0
