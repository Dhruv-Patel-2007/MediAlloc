# MediAlloc M4 — Wave Training Launch Script
# Run this script ONLY after M2 issues freeze certification and
# results/freeze_record.json is present on the integration branch.
#
# Usage:
#   .\launch_training.ps1            # Run all 3 waves sequentially
#   .\launch_training.ps1 -Wave 1   # Run a single wave
#
# Prerequisites:
#   - .venv is activated (or use full path below)
#   - results/freeze_record.json exists in the repo root
#   - configs/experiments.yaml has non-null budgets and hyperparameters

param(
    [ValidateSet(1,2,3,"all")]
    [string]$Wave = "all"
)

$REPO = "E:\MediAlloc\MediAllocRepo"
$PYTHON = "$REPO\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$REPO\src"

Set-Location $REPO

Write-Host "========================================"
Write-Host " MediAlloc M4 — Wave Training Launcher"
Write-Host " Python: $(& $PYTHON --version)"
Write-Host " Repo:   $REPO"
Write-Host " Wave:   $Wave"
Write-Host "========================================"

function Run-Wave {
    param([int]$w)
    Write-Host ""
    Write-Host "--- Starting Wave $w ---"
    $start = Get-Date
    & $PYTHON -m medialloc.training.run_wave --wave $w --config configs/experiments.yaml
    $elapsed = (Get-Date) - $start
    Write-Host "--- Wave $w complete in $([math]::Round($elapsed.TotalMinutes, 2)) min ---"
}

if ($Wave -eq "all") {
    Run-Wave 1
    Run-Wave 2
    Run-Wave 3
} else {
    Run-Wave ([int]$Wave)
}

Write-Host ""
Write-Host "All done. Check models/ and results/logs/ for artifacts."
