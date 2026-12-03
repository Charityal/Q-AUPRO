# Regenerate every trajectory dump on a single GPU, one process at a time.
#
# Usage
#   $env:DECODIFF_ROOT = "D:\code\DeCo-Diff"
#   $env:PYTHON        = "C:\path\to\python.exe"   # optional, defaults to "python"
#   .\scripts\dump_all.ps1
#
# Outputs maps/{dataset}/{split}/{category}.npz next to the repository root.

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path -Parent $here
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$script = Join-Path $root "dump_trajectory.py"
$maps = Join-Path $root "maps"
$logs = Join-Path $root "logs"

New-Item -ItemType Directory -Force -Path $logs | Out-Null

if (-not (Test-Path $script)) { throw "dump_trajectory.py not found: $script" }
if (-not $env:DECODIFF_ROOT) { Write-Warning "DECODIFF_ROOT is not set; expecting DeCo-Diff as a sibling directory" }

Write-Output "python = $py"
Write-Output "maps   = $maps"

function Run-Dump($name, $argList) {
    Write-Output "=== START $name  $(Get-Date -Format 'HH:mm:ss') ==="
    & $py -u $script @argList *> (Join-Path $logs "dump_$name.log")
    Write-Output "=== END   $name  $(Get-Date -Format 'HH:mm:ss')  exit=$LASTEXITCODE ==="
}

Run-Dump "mvtec_test"  @('--dataset','mvtec','--split','test','--batch-size','8','--out-dir',$maps)
Run-Dump "visa_test"   @('--dataset','visa','--split','test','--batch-size','8','--out-dir',$maps)
Run-Dump "mvtec_train" @('--dataset','mvtec','--split','train','--batch-size','8','--max-per-cat','60','--out-dir',$maps)
Run-Dump "visa_train"  @('--dataset','visa','--split','train','--batch-size','8','--max-per-cat','60','--out-dir',$maps)
