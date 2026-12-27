[CmdletBinding()]
param(
    [switch]$Apply
)

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CodeRoots = @("scripts", "src", "tests")
$Targets = @()

foreach ($RelativeRoot in $CodeRoots) {
    $Root = Join-Path $ProjectRoot $RelativeRoot
    if (Test-Path -LiteralPath $Root -PathType Container) {
        $Targets += Get-ChildItem -LiteralPath $Root -Directory -Filter "__pycache__" -Recurse -Force
    }
}

$Targets = $Targets | Sort-Object -Property FullName -Unique

if (-not $Targets) {
    Write-Host "No project __pycache__ directories found."
    exit 0
}

Write-Host "Project-generated Python cache directories:"
$Targets | ForEach-Object { Write-Host "  $($_.FullName)" }

if (-not $Apply) {
    Write-Host "`nDry run only. To remove these regenerable caches, rerun with -Apply."
    Write-Host "No virtual environment, Stockfish files, datasets, checkpoints, or reports are touched."
    exit 0
}

foreach ($Target in $Targets) {
    Remove-Item -LiteralPath $Target.FullName -Recurse -Force
}
Write-Host "Removed $($Targets.Count) project __pycache__ directories."
