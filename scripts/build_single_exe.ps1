[CmdletBinding()]
param(
    [string]$ProjectRoot = "",
    [switch]$BundleStockfish,
    [switch]$SkipEnvSetup
)

$ErrorActionPreference = 'Stop'
if (-not $ProjectRoot) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$BuildVenv = Join-Path $ProjectRoot '.venv_build_cpu'
$Python = Join-Path $BuildVenv 'Scripts\python.exe'
$EntryPoint = Join-Path $ProjectRoot 'src\gui\main.py'
$AppIcon = Join-Path $ProjectRoot 'assets\neural_chess_icon.ico'
$Checkpoint = Join-Path $ProjectRoot 'checkpoints\phase2_policy_diverse\best_policy.pt'
$AssetsDir = Join-Path $ProjectRoot 'assets'
$DistDir = Join-Path $ProjectRoot 'dist'
$WorkDir = Join-Path $ProjectRoot 'build\onefile'
$SpecDir = Join-Path $ProjectRoot 'build\spec_onefile'

if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Trained policy checkpoint not found: $Checkpoint"
}
if (-not (Test-Path -LiteralPath $AppIcon -PathType Leaf)) {
    throw "App icon not found: $AppIcon"
}

if (-not $SkipEnvSetup) {
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        Write-Host 'Creating isolated CPU-only build environment (.venv_build_cpu)...' -ForegroundColor Cyan
        $SysPython = if (Test-Path (Join-Path $ProjectRoot '.venv\Scripts\python.exe')) {
            Join-Path $ProjectRoot '.venv\Scripts\python.exe'
        } else { 'python' }
        & $SysPython -m venv $BuildVenv
        if ($LASTEXITCODE -ne 0) { throw 'Failed to create .venv_build_cpu' }
    }
    Write-Host 'Installing CPU-only PyTorch + lightweight GUI dependencies...' -ForegroundColor Cyan
    & $Python -m pip install --upgrade pip
    & $Python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    & $Python -m pip install PySide6-Essentials PySide6-Addons chess numpy pillow pyinstaller
    if ($LASTEXITCODE -ne 0) { throw 'Dependency install failed.' }
}

New-Item -ItemType Directory -Path $DistDir, $WorkDir, $SpecDir -Force | Out-Null

$PyInstallerArgs = @(
    '--noconfirm',
    '--clean',
    '--windowed',
    '--onefile',
    '--name', 'NeuralChess',
    '--icon', $AppIcon,
    '--distpath', $DistDir,
    '--workpath', $WorkDir,
    '--specpath', $SpecDir,
    '--paths', $ProjectRoot,
    '--add-data', "$AssetsDir;assets",
    '--add-data', "$Checkpoint;checkpoints\phase2_policy_diverse",
    '--exclude-module', 'PySide6.QtWebEngineCore',
    '--exclude-module', 'PySide6.QtWebEngineWidgets',
    '--exclude-module', 'PySide6.QtWebEngineQuick',
    '--exclude-module', 'PySide6.QtPdf',
    '--exclude-module', 'PySide6.QtPdfWidgets',
    '--exclude-module', 'PySide6.Qt3DCore',
    '--exclude-module', 'PySide6.Qt3DRender',
    '--exclude-module', 'PySide6.QtQuick',
    '--exclude-module', 'PySide6.QtQml',
    '--collect-submodules', 'chess',
    '--collect-submodules', 'src',
    $EntryPoint
)

if ($BundleStockfish) {
    $Sf = Join-Path $ProjectRoot 'stockfish.exe'
    if (Test-Path -LiteralPath $Sf -PathType Leaf) {
        $PyInstallerArgs += @('--add-data', "$Sf;.")
        $SfLicense = Join-Path $ProjectRoot 'stockfish\Copying.txt'
        if (Test-Path -LiteralPath $SfLicense -PathType Leaf) {
            $PyInstallerArgs += @('--add-data', "$SfLicense;.")
        }
    } else {
        Write-Warning "stockfish.exe not found; building without bundled Stockfish."
    }
}

Write-Host 'Building single portable EXE (runs on any Windows PC with or without GPU)...' -ForegroundColor Cyan
& $Python -m PyInstaller @PyInstallerArgs
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller single-EXE build failed.' }

$ExePath = Join-Path $DistDir 'NeuralChess.exe'
$SizeMB = [math]::Round((Get-Item $ExePath).Length / 1MB, 1)
Write-Host ''
Write-Host 'SINGLE EXE BUILD COMPLETE' -ForegroundColor Green
Write-Host "File: $ExePath ($SizeMB MB)"
Write-Host 'You can share this single .exe with friends (no Python or GPU required).'
if (-not $BundleStockfish) {
    Write-Host 'Tip: Run with -BundleStockfish to embed Stockfish (include GPLv3 notice/Copying.txt).'
}
