[CmdletBinding()]
param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot),
    [switch]$SkipPyInstallerInstall
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$EntryPoint = Join-Path $ProjectRoot 'src\gui\main.py'
$AppIcon = Join-Path $ProjectRoot 'assets\neural_chess_icon.ico'
$PreferredCheckpoint = Join-Path $ProjectRoot 'checkpoints\phase2_policy_diverse\best_policy.pt'
$LegacyCheckpoint = Join-Path $ProjectRoot 'checkpoints\phase2_policy\best_policy.pt'
$DistRoot = Join-Path $ProjectRoot 'dist\ChessNeuralBot'
$BuildRoot = Join-Path $ProjectRoot 'build\pyinstaller'
$SpecRoot = Join-Path $ProjectRoot 'build\spec'

New-Item -ItemType Directory -Path $BuildRoot -Force | Out-Null
New-Item -ItemType Directory -Path $SpecRoot -Force | Out-Null

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project virtual environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $EntryPoint -PathType Leaf)) {
    throw "GUI entry point not found: $EntryPoint"
}
if (-not (Test-Path -LiteralPath $AppIcon -PathType Leaf)) {
    throw "Ultron application icon not found: $AppIcon"
}

$Checkpoint = if (Test-Path -LiteralPath $PreferredCheckpoint -PathType Leaf) {
    $PreferredCheckpoint
} elseif (Test-Path -LiteralPath $LegacyCheckpoint -PathType Leaf) {
    $LegacyCheckpoint
} else {
    throw "No policy checkpoint found. Expected: $PreferredCheckpoint"
}

Write-Host 'Checking runtime imports and CUDA status...' -ForegroundColor Cyan
& $Python -c "import torch, chess, PySide6; print('torch', torch.__version__); print('python-chess', chess.__version__); print('PySide6', PySide6.__version__); print('CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'Runtime dependency check failed.' }

if (-not $SkipPyInstallerInstall) {
    Write-Host 'Installing/updating PyInstaller in the project virtual environment...' -ForegroundColor Cyan
    & $Python -m pip install --upgrade pyinstaller
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller installation failed.' }
}

Write-Host 'Building one-folder Windows application...' -ForegroundColor Cyan
$PyInstallerArgs = @(
    '--noconfirm',
    '--clean',
    '--windowed',
    '--onedir',
    '--name', 'ChessNeuralBot',
    '--icon', $AppIcon,
    '--distpath', (Join-Path $ProjectRoot 'dist'),
    '--workpath', $BuildRoot,
    '--specpath', $SpecRoot,
    '--paths', $ProjectRoot,
    '--collect-all', 'torch',
    '--collect-all', 'PySide6',
    '--collect-all', 'chess',
    $EntryPoint
)

& $Python -m PyInstaller @PyInstallerArgs
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed. See the build log above.' }

$CheckpointRelativePath = if ($Checkpoint -eq $PreferredCheckpoint) {
    'checkpoints\phase2_policy_diverse'
} else {
    'checkpoints\phase2_policy'
}
$CheckpointDestination = Join-Path $DistRoot $CheckpointRelativePath
New-Item -ItemType Directory -Path $CheckpointDestination -Force | Out-Null
Copy-Item -LiteralPath $Checkpoint -Destination (Join-Path $CheckpointDestination 'best_policy.pt') -Force

$AssetsSource = Join-Path $ProjectRoot 'assets'
$AssetsDestination = Join-Path $DistRoot 'assets'
$RequiredAssets = @(
    'neural_chess_header_art.png',
    'neural_chess_icon.ico',
    'chess_pieces/white_king.png', 'chess_pieces/white_queen.png',
    'chess_pieces/white_rook.png', 'chess_pieces/white_bishop.png',
    'chess_pieces/white_knight.png', 'chess_pieces/white_pawn.png',
    'chess_pieces/black_king.png', 'chess_pieces/black_queen.png',
    'chess_pieces/black_rook.png', 'chess_pieces/black_bishop.png',
    'chess_pieces/black_knight.png', 'chess_pieces/black_pawn.png'
)
foreach ($Asset in $RequiredAssets) {
    if (-not (Test-Path -LiteralPath (Join-Path $AssetsSource $Asset) -PathType Leaf)) {
        throw "Required UI asset missing: $(Join-Path $AssetsSource $Asset)"
    }
}
if (Test-Path -LiteralPath $AssetsDestination) {
    Remove-Item -LiteralPath $AssetsDestination -Recurse -Force
}
Copy-Item -LiteralPath $AssetsSource -Destination $AssetsDestination -Recurse -Force

$ExePath = Join-Path $DistRoot 'ChessNeuralBot.exe'
if (-not (Test-Path -LiteralPath $ExePath -PathType Leaf)) {
    throw "Build completed without the expected executable: $ExePath"
}

Write-Host ''
Write-Host 'BUILD COMPLETED' -ForegroundColor Green
Write-Host "Executable: $ExePath"
Write-Host "Policy:     $(Join-Path $CheckpointDestination 'best_policy.pt')"
Write-Host 'Run the executable from this folder; keep the checkpoints folder beside it.'
Write-Host 'The package does not bundle stockfish.exe because the runtime bot does not call Stockfish.'
