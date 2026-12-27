@echo off
setlocal
cd /d "%~dp0"
echo Building single shareable NeuralChess.exe (CPU-universal, runs on any Windows PC)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_single_exe.ps1" %*
echo.
pause
