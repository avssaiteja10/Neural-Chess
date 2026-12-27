@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo The project virtual environment was not found:
    echo   %PYTHON%
    echo.
    echo Create it and install requirements first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

"%PYTHON%" -u -m src.training.train_all_models %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Training did not complete. Read the error above and the run report in checkpoints\training_runs.
)
echo.
pause
exit /b %EXIT_CODE%
