@echo off
title DR Vision - Diabetic Retinopathy Grading Application
setlocal enabledelayedexpansion

echo =====================================================================
echo                DR VISION - CLINICAL RESEARCH WEB APP
echo           Hybrid ConvNeXt V2 + Swin Transformer Classifier
echo =====================================================================
echo.

:: 1. Navigate to the script's root directory
cd /d "%~dp0"
echo [1/4] Current working directory: %CD%

:: 2. Check Python installation
echo [2/4] Verifying Python installation...
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found in your system PATH.
    echo Please install Python 3.10+ and ensure 'Add Python to PATH' is checked.
    goto :error
)
python --version

:: 3. Check trained model checkpoint
echo [3/4] Verifying trained model checkpoint...
if not exist "checkpoints\best_hybrid_model.pth" (
    echo [ERROR] Checkpoint 'checkpoints\best_hybrid_model.pth' was not found!
    echo Please ensure the checkpoint file is located in the checkpoints folder.
    goto :error
)
echo [OK] Trained checkpoint located (best_hybrid_model.pth).

:: 4. Start the FastAPI application with Uvicorn
echo [4/4] Starting FastAPI backend server on http://127.0.0.1:8000...
echo.
echo Application will be accessible in your web browser at:
echo    http://127.0.0.1:8000
echo.
echo Press Ctrl+C in this console window to stop the server.
echo =====================================================================
echo.

:: Set Playwright Chromium browser path (installed on D: due to low C: disk space)
set PLAYWRIGHT_BROWSERS_PATH=D:\playwright-browsers

:: Automatically open browser after 2 seconds in background
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

:: Launch uvicorn
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] The server exited with an error code: %ERRORLEVEL%
    goto :error
)

goto :end

:error
echo.
echo =====================================================================
echo Execution halted due to an error. Please review the messages above.
echo =====================================================================
pause

:end
