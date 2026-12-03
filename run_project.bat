@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   ShopSmart AI - Purchase Prediction Runner
echo ============================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment not found. Setting up .venv...
    where uv >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        uv venv .venv && uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
    ) else (
        python -m venv .venv && ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    )
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create .venv or install requirements.txt.
        echo Make sure Python 3.10+ or uv is installed and try again.
        echo.
        pause
        exit /b 1
    )
    echo.
)

echo Running train.py (this takes ~1-2 minutes)...
echo.
".venv\Scripts\python.exe" train.py
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE% equ 0 (
    echo [DONE] Results saved in: "%~dp0outputs"
) else (
    echo [ERROR] Script exited with code %EXIT_CODE%.
)

echo.
pause
exit /b %EXIT_CODE%
