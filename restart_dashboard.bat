@echo off
REM ============================================================
REM  Restart Dashboard — Accident Pattern Analysis
REM  Kills any existing process on port 8050, then restarts.
REM ============================================================

echo.
echo ============================================================
echo   Accident Pattern Analysis Dashboard  --  Restart Script
echo ============================================================
echo.

REM --- Step 1: Activate venv so Python is available ---
echo [1/3] Activating virtual environment (.venv)...
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: .venv not found. Run setup.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
echo       Venv activated.
echo.

REM --- Step 2: Kill any process already on port 8050 ---
echo [2/3] Freeing port 8050...
python kill_port_8050.py
echo.

REM --- Step 3: Start the dashboard ---
echo [3/3] Starting dashboard...
echo       URL: http://127.0.0.1:8050
echo.
echo ============================================================
echo   Browser will open in 3 seconds.
echo   Press Ctrl+C in this window to stop the dashboard.
echo ============================================================
echo.

timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:8050"

python dashboard\app.py

pause
