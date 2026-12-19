@echo off
REM ============================================================
REM  Launch Dashboard — Accident Pattern Analysis
REM ============================================================
call .venv\Scripts\activate.bat
echo Starting dashboard at http://127.0.0.1:8050 ...
start "" "http://127.0.0.1:8050"
python dashboard\app.py
pause
