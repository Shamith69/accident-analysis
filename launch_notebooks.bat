@echo off
REM ============================================================
REM  Launch JupyterLab — Accident Pattern Analysis
REM ============================================================
call .venv\Scripts\activate.bat
echo Starting JupyterLab...
jupyter lab --notebook-dir="notebooks"
pause
