@echo off
REM ============================================================
REM  Accident Pattern Analysis — One-Click Setup Script
REM  Requires Python 3.12 installed and on PATH
REM ============================================================

echo.
echo =====================================================
echo   Accident Pattern Analysis — Environment Setup
echo =====================================================
echo.

REM --- Step 1: Check Python version ---
python --version
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found. Install Python 3.12 from https://python.org
    pause
    exit /b 1
)

REM --- Step 2: Create virtual environment ---
IF NOT EXIST ".venv" (
    echo [INFO] Creating virtual environment (.venv)...
    python -m venv .venv
) ELSE (
    echo [INFO] Virtual environment already exists, skipping creation.
)

REM --- Step 3: Activate venv ---
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat

REM --- Step 4: Upgrade pip ---
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip --quiet

REM --- Step 5: Install requirements ---
echo [INFO] Installing project dependencies...
pip install -r requirements.txt

REM --- Step 6: Verify key packages ---
echo.
echo [INFO] Verifying key packages...
python -c "import pandas; print(f'  pandas        {pandas.__version__}')"
python -c "import numpy; print(f'  numpy         {numpy.__version__}')"
python -c "import plotly; print(f'  plotly        {plotly.__version__}')"
python -c "import dash; print(f'  dash          {dash.__version__}')"
python -c "import sklearn; print(f'  scikit-learn  {sklearn.__version__}')"
python -c "import scipy; print(f'  scipy         {scipy.__version__}')"
python -c "import statsmodels; print(f'  statsmodels   {statsmodels.__version__}')"
python -c "import seaborn; print(f'  seaborn       {seaborn.__version__}')"
python -c "import matplotlib; print(f'  matplotlib    {matplotlib.__version__}')"
python -c "import folium; print(f'  folium        {folium.__version__}')"
python -c "import sweetviz; print(f'  sweetviz      {sweetviz.__version__}')"

REM --- Step 7: Run data_loader to produce clean_data.csv ---
echo.
echo [INFO] Running data_loader.py to generate outputs/clean_data.csv...
python src\data_loader.py

REM --- Step 8: Done ---
echo.
echo =====================================================
echo   Setup complete!
echo.
echo   To launch the dashboard:
echo     python dashboard\app.py
echo.
echo   Then open:  http://127.0.0.1:8050
echo.
echo   To launch notebooks:
echo     jupyter lab
echo =====================================================
echo.
pause
