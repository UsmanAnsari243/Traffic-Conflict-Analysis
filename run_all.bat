@echo off
REM Double-click me: sets up Python packages on first run, runs every test, then opens the dashboards.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo First run: creating a virtual environment...
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
  if not exist "%PY%" (
    echo Could not create .venv. Install Python 3.10+ from python.org and tick "Add to PATH", then try again.
    pause & exit /b 1
  )
)

"%PY%" -c "import streamlit, pandas, sklearn, shap, pyarrow, cv2, yaml" >nul 2>nul
if errorlevel 1 (
  echo Installing packages ^(first run only, a few minutes^)...
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )
)

"%PY%" run_all.py %*
pause
