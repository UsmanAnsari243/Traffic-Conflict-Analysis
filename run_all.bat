@echo off
REM Double-click me. Everything (venv, packages, weights, model, dashboard data, server, browser, tests)
REM is handled by run_all.py; this file only finds a Python to start it with.
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run_all.py %*
) else (
  where py >nul 2>nul
  if errorlevel 1 (
    python run_all.py %*
  ) else (
    py -3 run_all.py %*
  )
)
if errorlevel 1 (
  echo.
  echo Something failed - see the messages above. If Python is missing, install Python 3.10+ from python.org
  echo and tick "Add python.exe to PATH", then run this again.
)
pause
