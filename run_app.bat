@echo off
setlocal EnableExtensions
rem ===========================================================================
rem  Shill Bidding Detection - one-click launcher
rem
rem  Double-click to run. On the first run it sets everything up:
rem    1. creates the .venv virtual environment and installs requirements.txt
rem    2. trains the models if they are missing (about 11 minutes, needs internet
rem       for the UCI download)
rem  Then it starts the dashboard and opens it in your browser.
rem
rem  Optional: open a specific page, e.g.  run_app.bat simulator
rem    pages: overview, dataset, performance, detection, live, simulator,
rem           backlog, about
rem  Close this window (or press Ctrl+C) to stop the app.
rem ===========================================================================

title Shill Bidding Detection
cd /d "%~dp0"
set "PAGE=%~1"
set "VENV_PY=.venv\Scripts\python.exe"

echo.
echo  Shill Bidding Detection
echo  =======================
echo.

rem --- 1. Python -------------------------------------------------------------
if exist "%VENV_PY%" goto have_venv
set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY (
    where python >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo  [ERROR] Python was not found. Install Python 3.11 or newer from
    echo          https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    goto fail
)
echo  [1/3] Creating the virtual environment (first run only)...
%PY% -m venv .venv
if errorlevel 1 (
    echo  [ERROR] Could not create the virtual environment.
    goto fail
)

:have_venv
rem --- 2. Packages ------------------------------------------------------------
if exist ".venv\.requirements_installed" goto have_packages
echo  [2/3] Installing packages (first run only, a few minutes)...
"%VENV_PY%" -m pip install --upgrade pip >nul
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo  [ERROR] Package installation failed. Check your internet connection and try again.
    goto fail
)
echo installed> ".venv\.requirements_installed"

:have_packages
rem --- 3. Trained models ------------------------------------------------------
set "NEED_TRAINING="
if not exist "models\trained\best_model.joblib" set "NEED_TRAINING=1"
if not exist "models\trained\live_model.joblib" set "NEED_TRAINING=1"
if not exist "data\processed\shill_bidding_clean.csv" set "NEED_TRAINING=1"
if not defined NEED_TRAINING goto have_models
echo  [3/3] Training the models (first run only, about 11 minutes)...
"%VENV_PY%" run_pipeline.py
if errorlevel 1 (
    echo  [ERROR] Training failed. See logs\project.log for details.
    goto fail
)

:have_models
rem --- Pick a free port ---------------------------------------------------------
set "PORT="
for %%P in (8501 8502 8503 8504 8505) do (
    if not defined PORT (
        netstat -ano | findstr /R /C:":%%P .*LISTENING" >nul || set "PORT=%%P"
    )
)
if not defined PORT (
    echo  [ERROR] Ports 8501-8505 are all in use. Close other dashboards and try again.
    goto fail
)
set "URL=http://localhost:%PORT%/%PAGE%"

rem --- Open the browser as soon as the server answers (skip with NO_BROWSER=1) ----
if "%NO_BROWSER%"=="1" goto launch
start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "for ($i = 0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://localhost:%PORT%' | Out-Null; Start-Process '%URL%'; exit } catch { Start-Sleep -Seconds 1 } }"

:launch
echo.
echo  Starting the dashboard at %URL%
echo  Your browser will open automatically. Close this window to stop the app.
echo.
"%VENV_PY%" -m streamlit run app.py --server.port %PORT% --server.headless true --browser.gatherUsageStats false
goto end

:fail
echo.
pause
exit /b 1

:end
endlocal
