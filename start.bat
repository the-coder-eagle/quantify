@echo off
setlocal
title Quantify AI
cd /d "%~dp0" || goto :failed
set "PORT=57921"
set "APP_PATH=%CD%\app.py"
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
set "LOCK=requirements-lock.txt"
set "INSTALLED=.venv\installed-requirements.txt"

rem Reopen this dashboard if its server is already listening.
powershell -NoProfile -Command "$listener = Get-NetTCPConnection -State Listen -LocalPort %PORT% -ErrorAction SilentlyContinue | Select-Object -First 1; if (-not $listener) { exit 0 }; $proc = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $listener.OwningProcess); if ($proc.CommandLine -and $proc.CommandLine.Contains($env:APP_PATH) -and $proc.CommandLine.Contains('streamlit run')) { exit 2 }; exit 1"
if errorlevel 3 goto :failed
if errorlevel 2 (
    start "" "http://localhost:%PORT%"
    exit /b 0
)
if errorlevel 1 (
    echo Port %PORT% is in use by another application.
    goto :failed
)

where uv >nul 2>&1 && set "HAS_UV=1" || set "HAS_UV="
if not exist "%VENV_PY%" (
    echo Creating Python environment...
    if defined HAS_UV (
        uv venv --python 3.12 .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto :failed
)

fc /b "%LOCK%" "%INSTALLED%" >nul 2>&1 && goto :launch
echo Installing dependencies...
if defined HAS_UV (
    uv pip install --python "%VENV_PY%" -r "%LOCK%"
) else (
    "%VENV_PY%" -m ensurepip || goto :failed
    "%VENV_PY%" -m pip install -r "%LOCK%"
)
if errorlevel 1 goto :failed
copy /y "%LOCK%" "%INSTALLED%" >nul || goto :failed

:launch
echo Starting Quantify at http://localhost:%PORT%
"%VENV_PY%" -m streamlit run "%APP_PATH%" --server.address 127.0.0.1 --server.port %PORT% --server.headless false --server.showEmailPrompt false
if errorlevel 1 goto :failed
exit /b 0

:failed
echo Quantify could not start. See the message above.
pause
exit /b 1
