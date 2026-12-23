@echo off
rem FourGig - double-click to start. Close this window to stop everything.
title FourGig
cd /d "%~dp0"

set "PY=python"
where python >nul 2>nul || set "PY=py -3"
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python 3 is needed to run this app: https://www.python.org/downloads/
  pause
  exit /b 1
)

%PY% server.py %*
if errorlevel 1 pause
