@echo off
setlocal
cd /d "%~dp0"
if not defined NEO3D_TOOLS set "NEO3D_TOOLS=%USERPROFILE%\Downloads\EPIC"
if /i "%~1"=="--browser" (
  if exist "%NEO3D_TOOLS%\backend\.venv\Scripts\python.exe" (
    "%NEO3D_TOOLS%\backend\.venv\Scripts\python.exe" -B "scripts\browser_lab.py" %*
  ) else (
    py -3 -B "scripts\browser_lab.py" %*
  )
  if errorlevel 1 exit /b 1
  exit /b 0
)
if not exist "%NEO3D_TOOLS%\backend\.venv\Scripts\python.exe" (
  echo Native tools not found. See docs\setup.md and set NEO3D_TOOLS.
  pause
  exit /b 1
)
"%NEO3D_TOOLS%\backend\.venv\Scripts\python.exe" -B "scripts\studio.py" %*
if errorlevel 1 (
  pause
  exit /b 1
)
