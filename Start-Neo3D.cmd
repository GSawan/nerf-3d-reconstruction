@echo off
setlocal
cd /d "%~dp0"
if not defined NEO3D_TOOLS set "NEO3D_TOOLS=%USERPROFILE%\Downloads\EPIC"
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
