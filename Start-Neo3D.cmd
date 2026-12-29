@echo off
setlocal
cd /d "%~dp0"
if not defined NEO3D_TOOLS set "NEO3D_TOOLS=%USERPROFILE%\Downloads\EPIC"
"%NEO3D_TOOLS%\backend\.venv\Scripts\python.exe" -B "scripts\studio.py" %*
if errorlevel 1 pause
