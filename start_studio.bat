@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0local-studio\start.ps1"
if errorlevel 1 (
  echo Echec du demarrage. Consultez le message ci-dessus.
  pause
  exit /b 1
)
