@echo off
rem Double-click to open DroneToMap. The first run on a computer offers to install what is missing.
setlocal
cd /d "%~dp0"
title DroneToMap - keep this window open

if not exist "C:\d2m_cache\venv\Scripts\d2m-api.exe" goto setup
if not exist "frontend\node_modules" goto setup
goto start

:setup
echo DroneToMap is not installed on this computer yet.
echo Installing needs Python, Node.js and an internet connection, and downloads several GB.
choice /c YN /m "Install now"
if errorlevel 2 goto end
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup_env.ps1"
if errorlevel 1 goto failed

:start
echo Starting DroneToMap. The browser opens by itself.
echo Keep this window open while you use it. Close it to stop.
call "scripts\launch_app.bat" %*
goto end

:failed
echo.
echo The installation did not finish. The reason is written above.
pause

:end
endlocal
