@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_app.ps1" %*
if errorlevel 1 (
    echo.
    echo [DroneToMap] Launcher exited with error code %errorlevel%.
    pause
)
endlocal
