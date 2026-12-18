@echo off
cd /d "%~dp0"
echo ====================================================
echo   Step 2: Forward 8100 and Start WDA (Fast Mode)
echo ====================================================
echo.
set "PY=%~dp0.venv\Scripts\python.exe"

echo [1/2] Starting TCP port forward 8100 to 8100...
start "WDA-Forward-8100" /BELOWNORMAL cmd /k ""%PY%" -m pymobiledevice3 usbmux forward 8100 8100"

echo.
echo [2/2] Checking Developer Image and starting WDA via go-ios...
"%PY%" tools\launch_wda.py
echo.
echo [Exited with code %ERRORLEVEL%]
pause
