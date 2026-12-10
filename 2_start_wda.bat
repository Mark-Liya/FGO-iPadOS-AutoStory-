@echo off
cd /d "%~dp0"
echo ====================================================
echo   Step 2: Mount Image, Forward 8100, and Start WDA
echo ====================================================
echo.
set "PY=%~dp0.venv\Scripts\python.exe"

echo [1/3] Auto-mounting Developer Disk Image (if needed)...
"%PY%" -m pymobiledevice3 mounter auto-mount

echo.
echo [2/3] Starting TCP port forward 8100 to 8100...
start "WDA-Forward-8100" /BELOWNORMAL cmd /k ""%PY%" -m pymobiledevice3 usbmux forward 8100 8100"

echo.
echo [3/3] Starting WDA via go-ios (auto-detects Bundle ID)...
"%PY%" tools\launch_wda.py
echo.
echo [Exited with code %ERRORLEVEL%]
pause
