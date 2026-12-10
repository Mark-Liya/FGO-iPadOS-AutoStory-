@echo off
cd /d "%~dp0"
echo ====================================================
echo   Step 1: Start iPadOS 17/18 Tunneld (Run as Admin)
echo ====================================================
echo.
"%~dp0.venv\Scripts\python.exe" -m pymobiledevice3 remote tunneld
echo.
echo [Exited with code %ERRORLEVEL%]
pause
