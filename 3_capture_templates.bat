@echo off
cd /d "%~dp0"
echo ====================================================
echo   Step 3: Interactive Template Capture Tool
echo ====================================================
"%~dp0.venv\Scripts\python.exe" tools\capture_template.py
pause
