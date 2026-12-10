@echo off
cd /d "%~dp0"
echo ====================================================
echo   Step 4: Run FGO iPad Auto-Story Bot
echo ====================================================
"%~dp0.venv\Scripts\python.exe" fgo_story_bot.py
pause
