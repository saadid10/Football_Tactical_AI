@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Environnement virtuel Python introuvable. Suivez docs\installation_equipe.md.
  pause
  exit /b 1
)
echo ======================================================================
echo   Football Tactical AI - Tracking SkillCorner Open Data (Port 8502)
echo   Application : http://127.0.0.1:8502
echo ======================================================================
"venv\Scripts\python.exe" -m streamlit run skillcorner_dashboard.py --server.address 127.0.0.1 --server.port 8502 --server.headless false --browser.gatherUsageStats false
endlocal
