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
echo   Football Tactical AI - Tactical Hub Streamlit (Port 8501)
echo   Application : http://127.0.0.1:8501
echo ======================================================================
powershell -NoProfile -Command "try { $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8501/_stcore/health' -TimeoutSec 2; if ($health -eq 'ok') { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b 0
)
"venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false --browser.gatherUsageStats false
endlocal
