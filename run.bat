@echo off
cd /d "%~dp0"
if not exist anpr-backend\.env (
  copy anpr-backend\.env.example anpr-backend\.env >nul
  echo Created anpr-backend\.env from .env.example - it already has DATABASE_URL for your local database.
)
start "Backend" cmd /k "cd anpr-backend && venv\Scripts\activate && uvicorn app.main:app --reload"
timeout /t 5 /nobreak >nul
start "" "dashboard\dashboard.html"
exit
