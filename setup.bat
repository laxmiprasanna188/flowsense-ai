@echo off
title Buildathon setup
cd /d "%~dp0"
echo Buildathon setup - one click install
echo.
where python >nul 2>&1
if errorlevel 1 (
  echo Python is not found. Install Python 3.12 and tick "Add python to PATH", then double-click setup.bat again.
  pause
  exit /b 1
)
where psql >nul 2>&1
if errorlevel 1 (
  echo psql is not found. Install PostgreSQL 17, add "C:\Program Files\PostgreSQL\17\bin" to PATH, then double-click setup.bat again.
  pause
  exit /b 1
)
echo.
echo Enter your Postgres password.
psql -U postgres -v ON_ERROR_STOP=0 -c "CREATE USER buildathon WITH PASSWORD 'buildathon';" -c "CREATE DATABASE buildathon OWNER buildathon;"
echo Database done.
echo.
echo Make the virtual environment and install - this takes a few minutes the first time.
cd anpr-backend
if not exist venv (
  python -m venv venv
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Install failed. Check the error above, then double-click setup.bat again.
  pause
  exit /b 1
)
if not exist .env (
  copy .env.example .env
) else (
  findstr /C:"DATABASE_URL=postgresql" .env >nul
  if errorlevel 1 (
    findstr /B "DATABASE_URL=" .env.example >> .env
    echo Added missing DATABASE_URL to .env - your other settings were kept.
  )
)
echo.
echo Create the tables.
python -m app.test_db
if errorlevel 1 (
  echo Database connection failed. Open anpr-backend\.env and set DATABASE_URL to the PostgreSQL user and database created above.
  pause
  exit /b 1
)
python -m app.create_tables
if errorlevel 1 (
  echo Could not create the database tables. Fix the error above, then double-click setup.bat again.
  pause
  exit /b 1
)
echo.
echo Fixing old tables, if any - this will ask for your Postgres password again.
psql -U postgres -d buildathon -v ON_ERROR_STOP=0 -c "GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO buildathon;" -c "GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO buildathon;" -c "ALTER TABLE IF EXISTS detections OWNER TO buildathon;" -c "ALTER TABLE IF EXISTS alerts OWNER TO buildathon;"
echo Old tables fixed, if there were any.
if not exist models (
  mkdir models
)
if exist models\yolov8-plate.pt (
  del models\yolov8-plate.pt
)
echo Download the plate model - about 22.5 MB.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest https://huggingface.co/Babblu2821/alpr-plate-detector/resolve/main/best.pt -OutFile models\yolov8-plate.pt"
echo.
echo Setup is done.
echo Next: double-click run.bat to start the backend, then open dashboard\dashboard.html
pause
