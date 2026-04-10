@echo off
echo ===================================================
echo    Starting ML Student Digital Twin System
echo ===================================================

:: Activate virtual environment if it exists (Optional but recommended)
if exist "venv\Scripts\activate.bat" call venv\Scripts\activate.bat

echo Starting Flask backend...
start "Flask Backend" cmd /k "python backend\app.py"

echo.
echo ✅ Flask server is launching!
echo 👉 Access at: http://localhost:5000
echo.
pause