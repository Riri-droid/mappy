@echo off
echo ============================================
echo   MAPPY - Pavement Marking Detection System
echo ============================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created.
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install/update dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Generate sample images
echo.
echo Generating sample images...
python data\generate_samples.py

REM Start the server
echo.
echo ============================================
echo   Starting MAPPY Server
echo   Open http://localhost:5000 in your browser
echo ============================================
echo.
cd backend
python app.py

pause
