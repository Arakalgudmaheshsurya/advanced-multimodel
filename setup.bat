@echo off
echo ============================================
echo  Phishing Detector Setup - Windows
echo ============================================
echo.

REM Check Python version
python --version 2>NUL
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

echo [2/3] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/3] Installing dependencies...
echo.
echo Choose installation type:
echo   1. Minimal (just detection, fast install)
echo   2. Full (includes training capabilities)
echo.
set /p choice="Enter 1 or 2: "

if "%choice%"=="1" (
    pip install -r requirements-minimal.txt
) else (
    pip install -r requirements.txt
)

echo.
echo ============================================
echo  Setup Complete!
echo ============================================
echo.
echo To use the detector:
echo.
echo   1. Activate the virtual environment:
echo      venv\Scripts\activate
echo.
echo   2. Run the CLI:
echo      python detector.py --interactive
echo.
echo   3. Or run the Web Interface:
echo      python web_app.py
echo      Then open http://127.0.0.1:5000 in browser
echo.
echo ============================================
pause
