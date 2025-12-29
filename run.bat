@echo off
echo Starting Phishing Detector...
echo.

REM Check if virtual environment exists
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)

REM Parse arguments
if "%1"=="web" (
    echo Starting Web Interface at http://127.0.0.1:5000
    python web_app.py
) else if "%1"=="cli" (
    python detector.py --interactive
) else if "%1"=="" (
    echo.
    echo Usage: run.bat [mode]
    echo.
    echo Modes:
    echo   web   - Start web interface
    echo   cli   - Start command line interface
    echo.
    echo Or run directly:
    echo   python detector.py --url "http://example.com"
    echo   python web_app.py
    echo.
) else (
    python detector.py %*
)
