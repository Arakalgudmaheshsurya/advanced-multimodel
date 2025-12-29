#!/bin/bash

echo "============================================"
echo "  Phishing Detector Setup - Unix/Mac"
echo "============================================"
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 is not installed"
    echo "Please install Python 3.8+ first"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python $PYTHON_VERSION"

# Create virtual environment
echo "[1/3] Creating virtual environment..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to create virtual environment"
    exit 1
fi

# Activate virtual environment
echo "[2/3] Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "[3/3] Installing dependencies..."
echo ""
echo "Choose installation type:"
echo "  1. Minimal (just detection, fast install)"
echo "  2. Full (includes training capabilities)"
echo ""
read -p "Enter 1 or 2: " choice

if [ "$choice" == "1" ]; then
    pip install -r requirements-minimal.txt
else
    pip install -r requirements.txt
fi

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "To use the detector:"
echo ""
echo "  1. Activate the virtual environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. Run the CLI:"
echo "     python detector.py --interactive"
echo ""
echo "  3. Or run the Web Interface:"
echo "     python web_app.py"
echo "     Then open http://127.0.0.1:5000 in browser"
echo ""
echo "============================================"
