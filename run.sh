#!/bin/bash

# Check if virtual environment exists and activate
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

case "$1" in
    web)
        echo "Starting Web Interface at http://127.0.0.1:5000"
        python web_app.py
        ;;
    cli)
        python detector.py --interactive
        ;;
    "")
        echo ""
        echo "Usage: ./run.sh [mode]"
        echo ""
        echo "Modes:"
        echo "  web   - Start web interface"
        echo "  cli   - Start command line interface"
        echo ""
        echo "Or run directly:"
        echo "  python detector.py --url \"http://example.com\""
        echo "  python web_app.py"
        echo ""
        ;;
    *)
        python detector.py "$@"
        ;;
esac
