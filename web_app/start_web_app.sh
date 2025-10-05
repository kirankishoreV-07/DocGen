#!/bin/bash

# API Documentation Generator Web App Startup Script

echo "🚀 Starting API Documentation Generator Web App"
echo "================================================"

# Check if virtual environment exists
if [ ! -d "../venv" ]; then
    echo "❌ Virtual environment not found. Please run setup first."
    exit 1
fi

# Activate virtual environment
source ../venv/bin/activate

# Check if required packages are installed
python -c "import flask, sys; print('✅ Flask installed')" 2>/dev/null || {
    echo "📦 Installing Flask..."
    pip install Flask Werkzeug
}

# Check if AI components are available
python -c "import sys; sys.path.append('../src'); from parser import PythonParser; print('✅ AI components ready')" 2>/dev/null || {
    echo "❌ AI components not found. Please ensure the core system is set up."
    exit 1
}

echo ""
echo "🌟 Starting web server..."
echo "📍 Open your browser to: http://localhost:5000"
echo "🔧 Press Ctrl+C to stop the server"
echo ""

# Start the Flask app
python app.py
