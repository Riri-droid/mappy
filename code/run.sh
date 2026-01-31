#!/bin/bash
echo "============================================"
echo "  MAPPY - Pavement Marking Detection System"
echo "============================================"
echo

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Python3 is not installed"
    echo "Please install Python 3.8+"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created."
    echo
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install/update dependencies
echo
echo "Installing dependencies..."
pip install -r requirements.txt

# Generate sample images
echo
echo "Generating sample images..."
python data/generate_samples.py

# Start the server
echo
echo "============================================"
echo "  Starting MAPPY Server"
echo "  Open http://localhost:5000 in your browser"
echo "============================================"
echo
cd backend
python app.py
