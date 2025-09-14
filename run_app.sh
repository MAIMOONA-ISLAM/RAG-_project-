#!/bin/bash
echo "🚀 Starting AI PDF Q&A Assistant..."
echo "=================================="

# Activate virtual environment
source venv/bin/activate

# Check if required packages are installed
echo "📦 Checking dependencies..."
python -c "import streamlit, langchain, openai, faiss; print('✅ All packages available')" 2>/dev/null || {
    echo "❌ Missing packages. Installing..."
    pip install -r requirements_simple.txt
}

# Load environment variables
if [ -f .env ]; then
    echo "🔑 Loading environment variables..."
    export $(cat .env | grep -v '^#' | xargs)
fi

# Start the application
echo "🌐 Starting Streamlit application..."
echo "The app will open in your default web browser"
echo "Press Ctrl+C to stop the application"
echo "=================================="

streamlit run simple_app.py
