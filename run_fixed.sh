#!/bin/bash

echo "🚀 Starting DocuMind AI (Fixed Version)..."
echo "=========================================="

# Activate virtual environment
source venv/bin/activate

# Check if required packages are installed
echo "📦 Checking dependencies..."
python -c "import streamlit, langchain, langchain_community, openai, faiss; print('✅ All packages available')" 2>/dev/null || {
    echo "❌ Missing dependencies. Installing..."
    pip install -r requirements_simple.txt
}

# Load environment variables
echo "🔑 Loading environment variables..."
if [ -f .env ]; then
    echo "✅ Environment file found"
else
    echo "⚠️ Creating .env file with placeholders"
    echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
    echo "HUGGINGFACE_API_TOKEN=your_huggingface_token_here" >> .env
fi

# Start Streamlit with inotify disabled
echo "🌐 Starting Streamlit application..."
echo "The app will open in your default web browser"
echo "Press Ctrl+C to stop the application"
echo "=========================================="

# Run with inotify disabled to avoid the watch limit issue
STREAMLIT_SERVER_FILE_WATCHER_TYPE=none streamlit run simple_app_fixed.py --server.port=8503
