#!/bin/bash
echo "🚀 Starting DocuMind AI (Google Gemini Version)..."
echo "================================================"
# Activate virtual environment
source venv/bin/activate
# Check if required packages are installed
echo "📦 Checking dependencies..."
python -c "import streamlit, langchain, langchain_community, google.generativeai, faiss; print('✅ All packages imported successfully!')"
echo "🔑 Loading environment variables..."
# Load environment variables (if .env exists)
if [ -f .env ]; then
    echo "✅ Environment file found"
    export $(grep -v '^#' .env | xargs)
else
    echo "⚠️ .env file not found. Please create one with GEMINI_API_KEY."
fi
echo "🌐 Starting Streamlit application..."
echo "The app will open in your default web browser"
echo "Press Ctrl+C to stop the application"
echo "================================================"
STREAMLIT_SERVER_PORT=8504 STREAMLIT_SERVER_FILE_WATCHER_TYPE=none streamlit run simple_app_gemini.py --server.port=8504
