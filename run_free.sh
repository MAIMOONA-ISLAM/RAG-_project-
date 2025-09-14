#!/bin/bash
echo "🚀 Starting DocuMind AI (Free Version - No API Key Required)..."
echo "=============================================================="
# Activate virtual environment
source venv/bin/activate
# Check if required packages are installed
echo "📦 Checking dependencies..."
python -c "import streamlit, langchain, langchain_community, faiss; print('✅ All packages imported successfully!')"
echo "🌐 Starting Streamlit application..."
echo "The app will open in your default web browser"
echo "Press Ctrl+C to stop the application"
echo "=============================================================="
STREAMLIT_SERVER_PORT=8505 STREAMLIT_SERVER_FILE_WATCHER_TYPE=none streamlit run simple_app_free_gemini.py --server.port=8505
