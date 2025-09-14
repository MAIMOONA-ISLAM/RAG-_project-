# AI PDF Q&A Assistant (Simple Version)

A lightweight AI-powered PDF Question & Answer assistant built with LangChain, Streamlit, and OpenAI. This simplified version uses FAISS for vector storage instead of ChromaDB for faster setup.

## Features

- 📄 **PDF Document Processing**: Upload and process PDF files
- 🤖 **AI-Powered Q&A**: Ask questions and get intelligent answers based on document content
- 🔍 **Semantic Search**: Find relevant information using vector similarity search
- 📚 **Source Attribution**: See which parts of the documents were used to answer your questions
- 🎨 **Modern UI**: Clean, intuitive interface built with Streamlit

## Quick Start

1. **Activate virtual environment**:
   ```bash
   source venv/bin/activate
   ```

2. **Set up your OpenAI API key**:
   - Create a `.env` file with: `OPENAI_API_KEY=your_api_key_here`
   - Or enter it directly in the app's sidebar

3. **Run the application**:
   ```bash
   streamlit run simple_app.py
   ```

4. **Upload your PDF files** in the "Upload Documents" tab
5. **Ask questions** in the "Ask Questions" tab

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection for API calls

## File Structure

```
AI PDF Q&A Assistant/
├── simple_app.py           # Main Streamlit application (simplified)
├── requirements_simple.txt # Python dependencies (minimal)
├── .env.example           # Environment variables template
├── README_simple.md       # This file
└── venv/                  # Virtual environment
```

## How It Works

1. **PDF Processing**: PDFs are uploaded and processed using PyPDF
2. **Text Chunking**: Documents are split into manageable chunks
3. **Vector Embeddings**: Chunks are embedded using OpenAI's embedding model
4. **Vector Storage**: Embeddings are stored in FAISS for fast similarity search
5. **Question Answering**: When you ask a question, similar chunks are retrieved and sent to OpenAI for answer generation

## Troubleshooting

- **"No module named 'langchain'"**: Make sure you're in the virtual environment (`source venv/bin/activate`)
- **"OpenAI API key not found"**: Set your API key in the sidebar or `.env` file
- **"Error processing PDF"**: Ensure the PDF file is not corrupted and is a valid PDF format

## Notes

This is a simplified version that uses FAISS instead of ChromaDB for faster setup. For production use, consider using the full version with ChromaDB for better persistence and scalability.
