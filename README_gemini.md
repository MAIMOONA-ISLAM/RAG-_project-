# DocuMind AI - PDF Q&A Assistant (Google Gemini Version)

A powerful AI-powered PDF Q&A assistant built with Streamlit, LangChain, and Google Gemini. Upload PDF documents and ask questions to get intelligent, contextual answers with source citations.

## Features

- 📚 **PDF Document Processing**: Upload multiple PDF files and extract text content
- 🤖 **AI-Powered Q&A**: Powered by Google Gemini for intelligent, contextual responses
- 🔍 **RAG (Retrieval-Augmented Generation)**: Uses vector embeddings for accurate document retrieval
- 📄 **Source Citations**: Always provides page numbers and source references
- 🎨 **Modern UI**: Clean, intuitive interface built with Streamlit
- ⚡ **Fast Processing**: Efficient document processing and querying

## Prerequisites

- Python 3.8 or higher
- Google Gemini API key (free tier available)

## Installation

1. **Clone or download this project**
   ```bash
   # If you have git
   git clone <repository-url>
   cd DocuMind-AI
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements_gemini.txt
   ```

4. **Get your Google Gemini API key**
   - Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Sign in with your Google account
   - Click "Create API Key"
   - Copy the API key

5. **Set up environment variables**
   ```bash
   echo "GEMINI_API_KEY=your_actual_api_key_here" > .env
   ```

## Usage

1. **Start the application**
   ```bash
   ./run_gemini.sh
   ```
   Or manually:
   ```bash
   source venv/bin/activate
   streamlit run simple_app_gemini.py --server.port=8504
   ```

2. **Open your browser**
   - The app will automatically open at `http://localhost:8504`
   - If not, manually navigate to the URL

3. **Upload PDF documents**
   - Go to the "Upload Documents" tab
   - Select one or more PDF files
   - Click "Process Documents"

4. **Ask questions**
   - Go to the "Ask Questions" tab
   - Enter your question in the text area
   - Click "Get Answer" to get AI-powered responses

## Configuration

### API Key
- Enter your Gemini API key in the sidebar
- The app validates the key format automatically

### Model Selection
- **gemini-pro**: Standard model for text generation
- **gemini-pro-vision**: Enhanced model with vision capabilities

### Retrieval Settings
- Adjust the number of document chunks to retrieve
- More chunks = more context but slower processing

## How It Works

1. **Document Processing**: PDFs are loaded and split into manageable chunks
2. **Vector Embeddings**: Text chunks are converted to vector embeddings using Gemini
3. **Vector Storage**: Embeddings are stored in FAISS for fast similarity search
4. **Query Processing**: User questions are converted to embeddings and matched with relevant chunks
5. **AI Response**: Gemini generates contextual answers based on retrieved information

## Troubleshooting

### Common Issues

1. **"Invalid API key format"**
   - Ensure your API key starts with "AIza"
   - Check that the key is complete and not truncated

2. **"Error creating vector store"**
   - Verify your API key is valid and has sufficient quota
   - Check your internet connection

3. **"inotify watch limit reached"**
   - The app runs with file watcher disabled to avoid this issue
   - If you still encounter this, restart your system

### Getting Help

- Check the console output for detailed error messages
- Ensure all dependencies are installed correctly
- Verify your API key has the necessary permissions

## API Costs

- Google Gemini offers a generous free tier
- Check [Google AI Pricing](https://ai.google.dev/pricing) for current rates
- The app is optimized to minimize API calls

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this project.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [Google Gemini](https://ai.google.dev/)
- UI created with [Streamlit](https://streamlit.io/)
- Vector storage with [FAISS](https://faiss.ai/)
