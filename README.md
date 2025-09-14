# DocuMind AI - PDF Q&A Assistant

A powerful AI-powered PDF Q&A assistant built with Streamlit, LangChain, and Google Gemini. Upload PDF documents and ask questions to get intelligent, contextual answers with source citations.

## 🌟 Features

- 📚 **PDF Document Processing**: Upload multiple PDF files and extract text content
- 🤖 **AI-Powered Q&A**: Powered by Google Gemini for intelligent, contextual responses
- 🔍 **RAG (Retrieval-Augmented Generation)**: Uses vector embeddings for accurate document retrieval
- 📄 **Source Citations**: Always provides page numbers and source references
- 🎨 **Modern UI**: Clean, intuitive interface built with Streamlit
- ⚡ **Fast Processing**: Efficient document processing and querying
- 🆓 **Free Version Available**: No API key required for basic functionality

## 🚀 Quick Start

### Option 1: Free Version (No API Key Required)
```bash
# Clone the repository
git clone https://github.com/MAIMOONA-ISLAM/RAG-_project-.git
cd RAG-_project-

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements_simple.txt

# Run the free version
./run_free.sh
```

### Option 2: Gemini Version (Advanced AI)
```bash
# Install Gemini dependencies
pip install -r requirements_gemini.txt

# Get your Gemini API key from https://makersuite.google.com/app/apikey
echo "GEMINI_API_KEY=your_actual_key_here" > .env

# Run the Gemini version
./run_gemini.sh
```

## 📋 Prerequisites

- Python 3.8 or higher
- For Gemini version: Google Gemini API key (free tier available)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/MAIMOONA-ISLAM/RAG-_project-.git
   cd RAG-_project-
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   # For free version
   pip install -r requirements_simple.txt
   
   # For Gemini version
   pip install -r requirements_gemini.txt
   ```

4. **Set up environment variables (Gemini version only)**
   ```bash
   echo "GEMINI_API_KEY=your_actual_key_here" > .env
   ```

## 🎯 Usage

1. **Start the application**
   ```bash
   # Free version (port 8505)
   ./run_free.sh
   
   # Gemini version (port 8504)
   ./run_gemini.sh
   ```

2. **Open your browser**
   - Free version: `http://localhost:8505`
   - Gemini version: `http://localhost:8504`

3. **Upload PDF documents**
   - Go to the "Upload Documents" tab
   - Select one or more PDF files
   - Click "Process Documents"

4. **Ask questions**
   - Go to the "Ask Questions" tab
   - Enter your question in the text area
   - Click "Get Answer" to get AI-powered responses

## 📁 Project Structure

```
RAG-_project-/
├── simple_app.py                 # Original OpenAI version
├── simple_app_fixed.py          # Fixed OpenAI version
├── simple_app_gemini.py         # Google Gemini version
├── simple_app_free_gemini.py    # Free version (no API key)
├── requirements.txt             # Original dependencies
├── requirements_simple.txt      # Simplified dependencies
├── requirements_gemini.txt      # Gemini dependencies
├── run_app.sh                   # Run original version
├── run_fixed.sh                 # Run fixed version
├── run_gemini.sh               # Run Gemini version
├── run_free.sh                 # Run free version
├── get_gemini_key.sh           # Helper script for API key
├── README.md                   # This file
├── README_simple.md            # Simple version docs
├── README_gemini.md            # Gemini version docs
└── .env                        # Environment variables (not in repo)
```

## 🔧 Configuration

### API Keys
- **Free Version**: No API key required
- **Gemini Version**: Get your free API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

### Model Selection (Gemini Version)
- **gemini-pro**: Standard model for text generation
- **gemini-pro-vision**: Enhanced model with vision capabilities

### Retrieval Settings
- Adjust the number of document chunks to retrieve
- More chunks = more context but slower processing

## 🧠 How It Works

1. **Document Processing**: PDFs are loaded and split into manageable chunks
2. **Vector Embeddings**: Text chunks are converted to vector embeddings
3. **Vector Storage**: Embeddings are stored in FAISS for fast similarity search
4. **Query Processing**: User questions are converted to embeddings and matched with relevant chunks
5. **AI Response**: AI generates contextual answers based on retrieved information

## 🆚 Version Comparison

| Feature | Free Version | Gemini Version |
|---------|-------------|----------------|
| **API Key Required** | ❌ No | ✅ Yes |
| **AI Quality** | Basic | Advanced |
| **Response Speed** | Fast | Moderate |
| **Cost** | Free | Free tier available |
| **Offline Use** | ✅ Yes | ❌ No |

## 🐛 Troubleshooting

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

## 📊 API Costs

- **Free Version**: Completely free, no API calls
- **Gemini Version**: Google offers a generous free tier
- Check [Google AI Pricing](https://ai.google.dev/pricing) for current rates

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this project.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [Google Gemini](https://ai.google.dev/)
- UI created with [Streamlit](https://streamlit.io/)
- Vector storage with [FAISS](https://faiss.ai/)

## 📞 Contact

- GitHub: [@MAIMOONA-ISLAM](https://github.com/MAIMOONA-ISLAM)
- Repository: [RAG-_project-](https://github.com/MAIMOONA-ISLAM/RAG-_project-)

---

**Made with ❤️ by MAIMOONA ISLAM**
