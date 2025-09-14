"""
DocuMind AI - PDF Q&A Assistant (Google Gemini Version)
"""
import streamlit as st
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any
import json

# Import LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

# Page configuration
st.set_page_config(
    page_title="DocuMind AI - PDF Q&A Assistant (Gemini)",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #4285f4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4285f4;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #4285f4;
    }
    .error-box {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #f44336;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #4caf50;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = None
    if 'qa_chain' not in st.session_state:
        st.session_state.qa_chain = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []

def load_environment_variables():
    """Load environment variables from .env file if it exists."""
    env_file = ".env"
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value

def validate_gemini_api_key(api_key: str) -> bool:
    """Validate Google Gemini API key format."""
    if not api_key or api_key == "your_gemini_api_key_here":
        return False
    if not api_key.startswith("AIza"):
        return False
    if len(api_key) < 20:
        return False
    return True

def process_pdf_file(pdf_file) -> List[Dict[str, Any]]:
    """Process a single PDF file and return document chunks."""
    try:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(pdf_file.getbuffer())
            tmp_file_path = tmp_file.name
        
        # Load PDF
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        return chunks
        
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return []

def create_vectorstore(documents: List[Dict[str, Any]], api_key: str) -> FAISS:
    """Create FAISS vector store from documents using Gemini embeddings."""
    try:
        # Create Gemini embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        
        # Create vector store
        vectorstore = FAISS.from_documents(documents, embeddings)
        
        return vectorstore
        
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None

def create_qa_chain(vectorstore: FAISS, api_key: str, model_name: str = "gemini-pro") -> RetrievalQA:
    """Create RAG QA chain from vector store using Gemini."""
    try:
        # Create Gemini LLM
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.1,
            google_api_key=api_key
        )
        
        # Create retriever
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        
        # Create custom prompt
        prompt_template = """You are DocuMind AI — an intelligent assistant that answers questions from uploaded PDFs.  
        The user will upload a PDF and ask questions about it.

        Your role:
        - Use the extracted PDF text and retrieved chunks to answer.
        - Provide accurate, concise, and beginner-friendly answers.
        - Always cite the **page number** or **section** when possible.
        - If the answer isn't in the PDF, reply:
          "I couldn't find this information in the document."

        Formatting guidelines:
        - Use **clear sentences**.
        - Use **bullet points** or **numbered lists** when needed.
        - Highlight important terms in **bold**.
        - Keep answers short but informative.

        Behavior rules:
        - Don't hallucinate.
        - Don't include irrelevant info.
        - Stay focused on the PDF content.
        - Always maintain a professional and friendly tone.

        Context:
        {context}

        Question: {question}

        Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        return qa_chain
        
    except Exception as e:
        st.error(f"Error creating QA chain: {str(e)}")
        return None

def display_answer(response: Dict[str, Any]):
    """Display the answer and sources in a formatted way."""
    st.markdown('<div class="answer-box">', unsafe_allow_html=True)
    st.markdown("### 🤖 DocuMind AI Answer (Powered by Gemini)")
    st.write(response['result'])
    st.markdown('</div>', unsafe_allow_html=True)
    
    if response.get('source_documents'):
        st.markdown("### 📚 Sources")
        for i, doc in enumerate(response['source_documents'], 1):
            st.markdown(f'<div class="source-box">', unsafe_allow_html=True)
            st.markdown(f"**Source {i}:**")
            st.write(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
            if doc.metadata:
                st.markdown(f"*Metadata: {doc.metadata}*")
            st.markdown('</div>', unsafe_allow_html=True)

def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Load environment variables
    load_environment_variables()
    
    # Header
    st.markdown('<h1 class="main-header">📚 DocuMind AI - PDF Q&A Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Powered by Google Gemini - Upload PDFs and ask questions with AI-powered answers</p>', unsafe_allow_html=True)
    
    # Info box about Gemini
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.info("🚀 **Powered by Google Gemini**: This version uses Google's advanced Gemini AI model for more accurate and contextual responses!")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
            help="Enter your Google Gemini API key to use the AI features"
        )
        
        # Validate API key
        if api_key:
            if validate_gemini_api_key(api_key):
                st.success("✅ Valid Gemini API key format")
                os.environ["GEMINI_API_KEY"] = api_key
            else:
                st.error("❌ Invalid API key format. Please enter a valid Gemini API key starting with 'AIza'")
        else:
            st.warning("⚠️ Please enter your Gemini API key")
        
        # Model selection
        model_name = st.selectbox(
            "Gemini Model",
            ["gemini-pro", "gemini-pro-vision"],
            index=0,
            help="Select the Gemini model to use"
        )
        
        # Retrieval settings
        st.subheader("🔍 Retrieval Settings")
        num_sources = st.slider(
            "Number of sources to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            help="Number of document chunks to retrieve for answering questions"
        )
        
        # API Key help
        st.subheader("🔑 Get API Key")
        st.markdown("""
        To get your Gemini API key:
        1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
        2. Sign in with your Google account
        3. Click "Create API Key"
        4. Copy the key and paste it above
        """)
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📄 Upload Documents", "❓ Ask Questions", "📊 Document Status"])
    
    with tab1:
        st.header("Upload PDF Documents")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF files to create your knowledge base"
        )
        
        if uploaded_files:
            st.session_state.uploaded_files = uploaded_files
            
            if st.button("🚀 Process Documents", type="primary"):
                if not api_key or not validate_gemini_api_key(api_key):
                    st.markdown('<div class="error-box">', unsafe_allow_html=True)
                    st.error("❌ Please enter a valid Gemini API key in the sidebar")
                    st.markdown('</div>', unsafe_allow_html=True)
                    return
                
                with st.spinner("Processing PDF documents..."):
                    all_chunks = []
                    
                    for uploaded_file in uploaded_files:
                        st.write(f"Processing {uploaded_file.name}...")
                        chunks = process_pdf_file(uploaded_file)
                        all_chunks.extend(chunks)
                        st.success(f"✅ Processed {uploaded_file.name}: {len(chunks)} chunks")
                    
                    if all_chunks:
                        # Create vector store
                        with st.spinner("Creating vector database with Gemini embeddings..."):
                            vectorstore = create_vectorstore(all_chunks, api_key)
                            
                            if vectorstore:
                                st.session_state.vectorstore = vectorstore
                                
                                # Create QA chain
                                with st.spinner("Initializing DocuMind AI with Gemini..."):
                                    qa_chain = create_qa_chain(vectorstore, api_key, model_name)
                                    
                                    if qa_chain:
                                        st.session_state.qa_chain = qa_chain
                                        st.session_state.documents_loaded = True
                                        
                                        st.markdown('<div class="success-box">', unsafe_allow_html=True)
                                        st.success("🎉 Documents processed successfully! DocuMind AI is ready to answer your questions with Gemini.")
                                        st.markdown('</div>', unsafe_allow_html=True)
                                    else:
                                        st.error("❌ Failed to create AI assistant")
                            else:
                                st.error("❌ Failed to create vector database")
                    else:
                        st.error("❌ No documents were processed successfully")
    
    with tab2:
        st.header("Ask Questions")
        
        if not st.session_state.documents_loaded:
            st.warning("⚠️ Please upload and process PDF documents first.")
            st.info("Go to the 'Upload Documents' tab to get started.")
        else:
            # Question input
            question = st.text_area(
                "Enter your question:",
                placeholder="What is the main topic discussed in the documents?",
                height=100
            )
            
            if st.button("🔍 Get Answer", type="primary") and question:
                with st.spinner("DocuMind AI (Gemini) is thinking..."):
                    # Get answer from QA chain
                    response = st.session_state.qa_chain({"query": question})
                    
                    # Display answer
                    display_answer(response)
            
            # Example questions
            st.subheader("💡 Example Questions")
            example_questions = [
                "What is the main topic of this document?",
                "Can you summarize the key points?",
                "What are the main conclusions?",
                "Are there any specific recommendations mentioned?",
                "What methodology was used in this research?"
            ]
            
            for i, example in enumerate(example_questions, 1):
                if st.button(f"{i}. {example}", key=f"example_{i}"):
                    st.session_state.example_question = example
                    st.rerun()
    
    with tab3:
        st.header("Document Status")
        
        if st.session_state.documents_loaded:
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.success("✅ Documents are loaded and DocuMind AI (Gemini) is ready for questions")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display document statistics
            if st.session_state.vectorstore:
                try:
                    # Get some basic info about the vectorstore
                    st.metric("Vector Store Status", "Ready")
                    st.info("DocuMind AI database is loaded and ready for queries with Gemini")
                except:
                    st.info("Document statistics not available")
        else:
            st.warning("⚠️ No documents loaded")
            st.info("Upload PDF files in the 'Upload Documents' tab to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using [LangChain](https://langchain.com/), [Streamlit](https://streamlit.io/), and [Google Gemini](https://ai.google.dev/)"
    )

if __name__ == "__main__":
    main()
