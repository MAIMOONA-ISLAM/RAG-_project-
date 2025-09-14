"""
DocuMind AI - PDF Q&A Assistant (Free Version - No API Key Required)
Uses local models and free alternatives
"""
import streamlit as st
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any
import json
import re

# Import LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_core.language_models.llms import LLM
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from typing import Any, List, Optional

# For free embeddings - using sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="DocuMind AI - Free PDF Q&A Assistant",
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

class SimpleEmbeddings:
    """Simple embeddings using TF-IDF for free alternative"""
    def __init__(self):
        self.documents = []
        self.vocab = set()
        self.tf_idf = {}
    
    def add_documents(self, texts):
        """Add documents for embedding"""
        self.documents = texts
        # Simple vocabulary building
        for text in texts:
            words = re.findall(r'\b\w+\b', text.lower())
            self.vocab.update(words)
        
        # Simple TF-IDF calculation
        for i, text in enumerate(texts):
            words = re.findall(r'\b\w+\b', text.lower())
            word_count = {}
            for word in words:
                word_count[word] = word_count.get(word, 0) + 1
            
            # TF
            tf = {word: count/len(words) for word, count in word_count.items()}
            
            # IDF
            idf = {}
            for word in self.vocab:
                doc_count = sum(1 for doc in texts if word in doc.lower())
                idf[word] = 1 + (len(texts) / (1 + doc_count))
            
            # TF-IDF
            self.tf_idf[i] = {word: tf.get(word, 0) * idf[word] for word in self.vocab}
    
    def embed_documents(self, texts):
        """Create embeddings for documents"""
        self.add_documents(texts)
        embeddings = []
        for i in range(len(texts)):
            embedding = [self.tf_idf[i].get(word, 0) for word in sorted(self.vocab)]
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, query):
        """Create embedding for query"""
        words = re.findall(r'\b\w+\b', query.lower())
        word_count = {}
        for word in words:
            word_count[word] = word_count.get(word, 0) + 1
        
        # TF
        tf = {word: count/len(words) for word, count in word_count.items()}
        
        # IDF
        idf = {}
        for word in self.vocab:
            doc_count = sum(1 for doc in self.documents if word in doc.lower())
            idf[word] = 1 + (len(self.documents) / (1 + doc_count))
        
        # TF-IDF
        embedding = [tf.get(word, 0) * idf.get(word, 0) for word in sorted(self.vocab)]
        return embedding

class SimpleLLM(LLM):
    """Simple LLM using pattern matching for free alternative"""
    
    @property
    def _llm_type(self) -> str:
        return "simple_pattern_matcher"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Simple response generation"""
        # Simple pattern-based responses
        response = self.generate_simple_response(prompt)
        return response
    
    def generate_simple_response(self, query):
        """Generate simple response based on patterns"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['what', 'what is', 'define', 'explain']):
            return f"Based on the document content, here's what I found about your question: '{query}'. Please check the sources below for detailed information."
        elif any(word in query_lower for word in ['how', 'how to', 'method', 'process']):
            return f"Here's the process or method related to your question: '{query}'. The sources below contain step-by-step information."
        elif any(word in query_lower for word in ['why', 'reason', 'cause']):
            return f"The reason or explanation for '{query}' can be found in the document sources below."
        elif any(word in query_lower for word in ['when', 'time', 'date']):
            return f"Timeline information for '{query}' is available in the sources below."
        elif any(word in query_lower for word in ['where', 'location', 'place']):
            return f"Location or place information for '{query}' is mentioned in the sources below."
        else:
            return f"I found relevant information about '{query}' in the document. Please review the sources below for detailed answers."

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

def create_vectorstore(documents: List[Dict[str, Any]]) -> FAISS:
    """Create FAISS vector store from documents using free embeddings."""
    try:
        # Extract text from documents
        texts = [doc.page_content for doc in documents]
        
        # Use free embeddings
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            # Use sentence transformers if available
            embeddings = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings_list = embeddings.encode(texts)
        else:
            # Use simple TF-IDF embeddings
            embeddings = SimpleEmbeddings()
            embeddings_list = embeddings.embed_documents(texts)
        
        # Create vector store
        vectorstore = FAISS.from_embeddings(
            text_embeddings=list(zip(texts, embeddings_list)),
            embedding=embeddings
        )
        
        return vectorstore
        
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None

def create_qa_chain(vectorstore: FAISS) -> RetrievalQA:
    """Create RAG QA chain from vector store using free LLM."""
    try:
        # Create simple LLM
        llm = SimpleLLM()
        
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
    st.markdown("### 🤖 DocuMind AI Answer (Free Version)")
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
    
    # Header
    st.markdown('<h1 class="main-header">📚 DocuMind AI - Free PDF Q&A Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload PDFs and ask questions - No API key required!</p>', unsafe_allow_html=True)
    
    # Info box about free version
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.info("🆓 **Free Version**: This version uses local models and doesn't require any API keys. Perfect for testing and basic Q&A!")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model info
        st.subheader("🤖 AI Model")
        st.info("Using **Simple Pattern Matcher** - Free local model")
        
        # Retrieval settings
        st.subheader("🔍 Retrieval Settings")
        num_sources = st.slider(
            "Number of sources to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            help="Number of document chunks to retrieve for answering questions"
        )
    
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
                with st.spinner("Processing PDF documents..."):
                    all_chunks = []
                    
                    for uploaded_file in uploaded_files:
                        st.write(f"Processing {uploaded_file.name}...")
                        chunks = process_pdf_file(uploaded_file)
                        all_chunks.extend(chunks)
                        st.success(f"✅ Processed {uploaded_file.name}: {len(chunks)} chunks")
                    
                    if all_chunks:
                        # Create vector store
                        with st.spinner("Creating vector database..."):
                            vectorstore = create_vectorstore(all_chunks)
                            
                            if vectorstore:
                                st.session_state.vectorstore = vectorstore
                                
                                # Create QA chain
                                with st.spinner("Initializing DocuMind AI..."):
                                    qa_chain = create_qa_chain(vectorstore)
                                    
                                    if qa_chain:
                                        st.session_state.qa_chain = qa_chain
                                        st.session_state.documents_loaded = True
                                        
                                        st.markdown('<div class="success-box">', unsafe_allow_html=True)
                                        st.success("🎉 Documents processed successfully! DocuMind AI is ready to answer your questions.")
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
                with st.spinner("DocuMind AI is thinking..."):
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
            st.success("✅ Documents are loaded and DocuMind AI is ready for questions")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display document statistics
            if st.session_state.vectorstore:
                try:
                    # Get some basic info about the vectorstore
                    st.metric("Vector Store Status", "Ready")
                    st.info("DocuMind AI database is loaded and ready for queries")
                except:
                    st.info("Document statistics not available")
        else:
            st.warning("⚠️ No documents loaded")
            st.info("Upload PDF files in the 'Upload Documents' tab to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using [LangChain](https://langchain.com/), [Streamlit](https://streamlit.io/), and **Free Local Models**"
    )

if __name__ == "__main__":
    main()
