import os
import streamlit as st
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# Page Configuration (Branding)
st.set_page_config(
    page_title="RAGZero",
    page_icon="🛡️",
    layout="wide"
)

# Constants
LLM_MODEL = "deepseek-r1:8b"
PDF_DIRECTORY = "chat-with-pdf/pdfs/"

# Ensure the directory exists
os.makedirs(PDF_DIRECTORY, exist_ok=True)

# Initialize embeddings and model
# Ensure you have pulled the model: `ollama pull deepseek-r1:8b`
embeddings = OllamaEmbeddings(model=LLM_MODEL)
model = OllamaLLM(model=LLM_MODEL)

# Global variable for vector store
vector_db = None

# Prompt template
template = """
You are a secure, private document assistant. Use the retrieved context below to answer the question.
If the answer is not in the context, state that you do not know. Keep answers concise and professional.

Question: {question} 
Context: {context} 
Answer:
"""

def upload_pdf(file):
    """Save the uploaded PDF to the local directory."""
    try:
        file_path = os.path.join(PDF_DIRECTORY, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
        return file_path
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

def load_pdf(file_path):
    """Load PDF content using PDFPlumber."""
    try:
        loader = PDFPlumberLoader(file_path)
        return loader.load()
    except Exception as e:
        st.error(f"Error loading PDF: {e}")
        return None

def split_text(documents):
    """Split documents into semantic chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200, 
        add_start_index=True
    )
    return text_splitter.split_documents(documents)

def index_docs(documents):
    """Index documents using FAISS (Vector Store)."""
    global vector_db
    # specific change to match Resume: FAISS instead of InMemory
    vector_db = FAISS.from_documents(documents, embeddings)

def retrieve_docs(query):
    """Retrieve relevant documents using FAISS similarity search."""
    if vector_db:
        return vector_db.similarity_search(query)
    return []

def answer_question(question, documents):
    """Generate answer using Local LLM."""
    context = "\n\n".join([doc.page_content for doc in documents])
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | model
    return chain.invoke({"question": question, "context": context})

# --- UI Layout ---

# Sidebar Branding
with st.sidebar:
    st.divider()
    st.markdown("### 👨‍💻 Engineering")
    st.info("Built by **Gaurang Palekar**")
    st.markdown("**Tech Stack:**\n- Ollama (DeepSeek)\n- FAISS (Vector DB)\n- LangChain")
    st.divider()

# Main Interface
st.title("RAGZero 🛡️")
st.markdown("### Local-First Document Intelligence")
st.caption("Powered by DeepSeek-R1 | Zero Data Leakage")

uploaded_file = st.file_uploader(
    "Upload a secure PDF to analyze", 
    type="pdf", 
    accept_multiple_files=False
)

if uploaded_file:
    file_path = upload_pdf(uploaded_file)

    if file_path:
        st.success(f"Securely uploaded: {uploaded_file.name}")

        with st.spinner("Ingesting & Vectorizing Document..."):
            documents = load_pdf(file_path)
            if documents:
                chunked_documents = split_text(documents)
                index_docs(chunked_documents)
                st.success("✅ Document indexed in FAISS (Local Memory)!")

        # Chat Interface
        question = st.chat_input("Ask a specific question about this document...")

        if question:
            # Display user message
            st.chat_message("user").write(question)

            # Process and display answer
            with st.spinner("Reasoning with Local LLM..."):
                related_documents = retrieve_docs(question)
                if related_documents:
                    answer = answer_question(question, related_documents)
                    st.chat_message("assistant").write(answer)
                else:
                    st.chat_message("assistant").write("No relevant context found in the document.")