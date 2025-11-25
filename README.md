RAGZero 

RAGZero is a privacy-focused Retrieval-Augmented Generation (RAG) system that runs entirely on your local machine. It processes documents using DeepSeek-R1 (via Ollama) and FAISS, ensuring zero data leakage to external cloud providers.

Features

100% Local Inference: No API keys required.

Secure: Documents are processed and stored locally in memory.

Fast Retrieval: Uses FAISS for sub-100ms vector search.

🛠️ Prerequisites

Python 3.8+ installed.

Ollama installed from ollama.com.

⚙️ Installation

Clone the repo:

git clone [https://github.com/Gaurxng/RAGZero.git](https://github.com/Gaurxng/RAGZero.git)
cd RAGZero


Install dependencies:

pip install -r requirements.txt


Download the model:
Ensure Ollama is running, then pull the reasoning model:

ollama pull deepseek-r1:8b


🏃‍♂️ Usage

Run the application:

streamlit run pdf_rag.py


The app will open in your browser at http://localhost:8501.

👨‍💻 Author

Gaurang Palekar
