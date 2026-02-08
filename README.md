# 📄 Enterprise RAG Document Assistant (Chat with PDF)

A professional RAG (Retrieval-Augmented Generation) system that enables users to query unstructured PDF documents using natural language. Built with **LangChain**, **FAISS** for vector search, and **Llama-3 (Groq)** for high-speed inference.

## 🚀 Features

* **Context-Aware QA:** Uses RAG architecture to answer questions based *only* on the provided document.
* **Source Citations:** Transparency feature that displays the exact text chunk used to generate the answer.
* **Vector Search:** Utilizes `FAISS` (Facebook AI Similarity Search) for efficient similarity matching.
* **High Performance:** Powered by Llama-3-70B via Groq API for sub-second responses.

## 🛠️ Tech Stack

* **LLM:** Llama-3.3-70b-versatile (Groq)
* **Embeddings:** Hugging Face (`all-MiniLM-L6-v2`)
* **Vector DB:** FAISS (CPU Optimized)
* **Orchestration:** LangChain v0.2
* **UI:** Streamlit

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Mervecaliskann/AI-RAG-Assistant.git
    cd AI-RAG-Assistant
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    Create a `.env` file:
    ```env
    GROQ_API_KEY=your_groq_api_key_here
    ```

4.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

## 📂 Usage

1.  Upload a PDF document via the sidebar.
2.  Wait for the vector database initialization.
3.  Ask specific questions (e.g., *"What is the main conclusion of this paper?"*).
4.  View the generated answer and verify sources in the expander.

---
*Developed by Merve Çalışkan*
