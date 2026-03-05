# 🧠 InsureLLM RAG Chatbot

An advanced **Retrieval-Augmented Generation (RAG) chatbot** that answers questions using a company knowledge base.

The system retrieves relevant information using **vector search (ChromaDB)** and generates accurate responses using **OpenAI LLMs**.

The project demonstrates a **production-style RAG pipeline** including:

- Query rewriting
- Semantic vector retrieval
- LLM-based reranking
- Context-aware answer generation
- Interactive Gradio chatbot UI

---

# 🚀 Features

✅ Retrieval-Augmented Generation (RAG)  
✅ OpenAI embeddings for semantic search  
✅ Vector database using **ChromaDB**  
✅ Query rewriting for better retrieval  
✅ LLM-based reranking of retrieved chunks  
✅ Interactive chatbot UI using **Gradio**  
✅ Knowledge base ingestion pipeline  
✅ Context visualization for retrieved documents  

---

# 🏗️ Architecture
User Question
↓
Query Rewriting (LLM)
↓
Embedding Generation
↓
Vector Search (ChromaDB)
↓
Chunk Reranking (LLM)
↓
Final Answer Generation (LLM)

---

# 🖥️ UI Preview

## Chat Interface

![Chat UI](images/chat_ui.png)

## Retrieved Context View

![Context Panel](images/context_panel.png)

---

# 🧰 Tech Stack

**Language**

- Python

**LLM + AI**

- OpenAI API
- LiteLLM

**Vector Database**

- ChromaDB

**UI**

- Gradio

**Other Libraries**

- Pydantic
- Tenacity
- python-dotenv
- tqdm

---

# 📂 Project Structure
rag-chatbot/

├── app.py # Gradio chatbot UI
├── answer.py # RAG retrieval and answer generation
├── ingest.py # Knowledge base ingestion pipeline
├── eval.py # Evaluation scripts
│
├── knowledge-base/ # Source documents
├── preprocessed_db/ # Chroma vector database
│
├── requirements.txt
└── README.md

---

# ⚙️ Installation

Clone the repository:

git clone https://github.com/yourusername/rag-chatbot.git

cd rag-chatbot


Create virtual environment:


python -m venv venv
source venv/bin/activate


Install dependencies:


pip install -r requirements.txt


---

# 📚 Ingest Knowledge Base

Run the ingestion script:


python ingest.py


This will:

- Split documents into chunks
- Generate embeddings
- Store vectors in ChromaDB

---

# 💬 Run the Chatbot

Start the Gradio interface:


python app.py


Open browser:


http://localhost:7860


---

# 🔍 How the RAG Pipeline Works

1️⃣ User asks a question  
2️⃣ Query is rewritten for better retrieval  
3️⃣ Embedding is generated using OpenAI  
4️⃣ ChromaDB retrieves relevant document chunks  
5️⃣ LLM reranks retrieved chunks  
6️⃣ Final answer is generated using retrieved context  

---

# 📸 Example


# UI Preview

## Chat Interface

![Chat UI](images/chatui.png)

## Context Retrieval

![Context Panel](images/answer.png)
# 📜 License

MIT License
