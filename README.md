# Multi PDF Chatbot using RAG

## Overview

This project is a Retrieval-Augmented Generation (RAG) based chatbot that allows users to upload multiple PDF documents and ask contextual questions about their content.

The system extracts text from uploaded PDFs, converts the text into embeddings, stores them in a FAISS vector database, and retrieves the most relevant chunks based on user queries. The retrieved context is then used to generate intelligent responses.

---

## Features

- Upload and process multiple PDF files
- Extract and preprocess PDF text
- Semantic search using vector embeddings
- Context-aware question answering
- FAISS vector database integration
- Streamlit-based interactive UI
- Retrieval-Augmented Generation (RAG) workflow

---

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- HuggingFace Embeddings
- Transformers
- PyPDF2

---

## System Architecture

```text
PDF Upload
    ↓
Text Extraction
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
FAISS Vector Store
    ↓
Semantic Retrieval
    ↓
LLM-based Response Generation
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/shreyeaah/Rag-chatbot.git
cd Rag-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux/Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
streamlit run app.py
```

---

## How It Works

1. User uploads one or more PDF files
2. Text is extracted from the PDFs
3. Text is split into smaller chunks
4. Chunks are converted into vector embeddings
5. Embeddings are stored in FAISS
6. User asks a question
7. Relevant chunks are retrieved semantically
8. The language model generates a contextual response

---

## Future Improvements

- Chat history and memory
- Source citations for responses
- Better LLM integration
- PDF summarization
- Deployment on cloud platforms
- Multi-user support

---

## Sample Use Cases

- Research paper querying
- Academic document assistance
- Technical document search
- Report summarization
- Knowledge retrieval systems

---


