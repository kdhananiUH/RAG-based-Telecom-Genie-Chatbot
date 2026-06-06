# Telecom Genie RAG Project

Telecom Genie is a small Retrieval-Augmented Generation (RAG) application for answering questions from indexed telecom support documents. It loads PDF content, stores searchable chunks in Chroma, retrieves the most relevant context for a user question, and uses Gemini to generate a grounded answer.

## Architecture

![Telecom Genie RAG Architecture](assets/architecture.png)

At a high level, the project has two main flows:

- **Ingestion flow:** PDFs in `data/` are loaded, split into text chunks, embedded with a Hugging Face sentence-transformer model, and persisted in `chroma_db/`.
- **Question-answering flow:** The Streamlit app accepts a user question, retrieves relevant chunks with a hybrid BM25 and vector retriever, sends the retrieved context to Gemini, and displays the answer with source metadata.

## Project Structure

```text
.
+-- app.py                  # Streamlit chat interface
+-- config.py               # Shared settings and environment configuration
+-- document_loader.py      # PDF loading and text splitting
+-- vector_store.py         # Chroma ingestion and embedding storage
+-- retriever.py            # Hybrid BM25 + vector retrieval
+-- rag_pipeline.py         # Retrieval, prompt construction, and LLM response flow
+-- requirements.txt        # Python dependencies
+-- data/                   # Source PDF documents
+-- chroma_db/              # Persisted Chroma vector database
+-- assets/                 # README images and project assets
```

## Main Components

- **Streamlit UI:** `app.py` provides the chat interface, sample questions, conversation history, and source display.
- **Document processing:** `document_loader.py` loads PDFs and splits pages into overlapping chunks.
- **Vector storage:** `vector_store.py` embeds chunks using `sentence-transformers/all-MiniLM-L6-v2` and stores them in Chroma.
- **Hybrid retrieval:** `retriever.py` combines keyword search with vector similarity search for stronger document matching.
- **RAG pipeline:** `rag_pipeline.py` retrieves context, builds a grounded prompt, calls Gemini, and returns the final answer with source details.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Google API key:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

## Running the App

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.