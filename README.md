# Local Study RAG (100% Offline)

A from-scratch Retrieval-Augmented Generation (RAG) system for internal studies.
Everything runs locally on your machine — no cloud APIs, no data leaves your laptop.

## Supported File Types
- **PDF** (`.pdf`) — extracted page by page with page citations
- **Word** (`.docx`) — paragraphs and tables
- **Excel** (`.xlsx`, `.xlsm`) — all sheets, preserving column headers per row
- **CSV** (`.csv`) — row-by-row with column headers preserved

## Architecture
- `loaders.py` — Parses PDF, Word, Excel, and CSV into overlapping text / row-group chunks
- `ollama_client.py` — Talks directly to your local Ollama server (`http://localhost:11434`)
- `vector_store.py` — From-scratch local vector database using **SQLite + NumPy** cosine similarity (`data/rag_store.db`)
- `rag.py` — Orchestrates indexing, semantic retrieval, and grounded prompting with citations
- `ingest.py` — CLI script to index files from `docs/`
- `cli.py` — Interactive & one-shot command-line Q&A
- `app.py` — Streamlit web chat UI with drag-and-drop uploads and source viewer

---

## Quick Start

### 1. Install Ollama & Pull Local Models (One-Time)
```bash
brew install ollama
ollama serve
```

In a second terminal, pull the embedding model and a chat model:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
# Optional stronger model for dense tables/docs:
# ollama pull qwen2.5:7b
```

### 2. Activate Python Environment
```bash
cd projects/local-rag
source .venv/bin/activate
```
*(If `.venv` doesn't exist yet: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 3. Option A — Use the Streamlit Web UI
```bash
streamlit run app.py
```
Open the URL shown (usually `http://localhost:8501`), upload your PDF/Word/Excel/CSV files in the sidebar, click **Index Uploaded Files**, and start asking questions.

### 4. Option B — Use the Command-Line Tools
Drop your files into `projects/local-rag/docs/`, then run:
```bash
# 1. Index all documents in docs/
python ingest.py

# 2. Interactive Q&A session
python cli.py

# Or ask a single question directly:
python cli.py "Summarize the key findings from Q1 study"
```

---

## Configuration (Optional Environment Variables)
| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Local embedding model |
| `RAG_CHAT_MODEL` | `llama3.2` | Local chat model |
| `RAG_CHUNK_SIZE` | `900` | Characters per prose chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap between prose chunks |
| `RAG_ROWS_PER_CHUNK` | `15` | Spreadsheet/CSV rows per chunk |
| `RAG_TOP_K` | `5` | Number of chunks retrieved per question |
