<div align="center">

# ArXiv Research Copilot

**Retrieval-Augmented Q&A over AI/ML research papers — with full support for querying your own PDFs.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-6366F1?style=flat-square)](https://www.trychroma.com)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203.3%2070B-4F46E5?style=flat-square)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

</div>

---

## Overview

Keeping up with AI/ML research means wading through hundreds of new arXiv papers a week, most of which never get read past the abstract. ArXiv Research Copilot addresses this with a retrieval-augmented chat assistant: ask a question in plain English and get an answer grounded in actual paper content, with sources attached — not a model guessing from memory.

The system covers two paths through the same underlying pipeline:

- **Corpus mode** — query a curated, pre-embedded collection of recent `cs.AI`, `cs.LG`, and `cs.CL` papers
- **Upload mode** — drop in any PDF and query it the same way, chunked and embedded in memory for the session only

---
## Live App

https://arxiv-research-copilot.streamlit.app/
- - -

## The Problem

Reading research at scale runs into the same friction points every time:

| Challenge | Description |
|---|---|
| Volume | Hundreds of new papers published weekly across AI/ML subfields |
| Depth vs. time | Fully reading a paper to answer one specific question is inefficient |
| Trustworthy answers | General-purpose LLMs can summarize a topic but often hallucinate details not actually in the source |
| One-off documents | Papers outside the indexed corpus (a PDF from a colleague, a preprint, an internal report) need the same treatment, without re-indexing an entire pipeline |

ArXiv Research Copilot is built to answer questions the way a careful research assistant would: retrieve the relevant passages first, then answer strictly from what was retrieved.

---

## Core Features

| Feature | Description |
|---|---|
| **Semantic search over the arXiv corpus** | Queries are embedded and matched against ChromaDB using vector similarity to surface the most relevant chunks |
| **Grounded, cited answers** | Groq-hosted LLaMA 3.3 70B generates answers strictly from retrieved context, with source passages shown alongside every response |
| **Chat with your own PDF** | Upload any PDF — it's extracted, chunked, and embedded in memory for the session and queried through the same RAG pipeline, with no persistent storage of the document |
| **Paper recommendations** | Each answer surfaces related papers from the corpus beyond the ones directly cited as sources |
| **Summarize & compare** | One-click summarization of a single paper, or a structured side-by-side comparison between two |
| **Live confidence scoring** | Every answer displays a confidence score derived from retrieval distance, signaling how well-grounded the response is |
| **Standalone API layer** | The core question-answering logic is also exposed as a REST endpoint via FastAPI, independent of the Streamlit UI |

---

## System Architecture

```
                        arXiv API
                            │
                            ▼
                    ┌───────────────┐
                    │  ingest.py    │  ← Pulls paper metadata & text
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  chunker.py   │  ← Sentence-based chunking
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  embedder.py  │  ← all-MiniLM-L6-v2 embeddings
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │   ChromaDB    │  ← Persistent vector store
                    └───────┬───────┘
                            │
      User PDF ──▶️ pdf_ingest.py ──▶️ in-memory embeddings ──┐
                            │                                 │
                            ▼                                 ▼
                    ┌─────────────────────────────────────────────┐
                    │                search.py                    │  ← Vector similarity retrieval
                    └───────────────────────┬─────────────────────┘
                                            │
                                            ▼
                    ┌─────────────────────────────────────────────┐
                    │               rag_chat.py                    │  ← Prompt assembly & orchestration
                    └───────────────────────┬─────────────────────┘
                                            │
                                            ▼
                    ┌─────────────────────────────────────────────┐
                    │        Groq — LLaMA 3.3 70B                  │  ← Grounded answer generation
                    └───────────────────────┬─────────────────────┘
                                            │
                                            ▼
                    ┌─────────────────────────────────────────────┐
                    │   Answer + Sources + Confidence + Related    │
                    └─────────────────────────────────────────────┘
```

Both the corpus path and the PDF upload path converge on the same retrieval and generation logic in `rag_chat.py`, so results stay consistent regardless of where the content came from.

---

## Technology Stack

### Retrieval & Embeddings
- **ChromaDB** — persistent vector store for the arXiv corpus
- **Sentence-Transformers (`all-MiniLM-L6-v2`)** — embedding model for both corpus chunks and queries

### Generation
- **Groq** — hosting for LLaMA 3.3 70B, used for grounded answer generation

### API & Frontend
- **FastAPI** — REST endpoint wrapping the core Q&A logic
- **Streamlit** — chat interface, PDF upload, source cards, and recommendations

### Data
- **arXiv API** — source of the underlying paper corpus

---

## Project Structure

```
src/
├── app.py           # Streamlit UI — chat interface, PDF upload, source cards, recommendations
├── rag_chat.py      # RAG orchestration: ask_question / ask_pdf_question / recommend_papers
├── search.py        # ChromaDB retrieval logic over the arXiv corpus
├── pdf_ingest.py     # Extracts, chunks, and embeds user-uploaded PDFs
├── chunker.py        # Sentence-based chunking for the arXiv corpus
├── embedder.py       # Builds and persists the ChromaDB vector collection
├── ingest.py         # Pulls raw papers from the arXiv API
└── api.py            # FastAPI wrapper exposing ask_question as a REST endpoint
```

---

## Getting Started

### Prerequisites

- Python 3.13
- A [Groq API key](https://console.groq.com)

### 1. Clone the repository

```bash
git clone <repository-url>
cd arxiv-research-copilot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file at the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Build the vector store

One-time step — ingests the arXiv corpus and builds the persistent ChromaDB collection:

```bash
python src/embedder.py
```

### 5. Launch the app

```bash
streamlit run src/app.py
```

---

## API Reference

### `POST /ask`

Ask a question against the indexed arXiv corpus.

**Request**
```json
{
  "question": "What are the main approaches to reducing hallucination in RAG systems?"
}
```

**Response**
```json
{
  "answer": "...",
  "sources": [
    {"title": "...", "arxiv_id": "...", "chunk": "..."}
  ],
  "confidence": 0.87,
  "related_papers": ["..."]
}
```

Interactive Swagger docs are available at `http://localhost:8000/docs` once the API server is running.

---

## How It Works, End to End

1. **Ingestion** — `ingest.py` pulls raw paper metadata and text from the arXiv API.
2. **Chunking** — `chunker.py` splits each paper into sentence-based chunks sized for retrieval quality.
3. **Embedding** — `embedder.py` encodes each chunk with `all-MiniLM-L6-v2` and persists the vectors to ChromaDB.
4. **Retrieval** — `search.py` embeds the incoming query and retrieves the closest matching chunks by vector similarity.
5. **Generation** — `rag_chat.py` assembles the retrieved context into a prompt and calls Groq's LLaMA 3.3 70B to produce a grounded answer.
6. **Presentation** — `app.py` renders the answer, source cards, confidence score, and related-paper recommendations in the Streamlit UI.
7. **PDF path** — for uploaded documents, `pdf_ingest.py` mirrors steps 2–4 in memory, so the same retrieval and generation logic in `rag_chat.py` applies without any code duplication.

---

## Roadmap

- [ ] Multi-turn conversational memory across sessions
- [ ] Expanded arXiv category coverage
- [ ] Inline citation highlighting in the UI
- [ ] Docker containerization
- [ ] Cloud deployment guide

---

## Key Highlights

- Unified RAG pipeline serving both a pre-indexed corpus and ad-hoc PDF uploads
- Answers grounded strictly in retrieved passages, with sources and confidence shown per response
- Retrieval and generation logic shared across both content paths — no duplicated pipelines
- Core Q&A logic exposed as both a Streamlit UI and a standalone FastAPI endpoint

---

## License

This project is licensed under the MIT License.
