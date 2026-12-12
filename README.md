# RepoGraph_v1
A codebase onboarding agent that you can use to understand any public github repository and the architecture behind any project.
# RepoGraph: Self-Correcting Codebase Onboarding Agent

**RepoGraph** is a low-latency, zero-cost agentic RAG system built to onboard developers onto unfamiliar repositories. Unlike standard naive-RAG chatbots that split functions mid-syntax and hallucinate file paths, RepoGraph combines **AST-aware code chunking**, **Hybrid Lexical + Semantic Retrieval (Reciprocal Rank Fusion)**, **local Cross-Encoder reranking**, and a **cyclic LangGraph self-correction loop** with real-time Server-Sent Events (SSE) streaming. Basically it is a codebase onboarding agent that you can use to understand any public github repository and the architecture behind any project.

---

## Project Objective

When joining a new engineering team or exploring an unfamiliar codebase, developers waste hours tracing dependencies across files. Standard RAG pipelines fail on source code because:
1. **Naive text splitting** breaks classes and functions mid-block, destroying syntactic context.
2. **Pure vector search** misses exact identifier names (e.g., `AsyncSqliteSaver`, specific error flags, or function signatures).
3. **Single-pass retrieval** blindly passes irrelevant chunks to the LLM, causing confident hallucinations.

**RepoGraph solves these problems under a strict zero-cost, low-latency design constraint:**
* **Zero API / Hosting Cost:** Local HuggingFace embeddings, local Cross-Encoder reranking, local ChromaDB/BM25 indexes, SQLite state persistence, and Groq free-tier inference.
* **Sub-Second Perceived Latency:** In-memory `@lru_cache` retrievers (~35ms local search), non-blocking `asyncio.to_thread()` CPU offloading, and unbuffered token-by-token FastAPI SSE streaming.
* **Self-Correcting Grounding:** Automated batch relevance grading with conditional query rewriting to prevent hallucinated paths or functions.

---

## Tech Stack & Tools Used

| Layer | Technology / Tool | Role in RepoGraph |
| :--- | :--- | :--- |
| **Agent Orchestration** | **LangGraph** (`StateGraph`, `AsyncSqliteSaver`) | Cyclic state machine (`Retrieve → Grade → Rewrite → Synthesize`) with SQLite thread checkpointing. |
| **LLM Inference** | **Groq** (`openai/gpt-oss-20b` & `openai/gpt-oss-120b`) | Dual-model routing: ultra-fast structured batch grading (`20b`) + deep architectural synthesis (`120b`). |
| **Embeddings (Local)** | **HuggingFace** (`BAAI/bge-small-en-v1.5`) | Lightweight 384-dim CPU embeddings normalized for cosine similarity. |
| **Reranker (Local)** | **Sentence-Transformers** (`ms-marco-MiniLM-L-6-v2`) | Cross-Encoder scoring query-chunk pairs locally on CPU for high-precision top-4 selection. |
| **Hybrid Search** | **ChromaDB** + **Rank-BM25** + **Custom RRF** | Fuses dense semantic search (weight `0.6`) with exact lexical keyword search (weight `0.4`). |
| **Code Parsing** | **LangChain Text Splitters** (Language AST) | Syntax-aware splitting for Python, JS/TS, Go, Rust, Java, C++, and Markdown. |
| **Backend API** | **FastAPI** + **Uvicorn** (`StreamingResponse`) | Async REST & SSE streaming server with `X-Accel-Buffering: no` for instant token delivery. |
| **Frontend UI** | **Streamlit** + **HTTPX** | Decoupled chat interface with live pipeline node telemetry and expandable source citations. |

---

## System Architecture

RepoGraph separates **offline repository ingestion** from **online cyclic agentic reasoning**:

```text
+-----------------------------------------------------------------------------------+
|                              1. INGESTION PIPELINE                                |
|  GitHub URL / Local Path                                                          |
|         │                                                                         |
|         ▼                                                                         |
|  [repo_loader.py] ──► Shallow Git Clone & Source File Filter (.py, .ts, .go, ...) |
|         │                                                                         |
|         ▼                                                                         |
|  [vector_store.py] ─► Language-Aware AST Chunker (1200 chars, 150 overlap)        |
|         ├──────────────────────────────────┐                                      |
|         ▼                                  ▼                                      |
|  ChromaDB (bge-small-en-v1.5)       BM25 Lexical Index (bm25.pkl)                 |
+-----------------------------------------------------------------------------------+

+-----------------------------------------------------------------------------------+
|                        2. ONLINE LANGGRAPH AGENT LOOP                             |
|                                                                                   |
|   User Question ──► [START]                                                       |
|                        │                                                          |
|                        ▼                                                          |
|               ┌─► [retrieve]  Hybrid RRF (BM25 + Chroma) ─► MiniLM Cross-Encoder  |
|               │        │                                                          |
|               │        ▼                                                          |
|               │   [grade]     Groq Fast LLM + Pydantic Batch Relevance Scoring    |
|               │        │                                                          |
|               │   (< 2 relevant chunks & retry_count < 1)                         |
|               │        ├── YES ──► [rewrite] Extract function/class keywords ─────┘
|               │        │
|               │       NO (≥ 2 relevant chunks OR retry_count >= 1)
|               │        ▼
|               │   [synthesize] Groq Smart LLM streams grounded answer + file paths|
|               │        │
|               │        ▼
|               │      [END] ──► FastAPI SSE Stream ──► Streamlit UI                |
+-----------------------------------------------------------------------------------+
