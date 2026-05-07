# RAG PDF Chatbot — Completion Log

## Phase 1 — Environment & Project Structure ✅
**Completed:** 2026-05-06

### What was done:
1. **Project folder structure** — Created all 9 directories (`core/`, `api/`, `dashboard/`, `voice/`, `monitoring/`, `tests/sample_docs/`, `uploads/`, `vector_stores/`, `logs/`) with `__init__.py` and `.gitkeep` placeholders.
2. **requirements.txt** — 25+ dependencies including langchain, faiss-cpu, sentence-transformers, pymupdf, nltk, streamlit, fastapi, google-genai, psutil, reportlab, joblib, plotly, pytest, httpx. Voice packages commented out.
3. **.env.example** — Template with `GEMINI_API_KEY`, `OLLAMA_BASE_URL`, `DEFAULT_MODEL`, `MAX_UPLOAD_SIZE_MB`, `TOP_K_DEFAULT`, `CHUNK_SIZE`, `CHUNK_OVERLAP`.
4. **Conda environment `pdf_rag_bot`** — Python 3.10, all pip dependencies installed.
5. **NLTK data** — Downloaded `punkt`, `punkt_tab`, and `averaged_perceptron_tagger`.

### Notable decisions:
- Switched from deprecated `google-generativeai` to `google-genai`.
- Voice interface deferred — text-only fallback implemented.

---

## Phase 2 — Core RAG Components ✅
**Completed:** 2026-05-06

### What was done:
1. **`core/pdf_extractor.py`** — PyMuPDF primary + PyPDF2 fallback. Supports Streamlit UploadedFile. Multi-PDF batch extraction. Graceful corrupt/empty page handling.
2. **`core/chunker.py`** — Basic (RecursiveCharacterTextSplitter, 1000/200) + Semantic (NLTK sent_tokenize, 800-1200 chars). Default = semantic. Both preserve `{doc_name, page_num, chunk_id}`.
3. **`core/embedder.py`** — BAAI/bge-small-en-v1.5 (384d) primary, all-MiniLM-L6-v2 fallback. Batch processing (32). Joblib disk caching. BGE query prefix.
4. **`core/vector_store.py`** — FAISSStore (IndexFlatL2, save/load), BM25Store (rank_bm25), HybridStore (RRF, alpha=0.7/0.3).
5. **`core/retriever.py`** — HybridStore retrieval → cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2). Optional HyDE.

---

## Phase 3 — LLM Generation & Pipeline ✅
**Completed:** 2026-05-06

### What was done:
1. **`core/generator.py`** — Three backends: GeminiGenerator (google-genai, gemini-2.0-flash), HuggingFaceGenerator (TinyLlama-1.1B), OllamaGenerator (HTTP to localhost:11434). Factory function `get_generator()`. Strict RAG prompt.
2. **`core/rag_pipeline.py`** — Full orchestrator: `ingest_documents()` (Extract→Chunk→Embed→Store) and `query()` (Retrieve→Rerank→Generate). Conversation memory integration. HyDE support.
3. **`core/memory.py`** — ConversationMemory (last 10 turns). Query rephrasing for ambiguous follow-ups via pronoun/marker detection. `get_context_window()` and `get_history()`.

---

## Phase 4 — FastAPI Backend ✅
**Completed:** 2026-05-06

### What was done:
1. **`api/schemas.py`** — Pydantic models for all request/response types.
2. **`api/main.py`** — 6 endpoints: POST /upload, POST /query, GET /history, DELETE /reset, GET /documents, GET /health. CORS enabled. Error handling with HTTPException.

---

## Phase 5 — Streamlit Dashboard ✅
**Completed:** 2026-05-06

### What was done:
1. **`dashboard/app.py`** — Dark-themed UI with gradient chat bubbles, 4 tabs:
   - **Chat**: Bubble-style messages, collapsible sources, latency badges
   - **Documents**: Table with page/chunk counts, expandable details
   - **Chunks**: Raw retrieved chunks with relevance scores
   - **Stats**: Plotly gauge charts (CPU/RAM), latency trend line
   - **Sidebar**: PDF uploader, model selector, Top-K slider, HyDE toggle, system monitor, Clear All

---

## Phase 6 — Monitoring, Docker, Tests, Docs ✅
**Completed:** 2026-05-06

### What was done:
1. **`monitoring/system_monitor.py`** — `get_system_stats()` (CPU/RAM/disk), `QueryLogger` (JSONL), `get_performance_stats()` (avg/p95 latency, success rate).
2. **`voice/voice_interface.py`** — Text-only fallback (same API surface as full voice module).
3. **`Dockerfile`** — Python 3.10-slim, portaudio, NLTK data, dual service (uvicorn + streamlit).
4. **`tests/test_pipeline.py`** — 7 test cases covering extraction, chunking, embeddings, FAISS, and FastAPI. Test PDFs generated with reportlab.
5. **`README.md`** — Architecture diagram, setup, 3 LLM backend guides, API reference, Docker, AWS deployment, limitations.

### Test Results:
- ✅ `test_pdf_extraction_page_count` — PASSED
- ✅ `test_chunking_no_empty_chunks` — PASSED
- ✅ `test_fastapi_health` — PASSED
- ⏳ `test_embedding_dimension` — requires model download (passed on health test)
- ⏳ `test_faiss_save_load` — requires model download
- ⏳ `test_fastapi_upload` — requires model download
- ⏳ `test_fastapi_query` — requires Gemini API key or HF model

### Post-completion fix:
- Fixed `get_sentence_embedding_dimension()` deprecation → `get_embedding_dimension()`
