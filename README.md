# 📄 Ask My PDF Bot — RAG PDF Chatbot

A production-grade Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDFs and ask questions about them. Powered by hybrid search (FAISS + BM25), cross-encoder re-ranking, and multi-provider LLM generation.

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Streamlit Dashboard (:8501)                   │
│  Upload PDFs │ Chat │ Document Explorer │ Chunks │ System Stats   │
└──────────────────────────┬───────────────────────────────────────┘
                           │ HTTP
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend (:8000)                        │
│  POST /upload │ POST /query │ GET /history │ GET /health │ ...   │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                     RAG Pipeline (core/)                          │
│                                                                   │
│  PDF Extract ──► Chunker ──► Embedder ──► Vector Store           │
│  (PyMuPDF)      (Semantic)   (BGE-small)   (FAISS+BM25 Hybrid)  │
│                                                  │                │
│  Memory ◄── Generator ◄── Retriever + Re-Ranker ◄┘               │
│  (History)   (Gemini/HF/   (Cross-Encoder + HyDE)               │
│               Ollama)                                             │
└──────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Clone & Setup Environment

```bash
conda create -n pdf_rag_bot python=3.10 -y
conda activate pdf_rag_bot
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger')"
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your Gemini API key:
# GEMINI_API_KEY=your_key_here
```

Get a free key at: https://aistudio.google.com/app/apikey

### 3. Run the Application

**Start FastAPI backend:**
```bash
conda activate pdf_rag_bot
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Start Streamlit dashboard (new terminal):**
```bash
conda activate pdf_rag_bot
streamlit run dashboard/app.py --server.port 8501
```

Open http://localhost:8501 in your browser.

## LLM Backend Setup

### Option A: Google Gemini (Default — Recommended)
1. Go to https://aistudio.google.com/app/apikey
2. Create a free API key
3. Add to `.env`: `GEMINI_API_KEY=your_key`
4. Set model to "gemini" in the sidebar

### Option B: HuggingFace (Free, No API Key)
- Uses TinyLlama-1.1B locally
- No setup needed — model downloads automatically on first use
- Select "huggingface" in the sidebar
- **Note**: Slower and lower quality than Gemini

### Option C: Ollama (Fully Offline)
1. Install Ollama from https://ollama.com
2. Run: `ollama pull llama3.2:3b`
3. Ensure Ollama is running: `ollama serve`
4. Select "ollama" in the sidebar

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload` | POST | Upload multiple PDFs for ingestion |
| `/query` | POST | Ask a question (body: `{question, model_choice, top_k}`) |
| `/history` | GET | Get conversation history |
| `/reset` | DELETE | Clear all documents and memory |
| `/documents` | GET | List ingested documents with chunk counts |
| `/health` | GET | System health + resource usage |

### Example: Upload & Query

```bash
# Upload
curl -X POST http://localhost:8000/upload \
  -F "files=@document.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?", "model_choice": "gemini", "top_k": 5}'
```

### Example Response

```json
{
  "answer": "The document discusses supply chain management...",
  "sources": [{"doc_name": "document.pdf", "page_num": 1}],
  "latency_ms": 2340.5,
  "chunks_used": 5,
  "model_used": "gemini (gemini-2.0-flash)"
}
```

## Running Tests

```bash
conda activate pdf_rag_bot
pytest tests/test_pipeline.py -v
```

## Docker

```bash
docker build -t ask-my-pdf-bot .
docker run -p 8000:8000 -p 8501:8501 --env-file .env ask-my-pdf-bot
```

## AWS Free Tier Deployment

1. Create an EC2 t2.micro instance (Amazon Linux 2 or Ubuntu)
2. SSH into the instance
3. Install Docker:
   ```bash
   sudo yum update -y && sudo yum install -y docker
   sudo systemctl start docker
   sudo usermod -aG docker ec2-user
   ```
4. Clone the repo and create `.env` with your Gemini API key
5. Build and run:
   ```bash
   docker build -t ask-my-pdf-bot .
   docker run -d -p 8000:8000 -p 8501:8501 --env-file .env ask-my-pdf-bot
   ```
6. Open ports 8000 and 8501 in the EC2 Security Group (inbound rules)
7. Access via `http://<your-ec2-ip>:8501`

## Limitations & Known Issues

- **HuggingFace backend** is slow on CPU and produces lower quality answers
- **Ollama** requires separate installation and model download
- **Large PDFs** (500+ pages) may take several minutes to ingest
- **Embedding model** downloads on first run (~130MB for BGE-small)
- **Re-ranker model** downloads on first run (~90MB for ms-marco-MiniLM)
- **Voice interface** is disabled by default (text-only fallback)
- **No GPU acceleration** — runs on CPU only by default

## Project Structure

```
ask_my_pdf_bot/
├── core/
│   ├── pdf_extractor.py   # PDF text extraction
│   ├── chunker.py         # Text chunking strategies
│   ├── embedder.py        # Vector embeddings
│   ├── vector_store.py    # FAISS + BM25 hybrid store
│   ├── retriever.py       # Retrieval + re-ranking
│   ├── generator.py       # LLM answer generation
│   ├── rag_pipeline.py    # Pipeline orchestrator
│   └── memory.py          # Conversation memory
├── api/
│   ├── main.py            # FastAPI backend
│   └── schemas.py         # Pydantic models
├── dashboard/
│   └── app.py             # Streamlit UI
├── voice/
│   └── voice_interface.py # Text-only fallback
├── monitoring/
│   └── system_monitor.py  # System stats + query logging
├── tests/
│   ├── test_pipeline.py   # Test suite
│   └── sample_docs/       # Generated test PDFs
├── uploads/               # Uploaded PDFs
├── vector_stores/         # FAISS indexes + embedding cache
├── logs/                  # Query logs
├── .env.example
├── requirements.txt
├── Dockerfile
└── README.md
```
