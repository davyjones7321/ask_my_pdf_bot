"""
FastAPI Backend
================
REST API for the RAG PDF Chatbot.
Endpoints: upload, query, history, reset, documents, health.
"""

import os
import sys
import shutil
import logging
import tempfile
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import psutil
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schemas import (
    QueryRequest, QueryResponse, UploadResponse,
    DocumentsResponse, DocumentInfo,
    HistoryResponse, HistoryEntry, SourceRef,
    HealthResponse, SystemStats, ErrorResponse
)
from core.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize app
app = FastAPI(
    title="Ask My PDF Bot API",
    description="RAG-powered PDF Question Answering API",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate Limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please slow down."}
    )

# Global pipeline instance
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemini")
pipeline = RAGPipeline(model_choice=DEFAULT_MODEL)

# Upload directory
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload", response_model=UploadResponse)
@limiter.limit("10/minute")
async def upload_documents(request: Request, files: List[UploadFile] = File(...), chunk_strategy: str = Form("semantic")):
    """Upload and ingest multiple PDF files."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    saved_paths = []
    try:
        for file in files:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{file.filename}' is not a PDF."
                )

            # Save to uploads directory
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)
            saved_paths.append(file_path)

        # Run ingestion pipeline
        result = pipeline.ingest_documents(saved_paths, chunk_strategy=chunk_strategy)

        return UploadResponse(
            num_docs=result["num_docs"],
            num_pages=result["num_pages"],
            num_chunks=result["num_chunks"],
            processing_time=result["processing_time"]
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/query", response_model=QueryResponse)
@limiter.limit("30/minute")
async def query_documents(request: Request, payload: QueryRequest):
    """Ask a question about the ingested documents."""
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        # Update model choice if different
        if payload.model_choice != pipeline.model_choice:
            pipeline.model_choice = payload.model_choice
            pipeline.generator = None  # Force re-init

        result = pipeline.query(
            question=payload.question,
            top_k=payload.top_k,
            use_hyde=payload.use_hyde
        )

        return QueryResponse(
            answer=result["answer"],
            sources=[SourceRef(**s) for s in result["sources"]],
            latency_ms=result["latency_ms"],
            chunks_used=result["chunks_used"],
            model_used=result["model_used"]
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/history", response_model=HistoryResponse)
@limiter.limit("60/minute")
async def get_history(request: Request):
    """Return conversation history."""
    history = pipeline.get_history()
    entries = []
    for h in history:
        entries.append(HistoryEntry(
            role=h["role"],
            content=h["content"],
            timestamp=h["timestamp"],
            sources=[SourceRef(**s) for s in h.get("sources", [])]
        ))
    return HistoryResponse(history=entries, total_turns=len(history) // 2)


@app.delete("/reset")
@limiter.limit("5/minute")
async def reset_pipeline(request: Request):
    """Clear all documents and conversation memory."""
    pipeline.clear()

    # Clear upload directory
    for f in os.listdir(UPLOAD_DIR):
        fp = os.path.join(UPLOAD_DIR, f)
        if os.path.isfile(fp):
            os.remove(fp)

    return {"status": "success", "message": "All documents and memory cleared."}


@app.get("/documents", response_model=DocumentsResponse)
@limiter.limit("60/minute")
async def list_documents(request: Request):
    """List all ingested documents with chunk counts."""
    docs = pipeline.get_documents()
    return DocumentsResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_docs=len(docs),
        total_chunks=sum(d["chunks"] for d in docs)
    )


@app.get("/health", response_model=HealthResponse)
@limiter.limit("120/minute")
async def health_check(request: Request):
    """System health and status check."""
    mem = psutil.virtual_memory()
    return HealthResponse(
        status="healthy",
        model_loaded=pipeline.generator is not None,
        docs_loaded=len(pipeline.documents),
        chunks_loaded=len(pipeline.chunks),
        system=SystemStats(
            cpu_percent=psutil.cpu_percent(interval=0.5),
            ram_percent=mem.percent,
            ram_used_gb=round(mem.used / (1024**3), 2),
            ram_total_gb=round(mem.total / (1024**3), 2)
        )
    )
