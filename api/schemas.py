"""
API Schema Definitions
========================
Pydantic models for all FastAPI request/response types.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# --- Request Models ---

class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask about the documents")
    model_choice: str = Field(default="gemini", description="LLM backend: gemini, huggingface, ollama, groq")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    use_hyde: bool = Field(default=False, description="Use HyDE for improved retrieval")


# --- Response Models ---

class SourceRef(BaseModel):
    doc_name: str
    page_num: int


class ChunkDetail(BaseModel):
    text: str
    doc_name: str
    page_num: int
    score: float


class UploadResponse(BaseModel):
    status: str = "success"
    num_docs: int
    num_pages: int
    num_chunks: int
    processing_time: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceRef]
    latency_ms: float
    chunks_used: int
    model_used: str


class DocumentInfo(BaseModel):
    doc_name: str
    pages: int
    chunks: int


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]
    total_docs: int
    total_chunks: int


class HistoryEntry(BaseModel):
    role: str
    content: str
    timestamp: str
    sources: List[SourceRef] = []


class HistoryResponse(BaseModel):
    history: List[HistoryEntry]
    total_turns: int


class SystemStats(BaseModel):
    cpu_percent: float
    ram_percent: float
    ram_used_gb: float
    ram_total_gb: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    docs_loaded: int
    chunks_loaded: int
    system: SystemStats


class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str
