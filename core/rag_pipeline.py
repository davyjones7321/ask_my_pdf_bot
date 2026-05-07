"""
RAG Pipeline Orchestrator
==========================
Main orchestrator that ties all components together:
  Extract -> Chunk -> Embed -> Store -> Retrieve -> Rerank -> Generate
"""

import time
import logging
from typing import List, Dict, Optional

from core.pdf_extractor import extract_multiple
from core.chunker import chunk_documents
from core.embedder import Embedder
from core.vector_store import HybridStore
from core.retriever import Retriever
from core.generator import get_generator
from core.memory import ConversationMemory

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Full RAG pipeline orchestrating document ingestion and question answering.
    """

    def __init__(self, model_choice: str = "gemini"):
        """
        Initialize all RAG components.

        Args:
            model_choice: LLM backend — "gemini", "huggingface", or "ollama".
        """
        self.model_choice = model_choice

        # Core components
        self.embedder = Embedder()
        self.hybrid_store = HybridStore(alpha=0.7)
        self.retriever: Optional[Retriever] = None
        self.generator = None  # Lazy-loaded when first query is made
        self.memory = ConversationMemory(max_turns=10)

        # State
        self.documents: List[Dict] = []  # Ingested doc metadata
        self.chunks: List[Dict] = []     # All chunks
        self.is_ready = False
        self.current_chunking_strategy: Optional[str] = None

        logger.info(f"RAGPipeline initialized (model={model_choice})")

    def ingest_documents(
        self,
        pdf_paths: list,
        chunk_strategy: str = "semantic",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> Dict:
        """
        Full ingestion pipeline: Extract -> Chunk -> Embed -> Store.

        Args:
            pdf_paths: List of PDF file paths or UploadedFile objects.
            chunk_strategy: "basic" or "semantic" (default: "semantic").
            chunk_size: For basic chunking.
            chunk_overlap: For basic chunking.

        Returns:
            {num_docs, num_chunks, num_pages, processing_time}
        """
        start = time.time()

        # Step 1: Extract text from all PDFs
        logger.info(f"Ingesting {len(pdf_paths)} document(s)...")
        pages = extract_multiple(pdf_paths)

        if not pages:
            raise ValueError("No text extracted from the provided documents.")

        # Track document metadata
        doc_names = set()
        for page in pages:
            doc_names.add(page["doc_name"])

        self.documents = [{"doc_name": name, "pages": sum(1 for p in pages if p["doc_name"] == name)} for name in doc_names]

        # Step 2: Chunk
        self.chunks = chunk_documents(
            pages,
            strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.current_chunking_strategy = chunk_strategy

        if not self.chunks:
            raise ValueError("Chunking produced no chunks.")

        # Step 3: Embed
        embeddings = self.embedder.embed_chunks(self.chunks)

        # Step 4: Build stores
        self.hybrid_store.build(embeddings, self.chunks)

        # Step 5: Initialize retriever
        self.retriever = Retriever(
            embedder=self.embedder,
            hybrid_store=self.hybrid_store,
            use_reranker=True
        )

        self.is_ready = True
        elapsed = time.time() - start

        result = {
            "num_docs": len(doc_names),
            "num_pages": len(pages),
            "num_chunks": len(self.chunks),
            "processing_time": round(elapsed, 2)
        }

        logger.info(f"Ingestion complete: {result}")
        return result

    def query(
        self,
        question: str,
        top_k: int = 5,
        use_hyde: bool = False
    ) -> Dict:
        """
        Full query pipeline: Retrieve -> Rerank -> Generate.

        Args:
            question: User's question.
            top_k: Number of chunks to use for generation.
            use_hyde: Whether to use HyDE for retrieval.

        Returns:
            {answer, sources, latency_ms, chunks_used, model_used}
        """
        if not self.is_ready:
            return {
                "answer": "No documents have been ingested yet. Please upload PDFs first.",
                "sources": [],
                "latency_ms": 0,
                "chunks_used": 0,
                "model_used": "none"
            }

        start = time.time()

        # Rephrase ambiguous follow-ups
        rephrased = self.memory.rephrase_query(question)

        # Lazy-load generator
        if self.generator is None:
            self.generator = get_generator(self.model_choice)

        # HyDE generator callback
        hyde_gen = None
        if use_hyde:
            def hyde_gen(q):
                try:
                    result = self.generator.generate(q, [])
                    return result.get("answer", q)
                except Exception:
                    return q

        # Retrieve and rerank
        top_chunks = self.retriever.retrieve_and_rerank(
            query=rephrased,
            retrieve_k=top_k * 2,
            rerank_n=top_k,
            use_hyde=use_hyde,
            hyde_generator=hyde_gen
        )

        # Generate answer
        result = self.generator.generate(question, top_chunks)

        elapsed_ms = round((time.time() - start) * 1000, 1)

        # Store in memory
        self.memory.add_turn(question, result["answer"], result["sources"])

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "latency_ms": elapsed_ms,
            "chunks_used": len(top_chunks),
            "model_used": result["model_used"],
            "retrieved_chunks": top_chunks
        }

    def get_documents(self) -> List[Dict]:
        """List all ingested documents with metadata."""
        docs = []
        for doc in self.documents:
            chunk_count = sum(1 for c in self.chunks if c["metadata"]["doc_name"] == doc["doc_name"])
            docs.append({
                "doc_name": doc["doc_name"],
                "pages": doc["pages"],
                "chunks": chunk_count
            })
        return docs

    def get_history(self) -> List[Dict]:
        """Return conversation history."""
        return self.memory.get_history()

    def get_current_strategy(self) -> Optional[str]:
        """Return the chunking strategy used during the last ingestion."""
        return self.current_chunking_strategy

    def clear(self):
        """Reset all stores and memory for a new session."""
        self.hybrid_store = HybridStore(alpha=0.7)
        self.retriever = None
        self.memory.clear()
        self.documents = []
        self.chunks = []
        self.is_ready = False
        self.current_chunking_strategy = None
        logger.info("RAGPipeline cleared.")
