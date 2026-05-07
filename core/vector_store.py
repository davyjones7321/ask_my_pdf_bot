"""
Vector Store Module
====================
Three store implementations:
  - FAISSStore: Dense semantic search via FAISS IndexFlatL2
  - BM25Store: Sparse keyword search via rank_bm25
  - HybridStore: Combines both with Reciprocal Rank Fusion (RRF)
"""

import os
import hashlib
import pickle
import logging
from typing import List, Dict, Optional, Tuple

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_stores")
os.makedirs(STORE_DIR, exist_ok=True)


class FAISSStore:
    """FAISS IndexFlatL2 vector store with save/load support."""

    def __init__(self):
        self.index: Optional[faiss.IndexFlatL2] = None
        self.chunks: List[Dict] = []
        self.doc_hash: Optional[str] = None

    def build(self, embeddings: List[np.ndarray], chunks: List[Dict]):
        """Build FAISS index from embeddings and chunks."""
        if not embeddings:
            raise ValueError("No embeddings to index.")

        matrix = np.vstack(embeddings).astype('float32')
        dim = matrix.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(matrix)
        self.chunks = chunks

        # Compute hash for save/load
        texts = "".join([c["text"] for c in chunks])
        self.doc_hash = hashlib.md5(texts.encode()).hexdigest()[:16]

        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Search the index. Returns chunks with distance scores."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = np.array([query_embedding]).astype('float32')
        top_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(1.0 / (1.0 + dist))  # Convert distance to similarity
            results.append(chunk)

        return results

    def save(self, path: Optional[str] = None):
        """Save index and chunks to disk."""
        if self.index is None:
            return
        path = path or os.path.join(STORE_DIR, f"{self.doc_hash}.index")
        faiss.write_index(self.index, path)
        meta_path = path.replace(".index", ".meta.pkl")
        with open(meta_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        logger.info(f"FAISS index saved: {path}")

    def load(self, path: str):
        """Load index and chunks from disk."""
        self.index = faiss.read_index(path)
        meta_path = path.replace(".index", ".meta.pkl")
        with open(meta_path, 'rb') as f:
            self.chunks = pickle.load(f)
        logger.info(f"FAISS index loaded: {self.index.ntotal} vectors")


class BM25Store:
    """BM25 keyword search using rank_bm25."""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Dict] = []

    def build(self, chunks: List[Dict]):
        """Build BM25 index from chunk texts."""
        self.chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index built: {len(chunks)} documents")

    def search(self, query_text: str, top_k: int = 5) -> List[Dict]:
        """Search using BM25 keyword matching."""
        if self.bm25 is None:
            return []

        tokenized_query = query_text.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            results.append(chunk)

        return results


class HybridStore:
    """
    Combines FAISS (semantic) + BM25 (keyword) retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, alpha: float = 0.7):
        """
        Args:
            alpha: Weight for semantic results (1-alpha = keyword weight).
                   Default: 0.7 semantic, 0.3 keyword.
        """
        self.faiss_store = FAISSStore()
        self.bm25_store = BM25Store()
        self.alpha = alpha

    def build(self, embeddings: List[np.ndarray], chunks: List[Dict]):
        """Build both FAISS and BM25 indexes."""
        self.faiss_store.build(embeddings, chunks)
        self.bm25_store.build(chunks)
        logger.info("Hybrid store built (FAISS + BM25)")

    def search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
        rrf_k: int = 60
    ) -> List[Dict]:
        """
        Hybrid search with Reciprocal Rank Fusion.

        RRF score = alpha * 1/(rrf_k + rank_semantic) + (1-alpha) * 1/(rrf_k + rank_keyword)
        """
        # Get results from both stores (fetch more for better fusion)
        fetch_k = min(top_k * 3, max(len(self.faiss_store.chunks), 1))
        semantic_results = self.faiss_store.search(query_embedding, top_k=fetch_k)
        keyword_results = self.bm25_store.search(query_text, top_k=fetch_k)

        # Build RRF scores using chunk_id as key
        rrf_scores: Dict[int, float] = {}
        chunk_map: Dict[int, Dict] = {}

        for rank, chunk in enumerate(semantic_results):
            cid = chunk["metadata"]["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0)
            rrf_scores[cid] += self.alpha * (1.0 / (rrf_k + rank + 1))
            chunk_map[cid] = chunk

        for rank, chunk in enumerate(keyword_results):
            cid = chunk["metadata"]["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0)
            rrf_scores[cid] += (1.0 - self.alpha) * (1.0 / (rrf_k + rank + 1))
            if cid not in chunk_map:
                chunk_map[cid] = chunk

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        results = []
        for cid in sorted_ids[:top_k]:
            chunk = chunk_map[cid].copy()
            chunk["score"] = rrf_scores[cid]
            results.append(chunk)

        return results

    def save(self, path: Optional[str] = None):
        """Save the FAISS index (BM25 is rebuilt from chunks)."""
        self.faiss_store.save(path)

    def load(self, path: str):
        """Load FAISS index and rebuild BM25 from stored chunks."""
        self.faiss_store.load(path)
        self.bm25_store.build(self.faiss_store.chunks)
