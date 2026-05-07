"""
Retriever Module
=================
Retrieves and re-ranks chunks using:
  - HybridStore for initial retrieval (FAISS + BM25)
  - Cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2)
  - Optional HyDE (Hypothetical Document Embeddings) for improved recall
"""

import logging
from typing import List, Dict, Optional, Callable

import numpy as np
from sentence_transformers import CrossEncoder

from core.embedder import Embedder
from core.vector_store import HybridStore

logger = logging.getLogger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Retriever:
    """Retrieves relevant chunks and optionally re-ranks with a cross-encoder."""

    def __init__(
        self,
        embedder: Embedder,
        hybrid_store: HybridStore,
        use_reranker: bool = True
    ):
        self.embedder = embedder
        self.hybrid_store = hybrid_store
        self.use_reranker = use_reranker
        self.reranker: Optional[CrossEncoder] = None

        if self.use_reranker:
            self._load_reranker()

    def _load_reranker(self):
        """Load the cross-encoder re-ranking model."""
        try:
            logger.info(f"Loading re-ranker: {RERANKER_MODEL}")
            self.reranker = CrossEncoder(RERANKER_MODEL)
            logger.info("Re-ranker loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load re-ranker: {e}. Proceeding without re-ranking.")
            self.reranker = None
            self.use_reranker = False

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_hyde: bool = False,
        hyde_generator: Optional[Callable] = None
    ) -> List[Dict]:
        """
        Retrieve top_k chunks from the hybrid store.

        Args:
            query: User query string.
            top_k: Number of chunks to retrieve.
            use_hyde: If True, generate a hypothetical answer for embedding.
            hyde_generator: Callable(query) -> str for HyDE. Required if use_hyde=True.

        Returns:
            List of chunk dicts with scores.
        """
        # HyDE: embed a hypothetical answer instead of the raw query
        if use_hyde and hyde_generator is not None:
            try:
                hypothetical = hyde_generator(query)
                query_embedding = self.embedder.embed_query(hypothetical)
                logger.info("HyDE: using hypothetical document for embedding.")
            except Exception as e:
                logger.warning(f"HyDE generation failed: {e}. Using raw query.")
                query_embedding = self.embedder.embed_query(query)
        else:
            query_embedding = self.embedder.embed_query(query)

        results = self.hybrid_store.search(
            query_text=query,
            query_embedding=query_embedding,
            top_k=top_k
        )

        logger.info(f"Retrieved {len(results)} chunks for query: '{query[:60]}...'")
        return results

    def rerank(self, query: str, chunks: List[Dict], top_n: int = 5) -> List[Dict]:
        """
        Re-rank chunks using cross-encoder for higher precision.

        Args:
            query: Original query string.
            chunks: List of retrieved chunk dicts.
            top_n: Number of top results to return after re-ranking.

        Returns:
            Top-N chunks sorted by cross-encoder relevance score.
        """
        if not chunks:
            return []

        if self.reranker is None:
            logger.info("No re-ranker available, returning top_n by original score.")
            return chunks[:top_n]

        # Prepare query-document pairs for cross-encoder
        pairs = [[query, chunk["text"]] for chunk in chunks]

        try:
            scores = self.reranker.predict(pairs)
        except Exception as e:
            logger.warning(f"Re-ranking failed: {e}. Returning original order.")
            return chunks[:top_n]

        # Attach scores and sort
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)

        reranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)

        top_results = reranked[:top_n]
        logger.info(
            f"Re-ranked {len(chunks)} chunks -> top {len(top_results)} "
            f"(best score: {top_results[0].get('rerank_score', 0):.4f})"
        )

        return top_results

    def retrieve_and_rerank(
        self,
        query: str,
        retrieve_k: int = 10,
        rerank_n: int = 5,
        use_hyde: bool = False,
        hyde_generator: Optional[Callable] = None
    ) -> List[Dict]:
        """
        Full retrieval pipeline: retrieve top_k -> re-rank -> return top_n.

        Returns:
            List of dicts: [{text, doc_name, page_num, score}]
        """
        retrieved = self.retrieve(query, top_k=retrieve_k, use_hyde=use_hyde, hyde_generator=hyde_generator)
        reranked = self.rerank(query, retrieved, top_n=rerank_n)

        # Normalize output format
        results = []
        for chunk in reranked:
            results.append({
                "text": chunk["text"],
                "doc_name": chunk.get("metadata", {}).get("doc_name", "unknown"),
                "page_num": chunk.get("metadata", {}).get("page_num", 0),
                "score": chunk.get("rerank_score", chunk.get("score", 0.0))
            })

        return results
