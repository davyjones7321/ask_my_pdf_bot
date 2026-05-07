"""
Embedding Module
=================
Generates dense vector embeddings using sentence-transformers.
Primary: BAAI/bge-small-en-v1.5 (384d) | Fallback: all-MiniLM-L6-v2
Features: batch processing, joblib disk caching.
"""

import os
import hashlib
import logging
from typing import List, Dict, Optional

import numpy as np
import joblib
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_stores", "embed_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

PRIMARY_MODEL = "BAAI/bge-small-en-v1.5"
FALLBACK_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: Optional[str] = None, batch_size: int = 32):
        self.batch_size = batch_size
        self.model_name = model_name or PRIMARY_MODEL
        self.model = self._load_model()
        self.embedding_dim = self.model.get_embedding_dimension()
        logger.info(f"Embedder: model={self.model_name}, dim={self.embedding_dim}")

    def _load_model(self) -> SentenceTransformer:
        try:
            return SentenceTransformer(self.model_name)
        except Exception as e:
            if self.model_name != FALLBACK_MODEL:
                logger.warning(f"Failed {self.model_name}: {e}. Trying {FALLBACK_MODEL}.")
                self.model_name = FALLBACK_MODEL
                return SentenceTransformer(FALLBACK_MODEL)
            raise

    def _cache_key(self, texts: List[str]) -> str:
        return hashlib.sha256("\n".join(texts).encode()).hexdigest()

    def _get_cached(self, key: str) -> Optional[np.ndarray]:
        path = os.path.join(CACHE_DIR, f"{key}.joblib")
        if os.path.exists(path):
            try:
                return joblib.load(path)
            except Exception:
                pass
        return None

    def _save_cache(self, key: str, emb: np.ndarray):
        try:
            joblib.dump(emb, os.path.join(CACHE_DIR, f"{key}.joblib"))
        except Exception as e:
            logger.warning(f"Cache save failed: {e}")

    def embed_chunks(self, chunks: List[Dict], use_cache: bool = True) -> List[np.ndarray]:
        """Embed chunk dicts [{text, metadata}]. Returns list of numpy arrays."""
        texts = [c["text"] for c in chunks]
        if not texts:
            return []

        if use_cache:
            key = self._cache_key(texts)
            cached = self._get_cached(key)
            if cached is not None:
                return [cached[i] for i in range(len(cached))]

        all_emb = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            emb = self.model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
            all_emb.append(emb)

        embeddings = np.vstack(all_emb)
        if use_cache:
            self._save_cache(key, embeddings)

        logger.info(f"Embedded {len(texts)} chunks -> {embeddings.shape}")
        return [embeddings[i] for i in range(len(embeddings))]

    def embed_query(self, query_text: str) -> np.ndarray:
        """Embed a single query. BGE models get a retrieval prefix."""
        if "bge" in self.model_name.lower():
            query_text = f"Represent this sentence for searching relevant passages: {query_text}"
        return np.array(self.model.encode(query_text, show_progress_bar=False, normalize_embeddings=True))

    def get_dimension(self) -> int:
        return self.embedding_dim
