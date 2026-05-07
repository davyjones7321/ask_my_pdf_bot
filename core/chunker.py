"""
Text Chunking Module
=====================
Two chunking strategies:
  1. Basic — LangChain RecursiveCharacterTextSplitter
  2. Semantic — NLTK sentence tokenization with boundary-aware grouping

Both strategies preserve metadata (doc_name, page_num, chunk_id) and
return chunks in a uniform schema: [{text, metadata}].
"""

import logging
from typing import List, Dict, Optional

import nltk
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Ensure NLTK punkt tokenizer is available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


def chunk_basic(
    pages: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict]:
    """
    Strategy 1 — Basic chunking using RecursiveCharacterTextSplitter.

    Args:
        pages: List of page dicts from pdf_extractor [{page_num, text, doc_name, char_count}]
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunk dicts: [{text, metadata: {doc_name, page_num, chunk_id}}]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_id = 0

    for page in pages:
        text = page.get("text", "")
        if not text.strip():
            continue

        splits = splitter.split_text(text)

        for split_text in splits:
            chunks.append({
                "text": split_text,
                "metadata": {
                    "doc_name": page.get("doc_name", "unknown"),
                    "page_num": page.get("page_num", 0),
                    "chunk_id": chunk_id
                }
            })
            chunk_id += 1

    logger.info(f"Basic chunking: {len(chunks)} chunks from {len(pages)} pages.")
    return chunks


def chunk_semantic(
    pages: List[Dict],
    min_chunk_size: int = 800,
    max_chunk_size: int = 1200
) -> List[Dict]:
    """
    Strategy 2 — Semantic chunking using NLTK sentence tokenization.
    Groups sentences into chunks respecting semantic boundaries.
    Never splits mid-sentence. Targets chunk_size between min and max.

    Args:
        pages: List of page dicts from pdf_extractor.
        min_chunk_size: Minimum characters per chunk (target).
        max_chunk_size: Maximum characters per chunk (hard limit).

    Returns:
        List of chunk dicts: [{text, metadata: {doc_name, page_num, chunk_id}}]
    """
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page.get("text", "")
        if not text.strip():
            continue

        # Tokenize into sentences
        try:
            sentences = nltk.sent_tokenize(text)
        except Exception as e:
            logger.warning(
                f"NLTK sentence tokenization failed for page {page.get('page_num')}: {e}. "
                f"Falling back to newline splitting."
            )
            sentences = [s.strip() for s in text.split('\n') if s.strip()]

        if not sentences:
            continue

        # Group sentences into chunks
        current_chunk_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_len = len(sentence)

            # If a single sentence exceeds max_chunk_size, it becomes its own chunk
            if sentence_len > max_chunk_size:
                # Flush current buffer first
                if current_chunk_sentences:
                    chunks.append({
                        "text": " ".join(current_chunk_sentences),
                        "metadata": {
                            "doc_name": page.get("doc_name", "unknown"),
                            "page_num": page.get("page_num", 0),
                            "chunk_id": chunk_id
                        }
                    })
                    chunk_id += 1
                    current_chunk_sentences = []
                    current_length = 0

                # Add the oversized sentence as its own chunk
                chunks.append({
                    "text": sentence,
                    "metadata": {
                        "doc_name": page.get("doc_name", "unknown"),
                        "page_num": page.get("page_num", 0),
                        "chunk_id": chunk_id
                    }
                })
                chunk_id += 1
                continue

            # Check if adding this sentence would exceed max size
            new_length = current_length + sentence_len + (1 if current_chunk_sentences else 0)

            if new_length > max_chunk_size and current_chunk_sentences:
                # Flush current buffer
                chunks.append({
                    "text": " ".join(current_chunk_sentences),
                    "metadata": {
                        "doc_name": page.get("doc_name", "unknown"),
                        "page_num": page.get("page_num", 0),
                        "chunk_id": chunk_id
                    }
                })
                chunk_id += 1
                current_chunk_sentences = [sentence]
                current_length = sentence_len
            else:
                current_chunk_sentences.append(sentence)
                current_length = new_length

        # Flush remaining sentences
        if current_chunk_sentences:
            chunks.append({
                "text": " ".join(current_chunk_sentences),
                "metadata": {
                    "doc_name": page.get("doc_name", "unknown"),
                    "page_num": page.get("page_num", 0),
                    "chunk_id": chunk_id
                }
            })
            chunk_id += 1

    logger.info(f"Semantic chunking: {len(chunks)} chunks from {len(pages)} pages.")
    return chunks


def chunk_documents(
    pages: List[Dict],
    strategy: str = "semantic",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    min_chunk_size: int = 800,
    max_chunk_size: int = 1200
) -> List[Dict]:
    """
    Main chunking entry point. Selects strategy and chunks documents.

    Args:
        pages: List of page dicts from pdf_extractor.
        strategy: "basic" or "semantic" (default: "semantic").
        chunk_size: For basic strategy only.
        chunk_overlap: For basic strategy only.
        min_chunk_size: For semantic strategy only.
        max_chunk_size: For semantic strategy only.

    Returns:
        List of chunk dicts: [{text, metadata: {doc_name, page_num, chunk_id}}]
    """
    if strategy == "basic":
        return chunk_basic(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif strategy == "semantic":
        return chunk_semantic(pages, min_chunk_size=min_chunk_size, max_chunk_size=max_chunk_size)
    else:
        logger.warning(f"Unknown strategy '{strategy}', defaulting to semantic.")
        return chunk_semantic(pages, min_chunk_size=min_chunk_size, max_chunk_size=max_chunk_size)
