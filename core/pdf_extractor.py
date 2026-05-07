"""
PDF Text Extraction Module
===========================
Extracts text from PDF files using PyMuPDF (primary) and PyPDF2 (fallback).
Supports multi-PDF ingestion, Streamlit UploadedFile objects, and graceful
handling of corrupt/empty pages.
"""

import os
import logging
import tempfile
from typing import List, Dict, Union, Optional

import fitz  # PyMuPDF
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)


def extract_text_pymupdf(pdf_path: str) -> List[Dict]:
    """
    Extract text page-by-page using PyMuPDF (fitz).

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dicts: [{page_num, text}] (1-indexed page numbers).
    """
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            try:
                page = doc[page_num]
                text = page.get_text("text")
                if text and text.strip():
                    pages.append({
                        "page_num": page_num + 1,  # 1-indexed
                        "text": text.strip()
                    })
                else:
                    logger.warning(
                        f"Empty page {page_num + 1} in {pdf_path}, skipping."
                    )
            except Exception as e:
                logger.warning(
                    f"Error reading page {page_num + 1} in {pdf_path}: {e}"
                )
        doc.close()
    except Exception as e:
        logger.error(f"PyMuPDF failed to open {pdf_path}: {e}")
        raise
    return pages


def extract_text_pypdf2(pdf_path: str) -> List[Dict]:
    """
    Fallback extraction using PyPDF2.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dicts: [{page_num, text}] (1-indexed page numbers).
    """
    pages = []
    try:
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "page_num": page_num + 1,
                        "text": text.strip()
                    })
                else:
                    logger.warning(
                        f"Empty page {page_num + 1} in {pdf_path} (PyPDF2), skipping."
                    )
            except Exception as e:
                logger.warning(
                    f"Error reading page {page_num + 1} in {pdf_path} (PyPDF2): {e}"
                )
    except Exception as e:
        logger.error(f"PyPDF2 failed to open {pdf_path}: {e}")
        raise
    return pages


def _resolve_file_path(file_input) -> tuple:
    """
    Resolve a file input to a filesystem path.
    Handles both local paths (str) and Streamlit UploadedFile objects.

    Returns:
        (file_path: str, doc_name: str, is_temp: bool)
    """
    # Streamlit UploadedFile check (duck-typing to avoid hard dependency)
    if hasattr(file_input, 'read') and hasattr(file_input, 'name'):
        # It's a file-like object (e.g., Streamlit UploadedFile)
        doc_name = getattr(file_input, 'name', 'uploaded_document.pdf')
        suffix = ".pdf"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(file_input.read())
        tmp.close()
        # Reset the file pointer in case it's read again
        if hasattr(file_input, 'seek'):
            file_input.seek(0)
        return tmp.name, doc_name, True
    else:
        # It's a local file path string
        file_path = str(file_input)
        doc_name = os.path.basename(file_path)
        return file_path, doc_name, False


def extract_with_metadata(file_input) -> List[Dict]:
    """
    Extract text from a single PDF with full metadata.
    Tries PyMuPDF first, falls back to PyPDF2.

    Args:
        file_input: File path (str) or Streamlit UploadedFile object.

    Returns:
        List of dicts: [{page_num, text, doc_name, char_count}]
    """
    file_path, doc_name, is_temp = _resolve_file_path(file_input)

    try:
        # Try PyMuPDF first
        try:
            pages = extract_text_pymupdf(file_path)
            logger.info(
                f"Extracted {len(pages)} pages from '{doc_name}' using PyMuPDF."
            )
        except Exception as e:
            logger.warning(
                f"PyMuPDF failed for '{doc_name}', falling back to PyPDF2: {e}"
            )
            pages = extract_text_pypdf2(file_path)
            logger.info(
                f"Extracted {len(pages)} pages from '{doc_name}' using PyPDF2."
            )

        # Enrich with metadata
        results = []
        for page in pages:
            results.append({
                "page_num": page["page_num"],
                "text": page["text"],
                "doc_name": doc_name,
                "char_count": len(page["text"])
            })

        return results

    finally:
        # Clean up temp file if we created one
        if is_temp and os.path.exists(file_path):
            os.unlink(file_path)


def extract_multiple(file_inputs: List) -> List[Dict]:
    """
    Extract text from multiple PDFs and return a unified list.

    Args:
        file_inputs: List of file paths (str) or Streamlit UploadedFile objects.

    Returns:
        Unified list of dicts with doc_name field distinguishing each document.
    """
    all_pages = []
    for file_input in file_inputs:
        try:
            pages = extract_with_metadata(file_input)
            all_pages.extend(pages)
            logger.info(
                f"Successfully processed '{pages[0]['doc_name'] if pages else 'unknown'}' "
                f"({len(pages)} pages)"
            )
        except Exception as e:
            name = getattr(file_input, 'name', str(file_input))
            logger.error(f"Failed to process '{name}': {e}")
            # Continue with other files — don't fail the entire batch
            continue

    logger.info(
        f"Total extraction: {len(all_pages)} pages from "
        f"{len(file_inputs)} document(s)."
    )
    return all_pages
