"""
LLM Generator Module
======================
Multi-provider LLM backend for answer generation:
  - Option A: DeepSeek (default, requires API key)
  - Option B: HuggingFace (free, local, no API key)
  - Option C: Ollama (fully offline)

Strict RAG prompt: answers ONLY from provided context.
"""

import os
import logging
import json
from typing import List, Dict, Optional

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv()

# RAG system prompt — strict grounding
RAG_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based ONLY on the provided context documents.

RULES:
1. Answer ONLY based on the provided context. Do NOT use any prior knowledge.
2. If the answer is not in the context, say: "I don't have enough information in the provided documents to answer this question."
3. Do NOT hallucinate or make up information.
4. Cite the source document and page number when possible.
5. Be concise but thorough.
"""

RAG_USER_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

Answer based ONLY on the context above. Include source citations (document name and page number) where applicable."""


def _format_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a context string with citations."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        doc = chunk.get("doc_name", "unknown")
        page = chunk.get("page_num", "?")
        text = chunk.get("text", "")
        parts.append(f"[Source {i}: {doc}, Page {page}]\n{text}")
    return "\n\n---\n\n".join(parts)


def _extract_sources(chunks: List[Dict]) -> List[Dict]:
    """Extract unique source references from chunks."""
    seen = set()
    sources = []
    for chunk in chunks:
        key = (chunk.get("doc_name", "unknown"), chunk.get("page_num", 0))
        if key not in seen:
            seen.add(key)
            sources.append({"doc_name": key[0], "page_num": key[1]})
    return sources


class GeminiGenerator:
    """Gemini LLM backend using the google-genai SDK."""

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = "gemini-2.0-flash"

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set it in .env file."
            )

        try:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=self.api_key)
            self.types = types
            logger.info(f"Gemini initialized: {self.model_name}")
        except ImportError:
            raise RuntimeError("google-genai SDK not installed. Run `pip install google-genai`.")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini: {e}")

    def generate(self, prompt: str, context_chunks: List[Dict] = None, max_tokens: int = 1024) -> Dict:
        if context_chunks is None:
            context_chunks = []
        context = _format_context(context_chunks)
        full_prompt = f"{RAG_SYSTEM_PROMPT}\n\n{RAG_USER_TEMPLATE.format(context=context, question=prompt)}"

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=self.types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.3
                )
            )
            answer = response.text
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            raise

        return {
            "answer": answer,
            "sources": _extract_sources(context_chunks),
            "model_used": f"gemini ({self.model_name})"
        }


class HuggingFaceGenerator:
    """HuggingFace local model backend (free, no API key)."""

    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.model_name = model_name
        self.pipeline = None

        try:
            from transformers import pipeline as hf_pipeline
            logger.info(f"Loading HuggingFace model: {self.model_name}")
            self.pipeline = hf_pipeline(
                "text-generation",
                model=self.model_name,
                max_new_tokens=1024,
                temperature=0.3,
                do_sample=True,
            )
            logger.info("HuggingFace model loaded.")
        except Exception as e:
            raise RuntimeError(f"Failed to load HuggingFace model: {e}")

    def generate(self, query: str, context_chunks: List[Dict]) -> Dict:
        context = _format_context(context_chunks)
        prompt = f"{RAG_SYSTEM_PROMPT}\n\n{RAG_USER_TEMPLATE.format(context=context, question=query)}"

        try:
            outputs = self.pipeline(prompt, return_full_text=False)
            answer = outputs[0]["generated_text"].strip()
        except Exception as e:
            logger.error(f"HuggingFace generation failed: {e}")
            raise

        return {
            "answer": answer,
            "sources": _extract_sources(context_chunks),
            "model_used": f"huggingface ({self.model_name})"
        }


class OllamaGenerator:
    """Ollama local LLM backend (fully offline)."""

    def __init__(self, base_url: str = None, model: str = "llama3.2:3b"):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model
        self._check_connection()

    def _check_connection(self):
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code == 200:
                logger.info(f"Ollama connected: {self.base_url}, model={self.model}")
            else:
                logger.warning(f"Ollama responded with status {r.status_code}")
        except Exception as e:
            logger.warning(f"Ollama not reachable at {self.base_url}: {e}. Will retry on generate.")

    def generate(self, query: str, context_chunks: List[Dict]) -> Dict:
        context = _format_context(context_chunks)
        prompt = f"{RAG_SYSTEM_PROMPT}\n\n{RAG_USER_TEMPLATE.format(context=context, question=query)}"

        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=120
            )
            r.raise_for_status()
            answer = r.json().get("response", "").strip()
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

        return {
            "answer": answer,
            "sources": _extract_sources(context_chunks),
            "model_used": f"ollama ({self.model})"
        }


class GroqGenerator:
    """Groq LLM backend (high-speed inference)."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.api_key = os.getenv("GROQ_API_KEY")
        self.model = model
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"

        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found. Set it in .env file.")

    def generate(self, query: str, context_chunks: List[Dict]) -> Dict:
        context = _format_context(context_chunks)
        prompt = f"{RAG_SYSTEM_PROMPT}\n\n{RAG_USER_TEMPLATE.format(context=context, question=query)}"

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3
            }
            r = requests.post(self.base_url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            raise

        return {
            "answer": answer,
            "sources": _extract_sources(context_chunks),
            "model_used": f"groq ({self.model})"
        }


# Factory function
def get_generator(model_choice: str = "gemini"):
    """
    Factory: create the appropriate LLM generator.

    Args:
        model_choice: "gemini", "huggingface", or "ollama"

    Returns:
        Generator instance with a .generate(query, chunks) method.
    """
    model_choice = model_choice.lower().strip()
    if model_choice == "gemini":
        return GeminiGenerator()
    elif model_choice in ("huggingface", "hf"):
        return HuggingFaceGenerator()
    elif model_choice == "ollama":
        return OllamaGenerator()
    elif model_choice == "groq":
        return GroqGenerator()
    elif model_choice == "deepseek":
        raise ValueError("DeepSeek is no longer supported.")
    else:
        logger.warning(f"Unknown model '{model_choice}', defaulting to Gemini.")
        return GeminiGenerator()


def generate_answer(query: str, context_chunks: List[Dict], model_choice: str = "gemini") -> Dict:
    """
    Convenience function: generate an answer using the specified LLM.

    Returns:
        {answer: str, sources: [{doc_name, page_num}], model_used: str}
    """
    generator = get_generator(model_choice)
    return generator.generate(query, context_chunks)
