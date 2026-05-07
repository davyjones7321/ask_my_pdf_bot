"""
Voice Interface — Text-Only Fallback
======================================
Voice dependencies are not installed. This module provides a text-only
fallback that can be used in place of the voice interface.

To enable full voice, install: pip install SpeechRecognition pyttsx3 pyaudio
"""

import logging

logger = logging.getLogger(__name__)


def speech_to_text() -> str:
    """
    Text-only fallback for speech-to-text.
    In full mode, this would capture microphone input.
    """
    logger.info("Voice not available. Using text input.")
    return input("🎤 Type your question (voice disabled): ")


def text_to_speech(text: str):
    """
    Text-only fallback for text-to-speech.
    In full mode, this would read the answer aloud.
    """
    logger.info("Voice output not available. Displaying text.")
    print(f"\n🔊 Answer: {text}")


def voice_query(pipeline) -> dict:
    """
    Text-only query loop (voice fallback).
    """
    question = speech_to_text()
    if not question.strip():
        return {"answer": "No input received.", "sources": []}

    result = pipeline.query(question)
    text_to_speech(result.get("answer", "No answer generated."))
    return result
