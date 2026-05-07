"""
Conversation Memory Module
============================
Stores conversation history for multi-turn dialogue.
Implements query rephrasing for ambiguous follow-up questions.
"""

import logging
from datetime import datetime
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation history and provides context for follow-up questions.
    """

    def __init__(self, max_turns: int = 10):
        """
        Args:
            max_turns: Maximum number of turns to keep in memory.
        """
        self.max_turns = max_turns
        self.history: List[Dict] = []

    def add_turn(self, question: str, answer: str, sources: List[Dict] = None):
        """
        Add a Q&A turn to the conversation history.

        Args:
            question: The user's question.
            answer: The bot's answer.
            sources: List of source dicts [{doc_name, page_num}].
        """
        turn = {
            "role": "user",
            "question": question,
            "answer": answer,
            "sources": sources or [],
            "timestamp": datetime.now().isoformat()
        }
        self.history.append(turn)

        # Trim to max_turns
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]

        logger.debug(f"Memory: {len(self.history)} turns stored.")

    def get_context_window(self) -> str:
        """
        Returns formatted conversation history for follow-up context.
        Used to prepend to the RAG prompt for multi-turn awareness.
        """
        if not self.history:
            return ""

        parts = ["PREVIOUS CONVERSATION:"]
        for turn in self.history[-5:]:  # Last 5 turns for context
            parts.append(f"User: {turn['question']}")
            # Truncate long answers for context window
            answer = turn['answer']
            if len(answer) > 500:
                answer = answer[:500] + "..."
            parts.append(f"Assistant: {answer}")

        return "\n".join(parts)

    def get_history(self) -> List[Dict]:
        """
        Returns the full conversation history.

        Returns:
            List of dicts: [{role, content, timestamp, sources}]
        """
        formatted = []
        for turn in self.history:
            formatted.append({
                "role": "user",
                "content": turn["question"],
                "timestamp": turn["timestamp"],
                "sources": []
            })
            formatted.append({
                "role": "assistant",
                "content": turn["answer"],
                "timestamp": turn["timestamp"],
                "sources": turn.get("sources", [])
            })
        return formatted

    def rephrase_query(self, current_query: str) -> str:
        """
        Rephrase ambiguous follow-up queries using conversation context.
        Detects pronouns and references, injects prior context.

        Args:
            current_query: The user's latest query.

        Returns:
            Rephrased query string (or original if no rephrasing needed).
        """
        if not self.history:
            return current_query

        # Detect ambiguous queries (pronouns, short references, etc.)
        ambiguous_markers = [
            "it", "this", "that", "these", "those", "they", "them",
            "the same", "the above", "the previous", "more about",
            "explain more", "what about", "how about", "tell me more",
            "second point", "first point", "third point", "last point",
            "elaborate", "detail", "expand", "clarify"
        ]

        query_lower = current_query.lower().strip()

        is_ambiguous = (
            len(query_lower.split()) <= 6 or
            any(marker in query_lower for marker in ambiguous_markers)
        )

        if not is_ambiguous:
            return current_query

        # Build rephrased query with context
        last_turn = self.history[-1]
        prev_question = last_turn["question"]
        prev_answer_snippet = last_turn["answer"][:300]

        rephrased = (
            f"Given the previous question was '{prev_question}' "
            f"and the answer discussed: '{prev_answer_snippet}...', "
            f"the user now asks: {current_query}"
        )

        logger.info(f"Rephrased query: '{current_query}' -> '{rephrased[:100]}...'")
        return rephrased

    def clear(self):
        """Clear all conversation history."""
        self.history = []
        logger.info("Conversation memory cleared.")

    def __len__(self):
        return len(self.history)
