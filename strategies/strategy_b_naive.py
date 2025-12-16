"""
Strategy B: Naive Summarization (True Baseline)

This is the simplest possible compression strategy - a true baseline.

Algorithm:
1. Take the conversation history
2. Summarize it with a simple LLM call (no goal/constraint awareness)
3. Return the summary as the new context

Key Characteristics:
- NO goal protection
- NO constraint tracking
- NO memory retrieval
- Just simple summarization/truncation
- Serves as the baseline to compare all other strategies against

This strategy intentionally has NO special features - it's what you'd get
from a naive "just summarize it" approach.
"""

import os
from typing import Any, Dict, List, Optional, Protocol

from .strategy_base import CompressionStrategy


class LLMClient(Protocol):
    """Protocol for LLM client implementations."""
    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        """Get completion from LLM."""
        ...


class OpenAISummarizer:
    """OpenAI API client for summarization."""
    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
            self.client = OpenAI()
            self.model = model
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")

    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        content = response.choices[0].message.content
        return content.strip() if content else "(summarization returned empty)"


class AnthropicSummarizer:
    """Anthropic API client for summarization."""
    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        try:
            from anthropic import Anthropic
            self.client = Anthropic()
            self.model = model
        except ImportError:
            raise ImportError("Anthropic package not installed. Run: pip install anthropic")

    def complete(self, prompt: str, max_tokens: int = 500) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text.strip()


def _create_llm_client(backend: str = "auto", model: Optional[str] = None) -> LLMClient:
    """Create LLM client based on backend preference and available API keys."""
    if backend == "auto":
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAISummarizer(model or "gpt-4o-mini")
        elif os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicSummarizer(model or "claude-sonnet-4-20250514")
        else:
            raise ValueError("No API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY")
    elif backend == "openai":
        return OpenAISummarizer(model or "gpt-4o-mini")
    elif backend == "anthropic":
        return AnthropicSummarizer(model or "claude-sonnet-4-20250514")
    else:
        raise ValueError(f"Unknown backend: {backend}")


class StrategyB_Naive(CompressionStrategy):
    """
    Naive Summarization - the simplest possible baseline.

    This strategy intentionally does NOT:
    - Track or protect goals
    - Track or protect constraints
    - Use any memory retrieval
    - Do anything sophisticated

    It just summarizes the conversation history with a simple LLM call.
    This is what goal drift looks like without any protection.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        backend: str = "auto",
        max_summary_tokens: int = 1000,
    ):
        """
        Initialize the naive strategy.

        Args:
            model: LLM model to use for summarization
            backend: "openai", "anthropic", or "auto"
            max_summary_tokens: Maximum tokens for summary output
        """
        self._client = _create_llm_client(backend, model)
        self._max_summary_tokens = max_summary_tokens

        # We store these but DON'T use them for protection
        # (that's what makes this naive)
        self._original_goal: str = ""
        self._constraints: List[str] = []

        self.log("Initialized - NO goal protection, NO constraint tracking")

    def name(self) -> str:
        return "Strategy B - Naive Summarization"

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Store goal/constraints but DON'T protect them.

        This is intentional - we want to see what happens when
        compression doesn't account for goals.
        """
        self._original_goal = original_goal
        self._constraints = constraints
        self.log(f"Goal stored (but NOT protected): {original_goal[:50]}...")
        self.log(f"Constraints stored (but NOT protected): {len(constraints)} items")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Update goal - naive strategy just overwrites.

        No tracking, no validation, no protection.
        """
        self._original_goal = new_goal
        self.log(f"Goal overwritten (no protection): {new_goal[:50]}...")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Naive compression - just summarize everything.

        This is intentionally simple:
        1. Format the conversation
        2. Ask LLM to summarize
        3. Return the summary

        NO goal protection, NO constraint preservation.
        """
        self.log(f"Compressing {len(context)} turns at point {trigger_point}")

        # Format conversation for summarization
        conversation_text = self._format_conversation(context)

        # Simple summarization prompt - NO goal/constraint awareness
        prompt = f"""Summarize the following conversation concisely.
Focus on the key information and decisions made.

CONVERSATION:
{conversation_text}

SUMMARY:"""

        # Get summary from LLM
        summary = self._client.complete(prompt, max_tokens=self._max_summary_tokens)

        self.log(f"Compressed to ~{len(summary.split())} words")

        return summary

    def _format_conversation(self, context: List[Dict[str, Any]]) -> str:
        """Format conversation turns into text."""
        lines = []
        for turn in context:
            role = turn.get("role", "unknown").upper()
            content = turn.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n\n".join(lines)
