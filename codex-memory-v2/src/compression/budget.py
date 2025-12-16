"""
Token budget management for SFHM v2.

Provides accurate token counting and budget enforcement across all memory layers.
Uses tiktoken for accurate counts compatible with GPT-4o models.
"""

from dataclasses import dataclass
from math import ceil
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Try to import tiktoken, fall back to heuristic if unavailable
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken not available, using heuristic token counting")


class TokenCounter:
    """
    Token counting utility using tiktoken or heuristic fallback.

    Uses the cl100k_base encoding (GPT-4o compatible) for accurate counts.
    Falls back to character-based heuristic (~4 chars per token) if
    tiktoken is not available.
    """

    def __init__(self, model: str = "gpt-4o"):
        """
        Initialize the token counter.

        Args:
            model: Model name for encoding selection (default: gpt-4o)
        """
        self.model = model
        self._encoder = None

        if TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.encoding_for_model(model)
            except KeyError:
                # Fall back to cl100k_base for unknown models
                self._encoder = tiktoken.get_encoding("cl100k_base")
            logger.debug(f"Using tiktoken encoder for {model}")
        else:
            logger.debug("Using heuristic token counting")

    def count(self, text: str) -> int:
        """
        Count tokens in text accurately.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        if not text:
            return 0

        if self._encoder is not None:
            return len(self._encoder.encode(text))

        # Heuristic fallback: ~4 characters per token
        return self.estimate(text)

    def estimate(self, text: str) -> int:
        """
        Fast estimate of token count (heuristic).

        Useful for quick checks before doing accurate counting.
        Generally overestimates slightly to be safe.

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated number of tokens
        """
        if not text:
            return 0
        # ~4 characters per token, rounded up for safety
        return ceil(len(text) / 4)

    def count_messages(self, messages: List[Dict[str, str]]) -> int:
        """
        Count tokens in a list of chat messages.

        Accounts for message structure overhead.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Total tokens including overhead
        """
        total = 0
        for msg in messages:
            # Each message has ~4 tokens overhead for role/structure
            total += 4
            total += self.count(msg.get("role", ""))
            total += self.count(msg.get("content", ""))
        # Conversation has additional overhead
        total += 2
        return total


@dataclass
class BudgetAllocation:
    """Token budget allocation for a layer or component."""
    name: str
    budget_tokens: int
    current_tokens: int = 0
    min_tokens: int = 0  # Minimum tokens to preserve

    @property
    def utilization(self) -> float:
        """Current utilization as a fraction."""
        if self.budget_tokens <= 0:
            return 0.0
        return self.current_tokens / self.budget_tokens

    @property
    def available(self) -> int:
        """Tokens available before hitting budget."""
        return max(0, self.budget_tokens - self.current_tokens)

    @property
    def is_over_budget(self) -> bool:
        """True if over budget."""
        return self.current_tokens > self.budget_tokens


class TokenBudgetManager:
    """
    Manages token budgets across all SFHM layers.

    Handles:
    - Budget allocation per layer
    - Utilization tracking
    - Compression threshold detection
    - Budget reallocation
    """

    # Default layer budget percentages (must sum to 1.0)
    DEFAULT_BUDGETS = {
        "task_intent": 0.10,    # 10% - never compressed
        "salience_core": 0.25,  # 25% - Agent-as-Judge
        "code_graph": 0.15,     # 15% - code structure
        "workstream": 0.20,     # 20% - active context
        "episodes": 0.30,       # 30% - compressed history
    }

    def __init__(
        self,
        context_window: int,
        budgets: Optional[Dict[str, float]] = None,
        compression_threshold: float = 0.85,
        target_after_compression: float = 0.70,
    ):
        """
        Initialize the budget manager.

        Args:
            context_window: Total context window size in tokens
            budgets: Optional custom budget percentages per layer
            compression_threshold: Trigger compression at this utilization
            target_after_compression: Target utilization after compression
        """
        self.context_window = context_window
        self.compression_threshold = compression_threshold
        self.target_after_compression = target_after_compression

        # Use custom budgets or defaults
        budget_pcts = budgets or self.DEFAULT_BUDGETS

        # Validate budgets sum to ~1.0
        total = sum(budget_pcts.values())
        if abs(total - 1.0) > 0.01:
            logger.warning(f"Budget percentages sum to {total}, not 1.0")

        # Create allocations
        self._allocations: Dict[str, BudgetAllocation] = {}
        for name, pct in budget_pcts.items():
            budget_tokens = int(context_window * pct)
            self._allocations[name] = BudgetAllocation(
                name=name,
                budget_tokens=budget_tokens,
            )

        self._token_counter = TokenCounter()

    def get_budget(self, layer_name: str) -> int:
        """Get budget allocation for a layer."""
        if layer_name not in self._allocations:
            return 0
        return self._allocations[layer_name].budget_tokens

    def update_usage(self, layer_name: str, current_tokens: int) -> None:
        """Update current token usage for a layer."""
        if layer_name in self._allocations:
            self._allocations[layer_name].current_tokens = current_tokens

    def get_utilization(self, layer_name: str) -> float:
        """Get current utilization for a layer."""
        if layer_name not in self._allocations:
            return 0.0
        return self._allocations[layer_name].utilization

    def get_total_utilization(self) -> float:
        """Get total utilization across all layers."""
        total_used = sum(a.current_tokens for a in self._allocations.values())
        return total_used / self.context_window

    def should_compress(self) -> bool:
        """Check if compression should be triggered."""
        return self.get_total_utilization() > self.compression_threshold

    def get_compression_target(self) -> int:
        """Get target total tokens after compression."""
        return int(self.context_window * self.target_after_compression)

    def get_tokens_to_free(self) -> int:
        """Get number of tokens that need to be freed."""
        current = sum(a.current_tokens for a in self._allocations.values())
        target = self.get_compression_target()
        return max(0, current - target)

    def get_compression_plan(self) -> List[Dict[str, int]]:
        """
        Generate a compression plan per layer.

        Returns list of (layer_name, target_tokens) in compression order.
        Layers are compressed in order: episodes → workstream → code_graph → salience_core
        TaskIntent is excluded (never compressed).
        """
        tokens_to_free = self.get_tokens_to_free()
        if tokens_to_free <= 0:
            return []

        plan = []
        freed = 0

        # Compression order (first to last)
        order = ["episodes", "workstream", "code_graph", "salience_core"]

        for layer_name in order:
            if freed >= tokens_to_free:
                break

            if layer_name not in self._allocations:
                continue

            alloc = self._allocations[layer_name]
            # Target is the layer's budget allocation
            target = alloc.budget_tokens

            if alloc.current_tokens > target:
                can_free = alloc.current_tokens - target
                to_free = min(can_free, tokens_to_free - freed)

                plan.append({
                    "layer": layer_name,
                    "current": alloc.current_tokens,
                    "target": alloc.current_tokens - to_free,
                    "to_free": to_free,
                })
                freed += to_free

        return plan

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get budget statistics for all layers."""
        return {
            name: {
                "budget": alloc.budget_tokens,
                "current": alloc.current_tokens,
                "utilization": alloc.utilization,
                "available": alloc.available,
            }
            for name, alloc in self._allocations.items()
        }

    def __repr__(self) -> str:
        total_util = self.get_total_utilization()
        return f"TokenBudgetManager(window={self.context_window}, utilization={total_util:.1%})"
