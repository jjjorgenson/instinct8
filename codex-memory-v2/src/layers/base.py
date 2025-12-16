"""
Base classes for SFHM v2 memory layers.

This module provides the abstract base class and common types for all
5 memory layers in the Salience-First Hierarchical Memory architecture.

Layer Budget Allocation:
- L1 TaskIntent: 10% (never compressed)
- L2 SalienceCore: 25% (Agent-as-Judge extracted)
- L3 CodeGraph: 15% (code structure)
- L4 WorkStream: 20% (active context)
- L5 Episodes: 30% (compressed history)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from ..compression.budget import TokenCounter


class LayerType(Enum):
    """
    Memory layer types with their priority and budget percentages.

    Priority determines compression order (higher = compress later):
    - Episodes (lowest priority) compressed first
    - TaskIntent (highest priority) NEVER compressed

    Budget is the percentage of total context window allocated to this layer.
    """
    TASK_INTENT = (1, 0.10)    # 10% - Never compressed, highest priority
    SALIENCE_CORE = (2, 0.25)  # 25% - Agent-as-Judge extracted salient info
    CODE_GRAPH = (3, 0.15)     # 15% - Structured code knowledge
    WORKSTREAM = (4, 0.20)     # 20% - Active context and recent turns
    EPISODES = (5, 0.30)       # 30% - Compressed history

    @property
    def priority(self) -> int:
        """Layer priority (1=highest, 5=lowest)."""
        return self.value[0]

    @property
    def budget_percent(self) -> float:
        """Percentage of context window allocated to this layer."""
        return self.value[1]

    @classmethod
    def compression_order(cls) -> List['LayerType']:
        """
        Return layers in compression order (compress first → last).

        Order: Episodes → WorkStream → CodeGraph → SalienceCore
        TaskIntent is excluded (never compressed).
        """
        return [
            cls.EPISODES,
            cls.WORKSTREAM,
            cls.CODE_GRAPH,
            cls.SALIENCE_CORE,
        ]


@dataclass
class LayerStats:
    """
    Token usage statistics for a memory layer.

    Tracks current usage, budget allocation, and item counts
    for monitoring and compression decisions.
    """
    current_tokens: int = 0
    budget_tokens: int = 0
    item_count: int = 0
    last_compression: Optional[str] = None
    last_update: Optional[str] = None

    @property
    def utilization(self) -> float:
        """Current utilization as a fraction (0.0 to 1.0+)."""
        if self.budget_tokens <= 0:
            return 0.0
        return self.current_tokens / self.budget_tokens

    @property
    def is_over_budget(self) -> bool:
        """True if current tokens exceed budget."""
        return self.current_tokens > self.budget_tokens

    @property
    def tokens_available(self) -> int:
        """Tokens remaining before hitting budget."""
        return max(0, self.budget_tokens - self.current_tokens)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "current_tokens": self.current_tokens,
            "budget_tokens": self.budget_tokens,
            "utilization": self.utilization,
            "item_count": self.item_count,
            "last_compression": self.last_compression,
            "last_update": self.last_update,
        }


class LayerBase(ABC):
    """
    Abstract base class for all SFHM memory layers.

    Each layer implements:
    - add(): Add items to the layer
    - render(): Generate context string for LLM
    - compress(): Reduce token usage to target
    - query(): Retrieve relevant items

    Layers are responsible for tracking their own token usage
    and respecting their allocated budget.
    """

    def __init__(
        self,
        layer_type: LayerType,
        context_window: int,
        token_counter: 'TokenCounter',
    ):
        """
        Initialize a memory layer.

        Args:
            layer_type: The type of this layer (determines budget)
            context_window: Total context window size in tokens
            token_counter: Token counting utility
        """
        self.layer_type = layer_type
        self.context_window = context_window
        self.token_counter = token_counter

        # Calculate budget for this layer
        budget_tokens = int(context_window * layer_type.budget_percent)

        self._stats = LayerStats(
            budget_tokens=budget_tokens,
            last_update=datetime.utcnow().isoformat(),
        )

    @abstractmethod
    def add(self, item: Any) -> bool:
        """
        Add an item to the layer.

        Args:
            item: The item to add (type depends on layer)

        Returns:
            True if item was added, False if rejected (e.g., duplicate)
        """
        pass

    @abstractmethod
    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render layer content as a context string for LLM.

        Args:
            max_tokens: Optional limit on output tokens

        Returns:
            Formatted string representing layer content
        """
        pass

    @abstractmethod
    def compress(self, target_tokens: int) -> int:
        """
        Compress layer content to target token count.

        Args:
            target_tokens: Target token count after compression

        Returns:
            Number of tokens freed by compression
        """
        pass

    @abstractmethod
    def query(self, query: str, k: int = 5) -> List[Any]:
        """
        Retrieve relevant items from the layer.

        Args:
            query: Query string for relevance matching
            k: Maximum number of items to return

        Returns:
            List of relevant items from this layer
        """
        pass

    @property
    def stats(self) -> LayerStats:
        """Get current layer statistics."""
        return self._stats

    @property
    def is_over_budget(self) -> bool:
        """Check if layer exceeds its token budget."""
        return self._stats.is_over_budget

    def _update_stats(self) -> None:
        """
        Update statistics after modifications.

        Subclasses should call this after adding/removing items.
        """
        self._stats.last_update = datetime.utcnow().isoformat()

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text using the token counter."""
        return self.token_counter.count(text)

    def _generate_id(self) -> str:
        """Generate a unique ID for items."""
        import uuid
        return str(uuid.uuid4())[:8]

    def reset(self) -> None:
        """Reset the layer to initial state."""
        self._stats = LayerStats(
            budget_tokens=self._stats.budget_tokens,
            last_update=datetime.utcnow().isoformat(),
        )


class TokenCounterProtocol(Protocol):
    """Protocol for token counting implementations."""

    def count(self, text: str) -> int:
        """Count tokens in text."""
        ...

    def estimate(self, text: str) -> int:
        """Fast estimate of token count."""
        ...
