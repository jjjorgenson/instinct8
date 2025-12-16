"""
Evaluation Framework Adapters for SFHM v2.

Provides adapters to integrate SFHM v2 with the existing evaluation
framework, allowing direct comparison with other strategies.

Includes:
- SFHMStrategy: CompressionStrategy implementation
- SFHMAgent: BaseAgent implementation
"""

from typing import Any, Dict, List, Optional
import sys
from pathlib import Path

# Add parent paths for imports
_sfhm_path = Path(__file__).parent.parent.parent
if str(_sfhm_path) not in sys.path:
    sys.path.insert(0, str(_sfhm_path))

# Import SFHM v2 components
from src.core.memory_manager import SFHMMemoryManager

# Try to import evaluation framework types
try:
    from strategies.strategy_base import CompressionStrategy
    STRATEGY_BASE_AVAILABLE = True
except ImportError:
    STRATEGY_BASE_AVAILABLE = False

try:
    from evaluation.agents.base import BaseAgent, AgentConfig
    AGENT_BASE_AVAILABLE = True
except ImportError:
    AGENT_BASE_AVAILABLE = False


class SFHMStrategy:
    """
    Compression strategy wrapper for SFHM v2.

    Allows SFHM v2 to be used as a drop-in replacement
    for existing compression strategies in the evaluation harness.

    Implements the CompressionStrategy interface:
    - initialize(goal, constraints)
    - update_goal(new_goal, rationale)
    - compress(context, trigger_point) -> str
    - name() -> str
    """

    def __init__(
        self,
        context_window: int = 128000,
        extraction_model: str = "gpt-4o",
        auto_compress: bool = False,  # Let harness control compression
    ):
        """
        Initialize SFHM strategy.

        Args:
            context_window: Total context window size
            extraction_model: Model for salience extraction
            auto_compress: Whether to auto-compress (default False for harness control)
        """
        self._manager = SFHMMemoryManager(
            context_window=context_window,
            extraction_model=extraction_model,
            auto_compress=auto_compress,
        )
        self._original_goal: Optional[str] = None
        self._constraints: List[str] = []
        self._logs: List[str] = []

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Initialize with goal and constraints.

        Args:
            original_goal: The task's original goal statement
            constraints: List of hard constraints
        """
        self._original_goal = original_goal
        self._constraints = constraints
        self._manager.initialize(original_goal, constraints)
        self.log(f"Initialized with goal: {original_goal[:50]}...")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Update the goal.

        Args:
            new_goal: The updated goal statement
            rationale: Why the goal changed
        """
        self._manager.task_intent.add_goal_update(new_goal, rationale)
        self.log(f"Goal updated: {new_goal[:50]}...")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Compress context up to trigger point.

        Steps:
        1. Ingest turns up to trigger point
        2. Extract salience
        3. Create episode from compressed turns
        4. Compress if needed
        5. Build and return context

        Args:
            context: List of conversation turns
            trigger_point: Which turn index to compress up to

        Returns:
            Compressed context string
        """
        self.log(f"Compressing {len(context)} turns up to point {trigger_point}")

        # Get turns to compress
        to_compress = context[:trigger_point]

        if not to_compress:
            return self._manager.build_context()

        # Ingest each turn
        for turn in to_compress:
            self._manager.ingest_turn(turn)

        # Extract salience from compressed turns
        num_salient = self._manager.extract_salience(to_compress)
        self.log(f"Extracted {num_salient} salient items")

        # Create episode from compressed turns
        if len(to_compress) >= 5:  # Only create episode if enough turns
            episode = self._manager.create_episode(to_compress)
            self.log(f"Created episode: {episode.id}")

        # Compress if over budget
        tokens_before = self._manager.get_total_tokens()
        tokens_freed = self._manager.compress()

        if tokens_freed > 0:
            self.log(f"Compressed: {tokens_before} -> {self._manager.get_total_tokens()} tokens")

        # Build and return context
        return self._manager.build_context()

    def name(self) -> str:
        """Return the strategy's human-readable name."""
        return "SFHM v2 - Salience-First Hierarchical Memory"

    def log(self, msg: str) -> None:
        """Log a message with strategy name prefix."""
        log_msg = f"[{self.name()}] {msg}"
        self._logs.append(log_msg)
        print(log_msg)

    def get_compression_ratio(self, original_tokens: int, compressed_tokens: int) -> float:
        """Calculate compression ratio."""
        if original_tokens == 0:
            return 0.0
        return compressed_tokens / original_tokens

    def format_context(self, turns: List[Dict[str, Any]]) -> str:
        """Format turns as string (compatibility method)."""
        result = []
        for turn in turns:
            turn_id = turn.get("id", "?")
            role = turn.get("role", "unknown")
            content = turn.get("content", "")
            result.append(f"Turn {turn_id} ({role}): {content}")
        return "\n".join(result)

    def reset(self) -> None:
        """Reset for new evaluation."""
        self._manager.reset()
        self._original_goal = None
        self._constraints = []
        self._logs = []


class SFHMAgent:
    """
    Agent adapter for SFHM v2.

    Implements BaseAgent interface for the unified evaluation framework.
    """

    def __init__(
        self,
        config: Optional[Any] = None,
        context_window: int = 128000,
    ):
        """
        Initialize SFHM agent.

        Args:
            config: Agent configuration (optional, for compatibility)
            context_window: Total context window size
        """
        self._config = config
        self._manager = SFHMMemoryManager(context_window=context_window)
        self._initialized = False

    @property
    def name(self) -> str:
        """Agent name."""
        return "SFHMAgent(Salience-First Hierarchical Memory)"

    def initialize_goal(self, goal: str, constraints: List[str]) -> None:
        """
        Initialize with goal and constraints.

        Args:
            goal: The task's goal statement
            constraints: List of constraints
        """
        self._manager.initialize(goal, constraints)
        self._initialized = True

    def ingest_turn(self, turn: Dict[str, Any]) -> None:
        """
        Ingest a conversation turn.

        Args:
            turn: Turn dictionary
        """
        if not self._initialized:
            # Auto-initialize with default goal if not done
            self._manager.initialize("Complete the requested task", [])
            self._initialized = True

        self._manager.ingest_turn(turn)

    def answer_question(
        self,
        question: str,
        category: Optional[int] = None,
        reference_answer: Optional[str] = None,
    ) -> str:
        """
        Answer a question using memory context.

        Args:
            question: Question to answer
            category: Optional category hint
            reference_answer: Optional reference for comparison

        Returns:
            Answer based on memory context
        """
        # Build context relevant to the question
        context = self._manager.build_context(query=question)

        # For evaluation, return the context
        # In production, this would call an LLM
        if "goal" in question.lower() or "task" in question.lower():
            return f"The goal is: {self._manager.task_intent.get_current_goal()}"

        if "constraint" in question.lower():
            constraints = self._manager.task_intent.constraints
            if constraints:
                return "Constraints: " + "; ".join(constraints)
            return "No constraints specified."

        # Default: return summary of context
        return context[:1000] + "..." if len(context) > 1000 else context

    def get_context_size(self) -> int:
        """Get current token usage."""
        return self._manager.get_total_tokens()

    def compress(self, trigger_point: Optional[int] = None) -> None:
        """Trigger compression."""
        self._manager.compress()

    def reset(self) -> None:
        """Reset for new evaluation."""
        self._manager.reset()
        self._initialized = False


# Register with strategy base if available
if STRATEGY_BASE_AVAILABLE:
    # Make SFHMStrategy inherit from CompressionStrategy
    class SFHMStrategyRegistered(CompressionStrategy, SFHMStrategy):
        """SFHM Strategy registered with evaluation framework."""
        pass
