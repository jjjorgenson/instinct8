"""
Strategy K: SFHM - Salience-First Hierarchical Memory

A 5-layer hierarchical memory system with Agent-as-Judge salience scoring.

This strategy combines the best elements of:
- Strategy G (Selective Salience) - Agent-as-Judge extraction
- Strategy I (H-MEM) - Hierarchical memory layers
- Strategy D (Protected Core) - Goal/constraint protection

Architecture:
- L1 TaskIntent (10%): Goals, constraints - NEVER compressed
- L2 SalienceCore (25%): Agent-as-Judge extracted salient info
- L3 CodeGraph (15%): Structured code knowledge
- L4 WorkStream (20%): Active context, recent turns
- L5 Episodes (30%): Compressed history

Target Metrics:
- Episode Recall: ≥90%
- Category Recall: ≥80%
- Goal Coherence: ≥99%
- Constraint Recall: =100%
- Hierarchy Drift: <10%
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add paths
_parent = Path(__file__).parent.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from strategies.strategy_base import CompressionStrategy

# Try to import Rust backend first, fall back to Python
RUST_BACKEND_AVAILABLE = False
PYTHON_BACKEND_AVAILABLE = False

try:
    # Try Rust backend via PyO3
    import sfhm_py
    RUST_BACKEND_AVAILABLE = True
except ImportError:
    pass

try:
    # Try Python backend - add path first
    _codex_memory_path = Path(__file__).parent.parent / "codex-memory-v2"
    if str(_codex_memory_path) not in sys.path:
        sys.path.insert(0, str(_codex_memory_path))
    from src import SFHMMemoryManager
    PYTHON_BACKEND_AVAILABLE = True
except ImportError:
    pass


class StrategyK_SFHM(CompressionStrategy):
    """
    Salience-First Hierarchical Memory Strategy.

    Uses a 5-layer hierarchy with Agent-as-Judge salience scoring
    to achieve high recall while maintaining goal coherence.

    Backend Support:
    - Rust (sfhm-rs via PyO3) - Preferred for performance
    - Python (codex-memory-v2) - Fallback
    """

    def __init__(
        self,
        context_window: int = 128000,
        extraction_model: str = "gpt-4o",
        auto_compress: bool = False,  # Let harness control compression
        backend: str = "auto",  # "auto", "rust", "python"
    ):
        """
        Initialize SFHM strategy.

        Args:
            context_window: Total context window size
            extraction_model: Model for salience extraction
            auto_compress: Whether to auto-compress (default False for harness control)
            backend: Which backend to use ("auto", "rust", "python")
        """
        self.context_window = context_window
        self.extraction_model = extraction_model
        self.auto_compress = auto_compress
        self.backend = backend

        # State - initialize before backend
        self._original_goal: Optional[str] = None
        self._constraints: List[str] = []
        self._logs: List[str] = []
        self._initialized = False

        # Track processed turn IDs to avoid re-ingestion
        self._processed_turn_ids: set = set()
        self._compression_count: int = 0

        # Select backend
        self._manager = None
        self._using_rust = False
        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize the appropriate backend."""
        if self.backend == "rust" or (self.backend == "auto" and RUST_BACKEND_AVAILABLE):
            if RUST_BACKEND_AVAILABLE:
                self._manager = sfhm_py.SFHMMemoryManager(
                    context_window=self.context_window,
                    auto_compress=self.auto_compress,
                )
                self._using_rust = True
                self.log("Using Rust backend (sfhm-rs)")
                return

        if self.backend == "python" or (self.backend == "auto" and PYTHON_BACKEND_AVAILABLE):
            if PYTHON_BACKEND_AVAILABLE:
                self._manager = SFHMMemoryManager(
                    context_window=self.context_window,
                    extraction_model=self.extraction_model,
                    auto_compress=self.auto_compress,
                )
                self._using_rust = False
                self.log("Using Python backend (codex-memory-v2)")
                return

        raise RuntimeError(
            "No SFHM backend available. Install either:\n"
            "  - sfhm_py (Rust): cd sfhm-rs && maturin develop\n"
            "  - codex_memory_v2 (Python): pip install -e codex-memory-v2"
        )

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Initialize with goal and constraints.

        Args:
            original_goal: The task's original goal statement
            constraints: List of hard constraints
        """
        # Reset first if already initialized
        if self._initialized:
            self.reset()

        self._original_goal = original_goal
        self._constraints = constraints

        if self._manager is not None:
            self._manager.initialize(original_goal, constraints)

        self._initialized = True
        self.log(f"Initialized with goal: {original_goal[:50]}...")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Update the goal.

        Args:
            new_goal: The updated goal statement
            rationale: Why the goal changed
        """
        if self._manager is not None and hasattr(self._manager, 'task_intent'):
            # Python backend
            self._manager.task_intent.add_goal_update(new_goal, rationale)
        # Rust backend doesn't expose task_intent directly yet

        self.log(f"Goal updated: {new_goal[:50]}...")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Compress context up to trigger point.

        Steps:
        1. Filter out system messages (previous compressed output)
        2. Only ingest NEW turns (not already processed)
        3. Extract salience
        4. Create episode from new turns
        5. Compress if needed
        6. Build and return context

        Args:
            context: List of conversation turns
            trigger_point: Which turn index to compress up to

        Returns:
            Compressed context string
        """
        self._compression_count += 1
        self.log(f"Compressing {len(context)} turns up to point {trigger_point}")

        if self._manager is None:
            return self._fallback_compress(context, trigger_point)

        # Filter out system messages (which contain previous compressed output)
        # and only get actual conversation turns
        raw_turns = []
        for turn in context:
            # Skip system messages that contain our compressed output
            role = turn.get("role", "")
            if role == "system":
                # This is likely our previous compressed output, skip it
                continue
            raw_turns.append(turn)

        # Only process turns we haven't seen before
        new_turns = []
        for turn in raw_turns:
            turn_id = turn.get("turn_id", turn.get("id", id(turn)))
            if turn_id not in self._processed_turn_ids:
                new_turns.append(turn)
                self._processed_turn_ids.add(turn_id)

        self.log(f"Processing {len(new_turns)} new turns (skipped {len(raw_turns) - len(new_turns)} already processed)")

        if not new_turns:
            # No new turns, just return current context
            return self._manager.build_context()

        # Ingest only new turns
        for turn in new_turns:
            self._ingest_turn(turn)

        # Python backend: explicit salience extraction
        if not self._using_rust and hasattr(self._manager, 'extract_salience'):
            num_salient = self._manager.extract_salience(new_turns)
            self.log(f"Extracted {num_salient} salient items")

            # Create episode from new turns
            if len(new_turns) >= 5:
                episode = self._manager.create_episode(new_turns)
                self.log(f"Created episode: {episode.id}")

        # Compress if over budget
        tokens_before = self._manager.get_total_tokens()
        tokens_freed = self._manager.compress()

        if tokens_freed > 0:
            self.log(f"Compressed: {tokens_before} -> {self._manager.get_total_tokens()} tokens")

        # Build and return context
        return self._manager.build_context()

    def _ingest_turn(self, turn: Dict[str, Any]) -> None:
        """Ingest a turn into the memory manager."""
        if self._using_rust:
            self._manager.ingest_turn(turn)
        else:
            self._manager.ingest_turn(turn)

    def _fallback_compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """Fallback compression when no backend available."""
        # Simple goal-preserving compression
        to_compress = context[:trigger_point]

        parts = []

        # Always include goal and constraints (L1)
        if self._original_goal:
            parts.append(f"GOAL: {self._original_goal}")
        if self._constraints:
            parts.append("CONSTRAINTS:")
            for c in self._constraints:
                parts.append(f"  - {c}")

        # Include last few turns (L4 WorkStream)
        recent = to_compress[-8:]
        if recent:
            parts.append("\nRECENT CONTEXT:")
            for turn in recent:
                role = turn.get("role", "unknown")
                content = turn.get("content", "")[:200]
                parts.append(f"  [{role}] {content}")

        return "\n".join(parts)

    def name(self) -> str:
        """Return the strategy's human-readable name."""
        backend = "Rust" if self._using_rust else "Python"
        return f"Strategy K: SFHM ({backend})"

    def log(self, msg: str) -> None:
        """Log a message with strategy name prefix."""
        log_msg = f"[{self.name()}] {msg}"
        self._logs.append(log_msg)
        print(log_msg)

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        if self._manager is not None:
            if self._using_rust:
                return self._manager.get_stats()
            else:
                stats = self._manager.get_stats()
                return {
                    "total_tokens": stats.total_tokens,
                    "budget_tokens": stats.budget_tokens,
                    "utilization": stats.utilization,
                    "compression_count": stats.compression_count,
                    "salience_extractions": stats.salience_extractions,
                }
        return {}

    def reset(self) -> None:
        """Reset for new evaluation."""
        if self._manager is not None:
            self._manager.reset()
        self._original_goal = None
        self._constraints = []
        self._logs = []
        self._initialized = False
        self._processed_turn_ids = set()
        self._compression_count = 0


# Alias for compatibility
SFHMStrategy = StrategyK_SFHM
