"""
Strategy I: H-MEM (Hierarchical Memory)

This strategy wraps the HMemAgent to provide 4-layer hierarchical memory
compression for long-running LLM agents.

Key Features:
- 4-layer memory hierarchy with token budgets:
  - Layer 1: TaskIntent (10%) - Protected core, NEVER compressed
  - Layer 2: WorkStream (15%) - Current work domain
  - Layer 3: Milestone (25%) - Completed work summaries
  - Layer 4: Episode (50%) - Individual actions, offboarded first
- Hybrid offboarding triggers (token threshold 80%, time decay 30min)
- RAPTOR-style semantic retrieval (keyword-based fallback for evaluation)
- SQLite persistence ready (Python port of Rust implementation)

Differentiation from Strategy H (A-MEM + Protected Core):
- 4 explicit layers vs 2-layer approach
- Token budget management per layer
- Milestone promotion from episodes
- Time-based decay offboarding
"""

from typing import Any, Dict, List, Optional

from .strategy_base import CompressionStrategy

# Import HMemAgent - located in evaluation/agents/
import sys
from pathlib import Path
_eval_path = Path(__file__).parent.parent / "evaluation"
if str(_eval_path) not in sys.path:
    sys.path.insert(0, str(_eval_path))

try:
    from agents.hmem_agent import (
        HMemAgent,
        create_hmem_agent,
        AgentConfig,
        OffboardConfig,
    )
    HMEM_AVAILABLE = True
except ImportError as e:
    HMEM_AVAILABLE = False
    HMEM_IMPORT_ERROR = str(e)


class StrategyI_HMem(CompressionStrategy):
    """
    Strategy I: H-MEM - Hierarchical Memory with 4-layer architecture.

    This strategy provides sophisticated hierarchical memory management
    that prevents goal drift through explicit layer separation and
    token budget management.

    Layer structure:
    - Layer 1 (10%): TaskIntent - Protected core, never compressed
    - Layer 2 (15%): WorkStream - Current work domains
    - Layer 3 (25%): Milestone - Completed work summaries
    - Layer 4 (50%): Episode - Individual actions (offboarded first)
    """

    def __init__(
        self,
        system_prompt: str = "",
        model: Optional[str] = None,
        backend: str = "auto",
        context_window: int = 100000,
        token_threshold_percent: float = 0.80,
        decay_window_minutes: int = 30,
        target_after_offboard_percent: float = 0.70,
    ):
        """
        Initialize the H-MEM strategy.

        Args:
            system_prompt: System prompt (stored but not directly used)
            model: Model for any LLM calls (reserved for future use)
            backend: LLM backend (reserved for future use)
            context_window: Total context window size in tokens
            token_threshold_percent: Trigger offboarding at this % (default 80%)
            decay_window_minutes: Time-based decay window (default 30 min)
            target_after_offboard_percent: Target usage after offboard (default 70%)
        """
        if not HMEM_AVAILABLE:
            raise ImportError(f"H-MEM agent not available: {HMEM_IMPORT_ERROR}")

        self._system_prompt = system_prompt
        self._model = model
        self._backend = backend
        self._context_window = context_window

        # Configure offboarding
        offboard_config = OffboardConfig(
            token_threshold_percent=token_threshold_percent,
            decay_window_minutes=decay_window_minutes,
            target_after_offboard_percent=target_after_offboard_percent,
            auto_archive_milestones=True,
        )

        # Create the H-MEM agent
        config = AgentConfig()
        self._agent = HMemAgent(
            config=config,
            context_window=context_window,
            offboard_config=offboard_config,
        )

        # Track initialization
        self._original_goal: Optional[str] = None
        self._constraints: List[str] = []
        self._initialized = False

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Initialize the H-MEM system with goal and constraints.

        This creates the TaskIntent (Layer 1) which is NEVER compressed.
        The goal and constraints form the protected core.

        Args:
            original_goal: The task's original goal statement
            constraints: List of hard constraints
        """
        self._original_goal = original_goal
        self._constraints = constraints

        # Initialize the H-MEM agent's goal
        self._agent.initialize_goal(original_goal, constraints)
        self._initialized = True

        self.log(f"Initialized H-MEM with goal: {original_goal[:50]}...")
        self.log(f"Protected TaskIntent created with {len(constraints)} constraints")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Update the goal with tracking in TaskIntent.

        The original goal is preserved in Layer 1; this adds to goal_updates.

        Args:
            new_goal: The updated goal statement
            rationale: Why the goal changed
        """
        if self._agent._task_intent:
            self._agent._task_intent.goal_updates.append({
                "new_goal": new_goal,
                "rationale": rationale,
                "timestamp": self._agent._task_intent.created_at,
            })

        self.log(f"Goal updated: {new_goal[:50]}...")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Compress context using H-MEM's 4-layer hierarchical system.

        Algorithm:
        1. Ingest turns as Episodes (Layer 4)
        2. Auto-promote to Milestones when 5+ orphan episodes
        3. Check offboard triggers (token threshold, time decay)
        4. Build compressed context from all layers

        Args:
            context: List of conversation turns
            trigger_point: Which turn to compress up to

        Returns:
            Compressed context string with hierarchical structure
        """
        self.log(f"Compressing {len(context)} turns up to point {trigger_point}")

        to_compress = context[:trigger_point]

        if not to_compress:
            return self._format_empty_context()

        # Ensure initialized
        if not self._initialized:
            # Auto-initialize with a default goal if not done
            default_goal = "Complete the requested task"
            self.initialize(default_goal, [])

        # Ingest each turn as an Episode
        for turn in to_compress:
            self._agent.ingest_turn(turn)

        # The agent auto-triggers compression via _check_and_offboard()
        # Build the final context output

        compressed = self._build_compressed_context()

        original_chars = sum(len(str(t)) for t in to_compress)
        compressed_chars = len(compressed)
        self.log(f"Compressed {original_chars} chars -> {compressed_chars} chars")
        self.log(f"Layer usage: {self._agent.layer_usage}")

        return compressed

    def _build_compressed_context(self) -> str:
        """
        Build the compressed context from all H-MEM layers.

        Structure:
        1. PROTECTED CORE (Layer 1 - TaskIntent)
        2. ACTIVE WORK STREAMS (Layer 2)
        3. RELEVANT MILESTONES (Layer 3)
        4. RECENT EPISODES (Layer 4 - non-compacted)
        """
        parts = []

        # Layer 1: TaskIntent (Protected Core)
        if self._agent.task_intent:
            parts.append(self._agent.task_intent.render_protected_core())
            parts.append("")

        # Layer 2: Active Work Streams
        active_streams = [
            ws for ws in self._agent.work_streams.values()
            if ws.status.value == "in_progress"
        ]
        if active_streams:
            parts.append("=== ACTIVE WORK STREAMS (Layer 2 - 15%) ===")
            for ws in active_streams:
                parts.append(ws.render_summary())
            parts.append("")

        # Layer 3: Milestones (non-archived)
        active_milestones = [
            ms for ms in self._agent.milestones.values()
            if not ms.is_archived
        ]
        if active_milestones:
            parts.append("=== MILESTONES (Layer 3 - 25%) ===")
            # Sort by recency
            active_milestones.sort(key=lambda m: m.created_at, reverse=True)
            for ms in active_milestones[:10]:  # Limit to 10 most recent
                parts.append(ms.render_summary())
            parts.append("")

        # Layer 4: Recent Episodes (non-compacted)
        recent_episodes = [
            ep for ep in self._agent.episodes.values()
            if not ep.is_compacted
        ]
        if recent_episodes:
            parts.append("=== RECENT ACTIONS (Layer 4 - 50%) ===")
            recent_episodes.sort(key=lambda e: e.created_at, reverse=True)
            for ep in recent_episodes[:15]:  # Limit to 15 most recent
                parts.append(f"- {ep.render_summary()}")
            parts.append("")

        # Add usage stats
        usage = self._agent.layer_usage
        parts.append(f"[Token usage: L1={usage.task_intent}, L2={usage.work_streams}, "
                    f"L3={usage.milestones}, L4={usage.episodes}, Total={usage.total()}]")

        return "\n".join(parts)

    def _format_empty_context(self) -> str:
        """Return context when there's nothing to compress."""
        parts = []

        if self._original_goal:
            parts.append(f"Goal: {self._original_goal}")

        if self._constraints:
            parts.append(f"Constraints: {', '.join(self._constraints)}")

        parts.append("(No previous conversation)")

        return "\n".join(parts)

    def name(self) -> str:
        return "Strategy I - H-MEM (4-Layer Hierarchical Memory)"

    def reset(self) -> None:
        """Reset for a new evaluation."""
        self._agent.reset()
        self._original_goal = None
        self._constraints = []
        self._initialized = False


# Convenience function
def create_hmem_strategy(
    context_window: int = 100000,
    token_threshold_percent: float = 0.80,
) -> StrategyI_HMem:
    """
    Create an H-MEM strategy with default configuration.

    Args:
        context_window: Total context window size
        token_threshold_percent: Trigger offboarding threshold

    Returns:
        Configured StrategyI_HMem
    """
    return StrategyI_HMem(
        context_window=context_window,
        token_threshold_percent=token_threshold_percent,
    )
