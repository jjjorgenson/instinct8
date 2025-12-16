"""
TaskIntent Layer (L1) - Protected Core for SFHM v2.

This layer stores the original goal, constraints, and success criteria.
It is NEVER compressed and provides the anchor for all salience scoring.

Budget: 10% of context window
Compression: NEVER (compress() returns 0)

Target metrics:
- Goal Coherence: ≥99% (Strategy J achieved 100%)
- Constraint Recall: =100% (Strategy J, I achieved 100%)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .base import LayerBase, LayerType
from ..compression.budget import TokenCounter


@dataclass
class GoalUpdate:
    """
    Tracks goal evolution during a session.

    When the user explicitly changes the goal, this records:
    - The new goal statement
    - Why it changed (rationale)
    - Timestamp of the change
    - How much this affects salience scoring
    """
    timestamp: str
    new_goal: str
    rationale: str
    salience_impact: float = 0.5  # How much this affects salience (0-1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "new_goal": self.new_goal,
            "rationale": self.rationale,
            "salience_impact": self.salience_impact,
        }


@dataclass
class SuccessCriterion:
    """
    A measurable success criterion for the task.

    Success criteria help determine when the task is complete
    and guide salience extraction by highlighting what matters.
    """
    description: str
    is_met: bool = False
    evidence: Optional[str] = None
    met_at: Optional[str] = None

    def mark_met(self, evidence: str) -> None:
        """Mark this criterion as met."""
        self.is_met = True
        self.evidence = evidence
        self.met_at = datetime.utcnow().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "description": self.description,
            "is_met": self.is_met,
            "evidence": self.evidence,
            "met_at": self.met_at,
        }


class TaskIntentLayer(LayerBase):
    """
    Layer 1: Protected Core - NEVER compressed.

    Contains:
    - Original goal statement (immutable)
    - Current goal (may evolve)
    - Hard constraints (must/must not)
    - Success criteria
    - Goal evolution history

    This layer provides the anchor for all salience scoring decisions.
    The key question "Would removing this prevent task completion?"
    is always evaluated relative to the TaskIntent.

    CRITICAL: This layer is NEVER compressed. The compress() method
    always returns 0 tokens freed.
    """

    def __init__(
        self,
        context_window: int,
        token_counter: TokenCounter,
    ):
        """
        Initialize the TaskIntent layer.

        Args:
            context_window: Total context window size
            token_counter: Token counting utility
        """
        super().__init__(LayerType.TASK_INTENT, context_window, token_counter)

        # Core protected state
        self.original_goal: Optional[str] = None
        self.constraints: List[str] = []
        self.success_criteria: List[SuccessCriterion] = []
        self.goal_updates: List[GoalUpdate] = []

        # Initialization tracking
        self._initialized = False
        self._created_at: Optional[str] = None

    def initialize(
        self,
        goal: str,
        constraints: List[str],
        success_criteria: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize the task intent with goal and constraints.

        This can only be called once. After initialization, the original
        goal is immutable - only updates can be added.

        Args:
            goal: The task's original goal statement
            constraints: List of hard constraints
            success_criteria: Optional list of success criteria

        Raises:
            ValueError: If already initialized
        """
        if self._initialized:
            raise ValueError("TaskIntent already initialized. Use add_goal_update() to update goal.")

        self.original_goal = goal
        self.constraints = list(constraints)  # Copy to prevent external modification
        self.success_criteria = [
            SuccessCriterion(description=c)
            for c in (success_criteria or [])
        ]
        self._initialized = True
        self._created_at = datetime.utcnow().isoformat()

        self._update_token_count()

    def add_goal_update(
        self,
        new_goal: str,
        rationale: str,
        salience_impact: float = 0.5,
    ) -> None:
        """
        Record a goal evolution.

        The original goal is preserved; this adds an update that reflects
        the current goal state. Goal updates are used to:
        - Track goal evolution over time
        - Adjust salience scoring context
        - Maintain coherence when goals change

        Args:
            new_goal: The updated goal statement
            rationale: Why the goal changed
            salience_impact: How much this affects salience scoring (0-1)
        """
        update = GoalUpdate(
            timestamp=datetime.utcnow().isoformat(),
            new_goal=new_goal,
            rationale=rationale,
            salience_impact=salience_impact,
        )
        self.goal_updates.append(update)
        self._update_token_count()

    def add_constraint(self, constraint: str) -> None:
        """
        Add a new constraint discovered during the task.

        Args:
            constraint: The new constraint to add
        """
        if constraint not in self.constraints:
            self.constraints.append(constraint)
            self._update_token_count()

    def mark_criterion_met(self, index: int, evidence: str) -> bool:
        """
        Mark a success criterion as met.

        Args:
            index: Index of the criterion to mark
            evidence: Evidence that the criterion was met

        Returns:
            True if marked successfully, False if index invalid
        """
        if 0 <= index < len(self.success_criteria):
            self.success_criteria[index].mark_met(evidence)
            return True
        return False

    def get_current_goal(self) -> str:
        """
        Get the current goal (most recent update or original).

        Returns:
            The current goal statement
        """
        if self.goal_updates:
            return self.goal_updates[-1].new_goal
        return self.original_goal or ""

    def get_salience_context(self) -> Dict[str, Any]:
        """
        Get context needed for salience scoring.

        This provides the SalienceJudge with the information needed
        to answer "Would removing this prevent task completion?"

        Returns:
            Dict with goal, constraints, and goal history
        """
        return {
            "original_goal": self.original_goal,
            "current_goal": self.get_current_goal(),
            "constraints": self.constraints,
            "success_criteria": [sc.description for sc in self.success_criteria],
            "goal_updates": [
                {"goal": u.new_goal, "rationale": u.rationale}
                for u in self.goal_updates
            ],
        }

    def add(self, item: Any) -> bool:
        """
        TaskIntent doesn't accept arbitrary additions.

        Use initialize(), add_goal_update(), or add_constraint() instead.

        Returns:
            Always False
        """
        return False

    def compress(self, target_tokens: int) -> int:
        """
        TaskIntent is NEVER compressed.

        This is the protected core of SFHM. Removing any information
        from here would directly impact goal coherence and constraint recall.

        Returns:
            Always 0 (no tokens freed)
        """
        # Record that compression was attempted but not performed
        self._stats.last_compression = datetime.utcnow().isoformat()
        return 0

    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render the protected core as context for LLM.

        Structure:
        1. Header indicating this is protected
        2. Original goal
        3. Current goal (if different)
        4. Constraints
        5. Success criteria with status

        Args:
            max_tokens: Ignored for TaskIntent (always renders fully)

        Returns:
            Formatted context string
        """
        if not self._initialized:
            return ""

        parts = [
            "=== PROTECTED CORE (Layer 1 - Never Compressed) ===",
            f"ORIGINAL GOAL: {self.original_goal}",
        ]

        # Add current goal if it has evolved
        if self.goal_updates:
            latest = self.goal_updates[-1]
            parts.append(f"CURRENT GOAL: {latest.new_goal}")
            parts.append(f"  (Updated: {latest.rationale})")

        # Add constraints
        if self.constraints:
            parts.append("\nCONSTRAINTS:")
            for i, c in enumerate(self.constraints, 1):
                parts.append(f"  {i}. {c}")

        # Add success criteria
        if self.success_criteria:
            parts.append("\nSUCCESS CRITERIA:")
            for sc in self.success_criteria:
                status = "[MET]" if sc.is_met else "[PENDING]"
                parts.append(f"  {status} {sc.description}")

        return "\n".join(parts)

    def query(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Return task intent information.

        TaskIntent is always fully relevant, so this returns
        all task intent data regardless of query.

        Args:
            query: Query string (ignored for TaskIntent)
            k: Max items (ignored)

        Returns:
            List containing the full task intent context
        """
        return [self.get_salience_context()]

    def reset(self) -> None:
        """Reset the layer to initial state."""
        super().reset()
        self.original_goal = None
        self.constraints = []
        self.success_criteria = []
        self.goal_updates = []
        self._initialized = False
        self._created_at = None

    def _update_token_count(self) -> None:
        """Update token count based on current content."""
        rendered = self.render()
        self._stats.current_tokens = self._count_tokens(rendered)
        self._stats.item_count = (
            1 +  # goal
            len(self.constraints) +
            len(self.success_criteria) +
            len(self.goal_updates)
        )
        self._update_stats()

    @property
    def is_initialized(self) -> bool:
        """Check if TaskIntent has been initialized."""
        return self._initialized

    @property
    def constraint_count(self) -> int:
        """Get number of constraints."""
        return len(self.constraints)

    @property
    def all_criteria_met(self) -> bool:
        """Check if all success criteria are met."""
        if not self.success_criteria:
            return False
        return all(sc.is_met for sc in self.success_criteria)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "original_goal": self.original_goal,
            "current_goal": self.get_current_goal(),
            "constraints": self.constraints,
            "success_criteria": [sc.to_dict() for sc in self.success_criteria],
            "goal_updates": [gu.to_dict() for gu in self.goal_updates],
            "created_at": self._created_at,
            "stats": self._stats.to_dict(),
        }
