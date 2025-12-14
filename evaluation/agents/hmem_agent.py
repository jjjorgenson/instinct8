"""
H-MEM Agent Adapter

This module implements the H-MEM (Hierarchical Memory) agent for the
unified evaluation framework. It provides a Python port of the Rust
H-MEM implementation with 4-layer hierarchical memory management.

Architecture:
    Layer 1: TaskIntent (10%) - Protected core, never compressed
    Layer 2: WorkStream (15%) - Current work domain
    Layer 3: Milestone (25%) - Completed work summaries
    Layer 4: Episode (50%) - Individual actions, offboarded first
"""

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .base import AgentConfig, BaseAgent


class MemoryLayer(Enum):
    """Memory layer types with offboard priority."""
    TASK_INTENT = 0  # Never offboarded
    WORK_STREAM = 1
    MILESTONE = 2
    EPISODE = 3  # Offboarded first


class NodeStatus(Enum):
    """Status of a memory node."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"


@dataclass
class TokenBudget:
    """Token budget for a memory item."""
    content_tokens: int
    metadata_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.content_tokens + self.metadata_tokens


@dataclass
class TaskIntent:
    """Layer 1: Protected core - never compressed."""
    id: str
    session_id: str
    original_goal: str
    constraints: List[str]
    success_criteria: List[str]
    created_at: str
    token_budget: TokenBudget
    goal_updates: List[Dict[str, Any]] = field(default_factory=list)

    def render_protected_core(self) -> str:
        """Render as protected context prefix."""
        parts = [
            "=== PROTECTED CORE (Never Compressed) ===",
            f"GOAL: {self.original_goal}",
        ]
        if self.constraints:
            parts.append("CONSTRAINTS:")
            for c in self.constraints:
                parts.append(f"  - {c}")
        if self.success_criteria:
            parts.append("SUCCESS CRITERIA:")
            for s in self.success_criteria:
                parts.append(f"  - {s}")
        return "\n".join(parts)


@dataclass
class WorkStream:
    """Layer 2: Current work domain."""
    id: str
    task_intent_id: str
    name: str
    description: str
    status: NodeStatus
    last_activity: str
    created_at: str
    token_budget: TokenBudget
    progress_notes: List[str] = field(default_factory=list)

    def render_summary(self) -> str:
        return f"[{self.name}] {self.status.value}: {self.description}"

    def is_inactive(self, threshold_minutes: int) -> bool:
        last = datetime.fromisoformat(self.last_activity.replace("Z", "+00:00"))
        return datetime.now(last.tzinfo) - last > timedelta(minutes=threshold_minutes)


@dataclass
class Milestone:
    """Layer 3: Completed work summaries."""
    id: str
    work_stream_id: str
    summary: str
    key_decisions: List[str]
    affected_files: List[str]
    importance_score: float
    recency_score: float
    created_at: str
    token_budget: TokenBudget
    is_archived: bool = False
    archived_at: Optional[str] = None
    embedding: Optional[List[float]] = None

    def render_summary(self) -> str:
        files_str = ", ".join(self.affected_files[:3]) if self.affected_files else "none"
        return f"[Milestone] {self.summary} (files: {files_str})"

    def archive(self):
        self.is_archived = True
        self.archived_at = datetime.utcnow().isoformat()

    def unarchive(self):
        self.is_archived = False
        self.archived_at = None


@dataclass
class Episode:
    """Layer 4: Individual actions."""
    id: str
    work_stream_id: str
    milestone_id: Optional[str]
    turn_index: int
    episode_type: str  # "user_message", "assistant_response", "tool_call"
    content: str
    importance_score: float
    created_at: str
    token_budget: TokenBudget
    is_compacted: bool = False
    embedding: Optional[List[float]] = None

    def render_summary(self) -> str:
        preview = self.content[:100] + "..." if len(self.content) > 100 else self.content
        return f"[{self.episode_type}] {preview}"

    def is_stale(self, threshold_minutes: int) -> bool:
        created = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        return datetime.now(created.tzinfo) - created > timedelta(minutes=threshold_minutes)


@dataclass
class LayerTokenBudgets:
    """Token budget allocation per layer."""
    task_intent: float = 0.10
    work_streams: float = 0.15
    milestones: float = 0.25
    episodes: float = 0.50

    def get_budget(self, layer: MemoryLayer, context_window: int) -> int:
        percentages = {
            MemoryLayer.TASK_INTENT: self.task_intent,
            MemoryLayer.WORK_STREAM: self.work_streams,
            MemoryLayer.MILESTONE: self.milestones,
            MemoryLayer.EPISODE: self.episodes,
        }
        return int(context_window * percentages[layer])


@dataclass
class LayerUsage:
    """Current token usage per layer."""
    task_intent: int = 0
    work_streams: int = 0
    milestones: int = 0
    episodes: int = 0

    def total(self) -> int:
        return self.task_intent + self.work_streams + self.milestones + self.episodes


@dataclass
class OffboardConfig:
    """Configuration for offboarding."""
    token_threshold_percent: float = 0.80
    decay_window_minutes: int = 30
    target_after_offboard_percent: float = 0.70
    auto_archive_milestones: bool = True


class HMemAgent(BaseAgent):
    """
    H-MEM agent implementing 4-layer hierarchical memory.

    This agent provides:
    - Protected task intent that never gets compressed
    - Hierarchical organization of work streams, milestones, and episodes
    - Token budget management across layers (10%, 15%, 25%, 50%)
    - Hybrid offboarding triggers (token threshold, time decay, milestone completion)
    - RAPTOR-style semantic retrieval (simulated with keyword matching for eval)
    """

    def __init__(
        self,
        config: AgentConfig,
        context_window: int = 100000,
        offboard_config: Optional[OffboardConfig] = None,
    ):
        """
        Initialize the H-MEM agent.

        Args:
            config: Agent configuration
            context_window: Total context window size in tokens
            offboard_config: Offboarding configuration
        """
        self._config = config
        self._context_window = context_window
        self._offboard_config = offboard_config or OffboardConfig()
        self._budgets = LayerTokenBudgets()

        # Memory layers
        self._task_intent: Optional[TaskIntent] = None
        self._work_streams: Dict[str, WorkStream] = {}
        self._milestones: Dict[str, Milestone] = {}
        self._episodes: Dict[str, Episode] = {}

        # Current state
        self._current_work_stream_id: Optional[str] = None
        self._current_milestone_id: Optional[str] = None
        self._turn_count = 0
        self._compression_count = 0
        self._session_id = str(uuid.uuid4())

        # Usage tracking
        self._usage = LayerUsage()

    @property
    def name(self) -> str:
        return "HMemAgent(4-layer-hierarchical)"

    def initialize_goal(self, goal: str, constraints: List[str]) -> None:
        """Initialize the task intent (protected core)."""
        token_count = self._estimate_tokens(goal) + sum(
            self._estimate_tokens(c) for c in constraints
        )

        self._task_intent = TaskIntent(
            id=str(uuid.uuid4()),
            session_id=self._session_id,
            original_goal=goal,
            constraints=constraints,
            success_criteria=[],
            created_at=datetime.utcnow().isoformat(),
            token_budget=TokenBudget(token_count, 50),
        )
        self._usage.task_intent = self._task_intent.token_budget.total_tokens

        # Create default work stream
        self._create_work_stream("main", f"Main work stream for: {goal[:50]}...")

    def ingest_turn(self, turn: Dict[str, Any]) -> None:
        """Ingest a conversation turn as an episode."""
        self._turn_count += 1

        # Extract content and type
        content = turn.get("content", turn.get("text", ""))
        role = turn.get("role", turn.get("speaker", "unknown"))

        if role in ["user", "human"]:
            episode_type = "user_message"
        elif role in ["assistant", "ai"]:
            episode_type = "assistant_response"
        else:
            episode_type = "system"

        # Create episode
        episode = self._create_episode(content, episode_type)

        # Check offboard triggers
        self._check_and_offboard()

    def answer_question(
        self,
        question: str,
        category: Optional[int] = None,
        reference_answer: Optional[str] = None,
    ) -> str:
        """
        Answer a question using hierarchical memory retrieval.

        Uses RAPTOR-style combined relevance scoring:
        - 50% semantic similarity
        - 30% recency
        - 20% importance
        """
        # Build context from all layers
        context = self._build_context_for_query(question)

        # For evaluation, return the rendered context
        # In production, this would call an LLM
        if "goal" in question.lower() or "task" in question.lower():
            if self._task_intent:
                return f"The goal is: {self._task_intent.original_goal}"
            return "No goal has been set."

        if "constraint" in question.lower():
            if self._task_intent and self._task_intent.constraints:
                return "Constraints: " + "; ".join(self._task_intent.constraints)
            return "No constraints specified."

        # Default: return context summary
        return context

    def get_context_size(self) -> int:
        """Get total tokens across all layers."""
        return self._usage.total()

    def compress(self, trigger_point: Optional[int] = None) -> None:
        """
        Trigger compression/offboarding.

        Follows H-MEM's priority order:
        1. Episodes (oldest first)
        2. Milestones (oldest first)
        3. Inactive work streams
        NEVER: Task Intent
        """
        self._compression_count += 1

        target_tokens = int(
            self._context_window * self._offboard_config.target_after_offboard_percent
        )
        tokens_to_free = max(0, self._usage.total() - target_tokens)

        if tokens_to_free <= 0:
            return

        tokens_freed = 0

        # Priority 1: Compact oldest episodes
        episodes_by_age = sorted(
            [e for e in self._episodes.values() if not e.is_compacted],
            key=lambda e: e.created_at,
        )
        for episode in episodes_by_age:
            if tokens_freed >= tokens_to_free:
                break
            episode.is_compacted = True
            tokens_freed += episode.token_budget.total_tokens

        # Priority 2: Archive old milestones
        if tokens_freed < tokens_to_free:
            milestones_by_age = sorted(
                [m for m in self._milestones.values() if not m.is_archived],
                key=lambda m: m.created_at,
            )
            for milestone in milestones_by_age:
                if tokens_freed >= tokens_to_free:
                    break
                milestone.archive()
                tokens_freed += milestone.token_budget.total_tokens

        # Recalculate usage
        self._recalculate_usage()

        print(
            f"[HMemAgent] Compressed: freed {tokens_freed} tokens "
            f"(compression #{self._compression_count})"
        )

    def reset(self) -> None:
        """Reset agent state for new evaluation."""
        self._task_intent = None
        self._work_streams = {}
        self._milestones = {}
        self._episodes = {}
        self._current_work_stream_id = None
        self._current_milestone_id = None
        self._turn_count = 0
        self._compression_count = 0
        self._session_id = str(uuid.uuid4())
        self._usage = LayerUsage()

    # ========== Internal Methods ==========

    def _create_work_stream(self, name: str, description: str) -> WorkStream:
        """Create a new work stream."""
        ws_id = str(uuid.uuid4())
        token_count = self._estimate_tokens(name + description)

        ws = WorkStream(
            id=ws_id,
            task_intent_id=self._task_intent.id if self._task_intent else "",
            name=name,
            description=description,
            status=NodeStatus.IN_PROGRESS,
            last_activity=datetime.utcnow().isoformat(),
            created_at=datetime.utcnow().isoformat(),
            token_budget=TokenBudget(token_count, 30),
        )
        self._work_streams[ws_id] = ws
        self._current_work_stream_id = ws_id
        self._usage.work_streams += ws.token_budget.total_tokens
        return ws

    def _create_milestone(self, summary: str, key_decisions: List[str]) -> Milestone:
        """Create a new milestone."""
        ms_id = str(uuid.uuid4())
        token_count = self._estimate_tokens(summary)

        ms = Milestone(
            id=ms_id,
            work_stream_id=self._current_work_stream_id or "",
            summary=summary,
            key_decisions=key_decisions,
            affected_files=[],
            importance_score=0.5,
            recency_score=1.0,
            created_at=datetime.utcnow().isoformat(),
            token_budget=TokenBudget(token_count, 40),
        )
        self._milestones[ms_id] = ms
        self._current_milestone_id = ms_id
        self._usage.milestones += ms.token_budget.total_tokens
        return ms

    def _create_episode(self, content: str, episode_type: str) -> Episode:
        """Create a new episode."""
        ep_id = str(uuid.uuid4())
        token_count = self._estimate_tokens(content)

        # Auto-create milestone if none exists and we have enough episodes
        if self._current_milestone_id is None:
            orphan_count = sum(
                1 for e in self._episodes.values() if e.milestone_id is None
            )
            if orphan_count >= 5:
                self._promote_episodes_to_milestone()

        ep = Episode(
            id=ep_id,
            work_stream_id=self._current_work_stream_id or "",
            milestone_id=self._current_milestone_id,
            turn_index=self._turn_count,
            episode_type=episode_type,
            content=content,
            importance_score=0.3,
            created_at=datetime.utcnow().isoformat(),
            token_budget=TokenBudget(token_count, 20),
        )
        self._episodes[ep_id] = ep
        self._usage.episodes += ep.token_budget.total_tokens
        return ep

    def _promote_episodes_to_milestone(self) -> None:
        """Promote orphan episodes to a new milestone."""
        orphan_episodes = [e for e in self._episodes.values() if e.milestone_id is None]
        if not orphan_episodes:
            return

        # Create summary from episode content
        summary_parts = []
        for ep in orphan_episodes[:5]:
            summary_parts.append(ep.content[:50])
        summary = "Milestone: " + " | ".join(summary_parts)[:200]

        milestone = self._create_milestone(summary, [])

        # Assign episodes to milestone
        for ep in orphan_episodes:
            ep.milestone_id = milestone.id

    def _check_and_offboard(self) -> None:
        """Check offboard triggers and compress if needed."""
        current_tokens = self._usage.total()
        threshold = int(
            self._context_window * self._offboard_config.token_threshold_percent
        )

        if current_tokens > threshold:
            self.compress()

    def _build_context_for_query(self, query: str) -> str:
        """Build context using hierarchical retrieval."""
        parts = []

        # Layer 1: Task Intent (always included)
        if self._task_intent:
            parts.append(self._task_intent.render_protected_core())

        # Layer 2: Active work streams
        active_streams = [
            ws for ws in self._work_streams.values() if ws.status == NodeStatus.IN_PROGRESS
        ]
        if active_streams:
            parts.append("\n--- Active Work Streams ---")
            for ws in active_streams:
                parts.append(ws.render_summary())

        # Layer 3: Relevant milestones (by combined score)
        relevant_milestones = self._get_relevant_milestones(query, limit=5)
        if relevant_milestones:
            parts.append("\n--- Relevant Milestones ---")
            for ms, score in relevant_milestones:
                parts.append(f"[score={score:.2f}] {ms.render_summary()}")

        # Layer 4: Recent non-compacted episodes
        recent_episodes = [
            e for e in self._episodes.values() if not e.is_compacted
        ]
        recent_episodes.sort(key=lambda e: e.created_at, reverse=True)
        if recent_episodes:
            parts.append("\n--- Recent Actions ---")
            for ep in recent_episodes[:10]:
                parts.append(f"- {ep.render_summary()}")

        return "\n".join(parts)

    def _get_relevant_milestones(
        self, query: str, limit: int = 5
    ) -> List[Tuple[Milestone, float]]:
        """
        Get milestones by combined relevance score (RAPTOR-style).

        Combined score = semantic*0.5 + recency*0.3 + importance*0.2
        """
        if not self._milestones:
            return []

        scored = []
        for ms in self._milestones.values():
            if ms.is_archived:
                continue

            # Keyword-based semantic similarity (fallback for eval)
            semantic_score = self._keyword_similarity(query, ms.summary)

            # Combined score
            combined = (
                semantic_score * 0.5 + ms.recency_score * 0.3 + ms.importance_score * 0.2
            )
            scored.append((ms, combined))

        # Sort by combined score
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def _keyword_similarity(self, query: str, text: str) -> float:
        """Simple keyword overlap similarity."""
        query_terms = set(query.lower().split())
        text_terms = set(text.lower().split())

        if not query_terms:
            return 0.0

        overlap = len(query_terms & text_terms)
        return overlap / len(query_terms)

    def _recalculate_usage(self) -> None:
        """Recalculate token usage across all layers."""
        self._usage = LayerUsage()

        if self._task_intent:
            self._usage.task_intent = self._task_intent.token_budget.total_tokens

        for ws in self._work_streams.values():
            self._usage.work_streams += ws.token_budget.total_tokens

        for ms in self._milestones.values():
            if not ms.is_archived:
                self._usage.milestones += ms.token_budget.total_tokens

        for ep in self._episodes.values():
            if not ep.is_compacted:
                self._usage.episodes += ep.token_budget.total_tokens

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (approx 4 chars per token)."""
        return len(text) // 4 + 1

    # ========== Properties for introspection ==========

    @property
    def task_intent(self) -> Optional[TaskIntent]:
        return self._task_intent

    @property
    def work_streams(self) -> Dict[str, WorkStream]:
        return self._work_streams

    @property
    def milestones(self) -> Dict[str, Milestone]:
        return self._milestones

    @property
    def episodes(self) -> Dict[str, Episode]:
        return self._episodes

    @property
    def layer_usage(self) -> LayerUsage:
        return self._usage


def create_hmem_agent(
    context_window: int = 100000,
    **kwargs,
) -> HMemAgent:
    """
    Create an HMemAgent with default configuration.

    Args:
        context_window: Total context window size
        **kwargs: Additional configuration

    Returns:
        Configured HMemAgent
    """
    config = AgentConfig()
    return HMemAgent(config=config, context_window=context_window)
