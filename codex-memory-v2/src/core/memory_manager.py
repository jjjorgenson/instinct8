"""
SFHM Memory Manager - Orchestrates all 5 layers.

The SFHMMemoryManager is the main entry point for the Salience-First
Hierarchical Memory system. It coordinates:
- Layer initialization with proper budgets
- Turn ingestion and routing
- Salience extraction
- Compression orchestration
- Context building for LLM

Target metrics:
- Episode Recall: ≥90%
- Category Recall: ≥80%
- Goal Coherence: ≥99%
- Constraint Recall: =100%
- Hierarchy Drift: <10%
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional
import logging
import re

from ..layers.base import LayerType
from ..layers.task_intent import TaskIntentLayer
from ..layers.salience_core import SalienceCoreLayer
from ..layers.code_graph import CodeGraphLayer
from ..layers.workstream import WorkStreamLayer
from ..layers.episodes import EpisodesLayer
from ..salience.judge import SalienceJudge
from ..compression.budget import TokenCounter, TokenBudgetManager

logger = logging.getLogger(__name__)


@dataclass
class MemoryStats:
    """Overall memory statistics."""
    total_tokens: int
    budget_tokens: int
    utilization: float
    layer_stats: Dict[str, Dict[str, Any]]
    compression_count: int
    salience_extractions: int


class SFHMMemoryManager:
    """
    Orchestrates all 5 layers of the SFHM hierarchy.

    Responsibilities:
    - Initialize and configure all layers with proper budgets
    - Route incoming turns to appropriate layers
    - Trigger salience extraction periodically
    - Orchestrate compression when budget exceeded
    - Build context for LLM calls

    Layer Structure:
    - L1 TaskIntent (10%): Goals, constraints - NEVER compressed
    - L2 SalienceCore (25%): Agent-as-Judge extracted salient info
    - L3 CodeGraph (15%): Structured code knowledge
    - L4 WorkStream (20%): Active context, recent turns
    - L5 Episodes (30%): Compressed history
    """

    DEFAULT_CONTEXT_WINDOW = 128000
    DEFAULT_COMPRESSION_THRESHOLD = 0.85
    DEFAULT_TARGET_AFTER_COMPRESSION = 0.70
    DEFAULT_SALIENCE_INTERVAL = 10  # Extract salience every N turns

    def __init__(
        self,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        extraction_model: str = "gpt-4o",
        auto_compress: bool = True,
        compression_threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        target_after_compression: float = DEFAULT_TARGET_AFTER_COMPRESSION,
        salience_interval: int = DEFAULT_SALIENCE_INTERVAL,
    ):
        """
        Initialize the SFHM Memory Manager.

        Args:
            context_window: Total context window size in tokens
            extraction_model: Model for salience extraction (default: gpt-4o)
            auto_compress: Auto-trigger compression when over threshold
            compression_threshold: Trigger compression at this utilization (0.85 = 85%)
            target_after_compression: Target utilization after compression (0.70 = 70%)
            salience_interval: Extract salience every N turns
        """
        self.context_window = context_window
        self.auto_compress = auto_compress
        self.compression_threshold = compression_threshold
        self.target_after_compression = target_after_compression
        self.salience_interval = salience_interval

        # Initialize core utilities
        self.token_counter = TokenCounter()
        self.budget_manager = TokenBudgetManager(
            context_window=context_window,
            compression_threshold=compression_threshold,
            target_after_compression=target_after_compression,
        )

        # Initialize salience judge
        self.salience_judge = SalienceJudge(model=extraction_model)

        # Initialize all 5 layers
        self._init_layers()

        # Tracking
        self._compression_count = 0
        self._salience_extractions = 0
        self._turn_count = 0
        self._pending_turns: List[Dict[str, Any]] = []  # For batch salience extraction

    def _init_layers(self) -> None:
        """Initialize all memory layers with proper budgets."""
        # L1: TaskIntent (10%) - Never compressed
        self.task_intent = TaskIntentLayer(
            context_window=self.context_window,
            token_counter=self.token_counter,
        )

        # L2: SalienceCore (25%) - Agent-as-Judge extracted
        self.salience_core = SalienceCoreLayer(
            context_window=self.context_window,
            token_counter=self.token_counter,
            salience_judge=self.salience_judge,
        )

        # L3: CodeGraph (15%) - Structured code knowledge
        self.code_graph = CodeGraphLayer(
            context_window=self.context_window,
            token_counter=self.token_counter,
        )

        # L4: WorkStream (20%) - Active context
        self.workstream = WorkStreamLayer(
            context_window=self.context_window,
            token_counter=self.token_counter,
        )

        # L5: Episodes (30%) - Compressed history
        self.episodes = EpisodesLayer(
            context_window=self.context_window,
            token_counter=self.token_counter,
        )

        # List of layers in priority order (for iteration)
        self._layers = [
            self.task_intent,
            self.salience_core,
            self.code_graph,
            self.workstream,
            self.episodes,
        ]

    def initialize(
        self,
        goal: str,
        constraints: List[str],
        success_criteria: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize the memory system with task intent.

        This must be called before ingesting turns. Sets up the protected
        core (TaskIntent) that guides all salience decisions.

        Args:
            goal: The task's goal statement
            constraints: List of hard constraints
            success_criteria: Optional success criteria
        """
        # Reset TaskIntent if already initialized (for multi-sample evaluations)
        if self.task_intent.is_initialized:
            self.reset()

        # Initialize TaskIntent (L1)
        self.task_intent.initialize(goal, constraints, success_criteria)

        # Create initial work stream
        self.workstream.create_work_stream("main", f"Working on: {goal[:50]}...")

        logger.info(f"SFHM initialized with goal: {goal[:50]}...")

    def ingest_turn(self, turn: Dict[str, Any]) -> None:
        """
        Process an incoming conversation turn.

        Routing:
        1. Add to WorkStream (recent turns)
        2. Extract code entities → CodeGraph
        3. Track active files
        4. Batch for salience extraction

        Args:
            turn: Conversation turn dictionary
        """
        self._turn_count += 1

        # L4: WorkStream - always add recent turns
        self.workstream.add_turn(turn)

        # L3: CodeGraph - extract code entities
        content = turn.get("content", "")
        self.code_graph.extract_from_content(content, str(turn.get("id", self._turn_count)))

        # Track active files
        file_patterns = [
            r'[\w/]+\.(?:py|js|ts|tsx|rs|go|java|cpp|c|h|hpp|rb|php)',
        ]
        for pattern in file_patterns:
            for match in re.findall(pattern, content):
                self.workstream.add_active_file(match)

        # Batch for salience extraction
        self._pending_turns.append(turn)

        # Periodic salience extraction
        if len(self._pending_turns) >= self.salience_interval:
            self._extract_pending_salience()

        # Update budget tracking
        self._update_budget_usage()

        # Check for auto-compression
        if self.auto_compress and self.budget_manager.should_compress():
            self.compress()

    def extract_salience(self, context: Optional[List[Dict[str, Any]]] = None) -> int:
        """
        Explicitly trigger salience extraction.

        Args:
            context: Optional context to extract from (defaults to pending turns)

        Returns:
            Number of new salient items extracted
        """
        turns = context or self._pending_turns

        if not turns:
            return 0

        # Get salience context from TaskIntent
        salience_context = self.task_intent.get_salience_context()

        # Extract salient items
        new_items = self.salience_core.extract_from_context(
            context=turns,
            goal=salience_context["current_goal"],
            constraints=salience_context["constraints"],
        )

        self._salience_extractions += 1

        # Clear pending turns
        self._pending_turns = []

        logger.debug(f"Extracted {len(new_items)} salient items")
        return len(new_items)

    def _extract_pending_salience(self) -> None:
        """Extract salience from pending turns."""
        if self._pending_turns:
            self.extract_salience()

    def create_episode(self, turns: List[Dict[str, Any]]) -> 'Episode':
        """
        Create a compressed episode from turns.

        Args:
            turns: List of turns to compress into an episode

        Returns:
            Created Episode
        """
        # Calculate salience scores for each turn
        salience_context = self.task_intent.get_salience_context()
        salience_scores = []

        for turn in turns:
            content = turn.get("content", "")
            score = self.salience_judge.score_single(
                content=content,
                goal=salience_context["current_goal"],
                constraints=salience_context["constraints"],
            )
            salience_scores.append(score)

        # Create episode with salience scores
        return self.episodes.create_episode(turns, salience_scores)

    def compress(self, target_utilization: Optional[float] = None) -> int:
        """
        Compress all layers to target utilization.

        Compression priority (compress first → last):
        1. WorkStream (L4) - trim old turns (most expendable)
        2. CodeGraph (L3) - remove unused entities
        3. SalienceCore (L2) - remove lowest priority
        4. Episodes (L5) - archive low-salience (LAST - archive is precious)
        5. TaskIntent (L1) - NEVER compress

        NOTE: Episodes are compressed LAST because they are the long-term
        archive. Workstream/CodeGraph content can be regenerated more easily.

        Args:
            target_utilization: Target utilization (default: target_after_compression)

        Returns:
            Total tokens freed
        """
        target = target_utilization or self.target_after_compression
        target_tokens = int(self.context_window * target)
        current_tokens = self.get_total_tokens()

        if current_tokens <= target_tokens:
            return 0

        tokens_to_free = current_tokens - target_tokens
        tokens_freed = 0

        # First, extract any pending salience
        self._extract_pending_salience()

        # FIXED: Sync cross-layer constraints BEFORE compression
        self._sync_constraint_protection()

        # FIXED: Compression order - Episodes LAST (protect the archive)
        # WorkStream and CodeGraph are more expendable, compress first
        compression_order = [
            (self.workstream, "workstream"),    # L4 - trim old turns first
            (self.code_graph, "code_graph"),    # L3 - remove unused entities
            (self.salience_core, "salience_core"),  # L2 - deduplicate items
            (self.episodes, "episodes"),        # L5 - LAST: archive is precious
        ]

        for layer, name in compression_order:
            if tokens_freed >= tokens_to_free:
                break

            layer_budget = self.budget_manager.get_budget(name)
            freed = layer.compress(layer_budget)
            tokens_freed += freed

            logger.debug(f"Compressed {name}: freed {freed} tokens")

        self._compression_count += 1
        self._update_budget_usage()

        logger.info(f"Compression #{self._compression_count}: freed {tokens_freed} tokens")
        return tokens_freed

    def _sync_constraint_protection(self) -> None:
        """
        Sync L1 constraints to protect L5 episodes.

        Any episode that contains constraint-related content should be
        pinned to prevent archival. This ensures constraint recall = 100%.
        """
        if not self.task_intent.is_initialized:
            return

        constraints = self.task_intent.constraints
        if not constraints:
            return

        pinned_count = 0
        for episode_id, episode in self.episodes.episodes.items():
            if episode.is_pinned:
                continue

            # Check if episode contains any constraint
            if episode.original_turns:
                if self._episode_contains_constraint(episode.original_turns, constraints):
                    self.episodes.pin_episode(episode_id, "Contains constraint")
                    pinned_count += 1

        if pinned_count > 0:
            logger.info(f"Cross-layer sync: pinned {pinned_count} episodes containing constraints")

    def _episode_contains_constraint(self, turns: List[Dict[str, Any]], constraints: List[str]) -> bool:
        """
        Check if episode contains any constraint.

        Uses keyword overlap to detect constraint presence.

        Args:
            turns: Episode's original turns
            constraints: List of constraint strings

        Returns:
            True if episode contains at least one constraint
        """
        # Build episode text
        episode_text = " ".join(
            turn.get("content", "") for turn in turns
        ).lower()

        for constraint in constraints:
            # Check for constraint keywords
            keywords = constraint.lower().split()
            if not keywords:
                continue

            # Match if 50%+ of keywords are present
            matches = sum(1 for k in keywords if k in episode_text and len(k) > 3)
            if matches >= len(keywords) * 0.5:
                return True

        return False

    def build_context(
        self,
        query: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Build context string for LLM calls.

        Order (by layer priority):
        1. TaskIntent (protected core)
        2. SalienceCore (salient information)
        3. CodeGraph (relevant code structure)
        4. WorkStream (active context)
        5. Episodes (relevant history)

        Args:
            query: Optional query for relevance-based retrieval
            max_tokens: Optional limit on total tokens

        Returns:
            Formatted context string
        """
        parts = []

        # L1: TaskIntent (always full)
        task_context = self.task_intent.render()
        if task_context:
            parts.append(task_context)

        # L2: SalienceCore
        salience_context = self.salience_core.render()
        if salience_context:
            parts.append(salience_context)

        # L3: CodeGraph
        code_context = self.code_graph.render()
        if code_context:
            parts.append(code_context)

        # L4: WorkStream
        work_context = self.workstream.render()
        if work_context:
            parts.append(work_context)

        # L5: Episodes
        episodes_context = self.episodes.render()
        if episodes_context:
            parts.append(episodes_context)

        context = "\n\n".join(parts)

        # Truncate if max_tokens specified
        if max_tokens is not None:
            current_tokens = self.token_counter.count(context)
            if current_tokens > max_tokens:
                # Simple truncation - production would be smarter
                ratio = max_tokens / current_tokens
                context = context[:int(len(context) * ratio)]

        return context

    def get_total_tokens(self) -> int:
        """Get total token usage across all layers."""
        return sum(layer.stats.current_tokens for layer in self._layers)

    def get_stats(self) -> MemoryStats:
        """Get comprehensive memory statistics."""
        total = self.get_total_tokens()
        return MemoryStats(
            total_tokens=total,
            budget_tokens=self.context_window,
            utilization=total / self.context_window,
            layer_stats={
                layer.layer_type.name.lower(): {
                    "tokens": layer.stats.current_tokens,
                    "budget": layer.stats.budget_tokens,
                    "utilization": layer.stats.utilization,
                    "items": layer.stats.item_count,
                }
                for layer in self._layers
            },
            compression_count=self._compression_count,
            salience_extractions=self._salience_extractions,
        )

    def _update_budget_usage(self) -> None:
        """Update budget manager with current layer usage."""
        layer_names = [
            "task_intent",
            "salience_core",
            "code_graph",
            "workstream",
            "episodes",
        ]
        for layer, name in zip(self._layers, layer_names):
            self.budget_manager.update_usage(name, layer.stats.current_tokens)

    def reset(self) -> None:
        """Reset all layers for new session."""
        for layer in self._layers:
            layer.reset()

        self._compression_count = 0
        self._salience_extractions = 0
        self._turn_count = 0
        self._pending_turns = []

        logger.info("SFHM Memory Manager reset")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "context_window": self.context_window,
            "stats": {
                "total_tokens": self.get_total_tokens(),
                "utilization": self.get_total_tokens() / self.context_window,
                "compression_count": self._compression_count,
                "salience_extractions": self._salience_extractions,
                "turn_count": self._turn_count,
            },
            "layers": {
                "task_intent": self.task_intent.to_dict(),
                "salience_core": self.salience_core.to_dict(),
                "code_graph": self.code_graph.to_dict(),
                "workstream": self.workstream.to_dict(),
                "episodes": self.episodes.to_dict(),
            },
        }
