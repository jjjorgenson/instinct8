"""
SalienceCore Layer (L2) - Agent-as-Judge Extracted Information for SFHM v2.

This is the heart of SFHM - it stores information extracted by the Agent-as-Judge
that answers the key question: "Would removing this prevent task completion?"

Budget: 25% of context window
Compression: Remove lowest-priority items

Target metrics:
- Episode Recall: ≥90% (Strategy G achieved 93.8%)
- Category Recall: ≥80% (Strategy G achieved 86.4%)

Based on Strategy G's selective salience approach with:
- GPT-4o salience extraction
- Semantic deduplication using sentence-transformers
- Category-based prioritization (constraints > decisions > facts)
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import logging

import numpy as np

from .base import LayerBase, LayerType
from ..compression.budget import TokenCounter

if TYPE_CHECKING:
    from ..salience.judge import SalienceJudge, ExtractionResult

logger = logging.getLogger(__name__)

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    logger.warning("sentence-transformers not available, using keyword deduplication")


class SalienceCategory(Enum):
    """
    Categories for prioritizing salient items.

    Priority order (highest to lowest):
    1. CONSTRAINT - Must/must not requirements
    2. DECISION - Key decisions with rationale
    3. FACT - Critical facts/requirements
    4. TOOL_OUTPUT - Important tool results
    """
    CONSTRAINT = 1
    DECISION = 2
    FACT = 3
    TOOL_OUTPUT = 4

    @property
    def priority(self) -> int:
        """Priority value (1=highest, 4=lowest)."""
        return self.value

    @classmethod
    def from_string(cls, s: str) -> 'SalienceCategory':
        """Convert string to category."""
        mapping = {
            "constraint": cls.CONSTRAINT,
            "decision": cls.DECISION,
            "fact": cls.FACT,
            "tool_output": cls.TOOL_OUTPUT,
        }
        return mapping.get(s.lower(), cls.FACT)


@dataclass
class SalientItem:
    """
    A single salient piece of information.

    Stores verbatim quotes from the conversation that were identified
    as goal-critical by the Agent-as-Judge.
    """
    id: str
    content: str  # Verbatim quote
    category: SalienceCategory
    salience_score: float  # 0-1 from Agent-as-Judge
    source_turn: int  # Which turn it came from
    reasoning: str  # Why this is goal-critical
    created_at: str
    embedding: Optional[List[float]] = None

    @property
    def priority_score(self) -> float:
        """
        Combined priority score for compression decisions.

        Higher score = higher priority = less likely to be compressed.
        Formula: 30% category weight + 70% salience score
        """
        # Category weight: 1=1.0, 2=0.75, 3=0.5, 4=0.25
        category_weight = (5 - self.category.priority) / 4
        return (category_weight * 0.3) + (self.salience_score * 0.7)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category.name,
            "salience_score": self.salience_score,
            "source_turn": self.source_turn,
            "reasoning": self.reasoning,
            "created_at": self.created_at,
            "priority_score": self.priority_score,
        }


class SalienceCoreLayer(LayerBase):
    """
    Layer 2: Agent-as-Judge extracted salient information.

    This is the core of SFHM - it stores information that answers:
    "Would removing this information prevent completing the task?"

    Features:
    - GPT-4o salience extraction via SalienceJudge
    - Semantic deduplication using sentence-transformers (all-MiniLM-L6-v2)
    - Category-based prioritization (constraints > decisions > facts)
    - Cumulative salience set that grows across compressions

    Compression strategy:
    - Remove lowest priority_score items first
    - Never remove items with score > 0.9
    - Constraints are removed last
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    DEFAULT_SIMILARITY_THRESHOLD = 0.85

    def __init__(
        self,
        context_window: int,
        token_counter: TokenCounter,
        salience_judge: Optional['SalienceJudge'] = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        embedding_model: Optional[str] = None,
    ):
        """
        Initialize the SalienceCore layer.

        Args:
            context_window: Total context window size
            token_counter: Token counting utility
            salience_judge: Optional SalienceJudge for extraction
            similarity_threshold: Cosine similarity threshold for deduplication
            embedding_model: Sentence transformer model name
        """
        super().__init__(LayerType.SALIENCE_CORE, context_window, token_counter)

        self.salience_judge = salience_judge
        self.similarity_threshold = similarity_threshold

        # Storage
        self.items: Dict[str, SalientItem] = {}
        self._embeddings_cache: Dict[str, np.ndarray] = {}

        # Initialize embedding model if available
        self._embedding_model = None
        if EMBEDDINGS_AVAILABLE:
            model_name = embedding_model or self.DEFAULT_MODEL
            try:
                self._embedding_model = SentenceTransformer(model_name)
                logger.debug(f"Initialized embedding model: {model_name}")
            except Exception as e:
                logger.warning(f"Failed to load embedding model: {e}")

    def add(self, item: SalientItem) -> bool:
        """
        Add a salient item after deduplication check.

        Args:
            item: SalientItem to add

        Returns:
            True if added, False if rejected (duplicate)
        """
        # Check for semantic duplicates
        if self._is_duplicate(item.content):
            logger.debug(f"Rejected duplicate: {item.content[:50]}...")
            return False

        # Generate embedding if model available
        if self._embedding_model is not None and item.embedding is None:
            try:
                embedding = self._embedding_model.encode(
                    [item.content], show_progress_bar=False
                )[0]
                item.embedding = embedding.tolist()
                self._embeddings_cache[item.id] = embedding
            except Exception as e:
                logger.warning(f"Failed to generate embedding: {e}")

        self.items[item.id] = item
        self._update_token_count()
        return True

    def add_from_extraction(self, result: 'ExtractionResult') -> bool:
        """
        Add a salient item from an extraction result.

        Args:
            result: ExtractionResult from SalienceJudge

        Returns:
            True if added, False if rejected
        """
        item = SalientItem(
            id=self._generate_id(),
            content=result.content,
            category=SalienceCategory.from_string(result.category),
            salience_score=result.score,
            source_turn=result.source_turn,
            reasoning=result.reasoning,
            created_at=datetime.utcnow().isoformat(),
        )
        return self.add(item)

    def extract_from_context(
        self,
        context: List[Dict[str, Any]],
        goal: str,
        constraints: List[str],
    ) -> List[SalientItem]:
        """
        Extract salient items from conversation context.

        Uses the SalienceJudge to identify goal-critical information.

        Args:
            context: List of conversation turns
            goal: Current goal statement
            constraints: List of constraints

        Returns:
            List of newly added salient items
        """
        if self.salience_judge is None:
            logger.warning("No SalienceJudge configured, skipping extraction")
            return []

        # Extract salient items
        results = self.salience_judge.extract(context, goal, constraints)

        # Add each result
        new_items = []
        for result in results:
            if self.add_from_extraction(result):
                new_items.append(self.items[list(self.items.keys())[-1]])

        logger.info(f"Extracted {len(new_items)} new salient items from {len(context)} turns")
        return new_items

    def compress(self, target_tokens: int) -> int:
        """
        Compress by removing lowest-priority items.

        Priority order for removal (first removed → last):
        1. Lowest salience_score TOOL_OUTPUT
        2. Lowest salience_score FACT
        3. Lowest salience_score DECISION
        4. Lowest salience_score CONSTRAINT

        Items with salience_score > 0.9 are protected.

        Args:
            target_tokens: Target token count after compression

        Returns:
            Number of tokens freed
        """
        if self._stats.current_tokens <= target_tokens:
            return 0

        tokens_to_free = self._stats.current_tokens - target_tokens
        tokens_freed = 0

        # Sort by priority (ascending = lowest priority first for removal)
        sorted_items = sorted(
            self.items.values(),
            key=lambda x: x.priority_score
        )

        items_to_remove = []
        for item in sorted_items:
            if tokens_freed >= tokens_to_free:
                break

            # Protect high-salience items
            if item.salience_score > 0.9:
                continue

            item_tokens = self._count_tokens(item.content)
            items_to_remove.append(item.id)
            tokens_freed += item_tokens

        # Remove items
        for item_id in items_to_remove:
            del self.items[item_id]
            if item_id in self._embeddings_cache:
                del self._embeddings_cache[item_id]

        self._update_token_count()
        self._stats.last_compression = datetime.utcnow().isoformat()

        logger.info(f"Compressed SalienceCore: removed {len(items_to_remove)} items, freed {tokens_freed} tokens")
        return tokens_freed

    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render salient items grouped by category.

        Structure:
        1. Header
        2. CONSTRAINTS (if any)
        3. DECISIONS (if any)
        4. FACTS (if any)
        5. TOOL_OUTPUTS (if any)

        Within each category, items are sorted by salience score (highest first).

        Args:
            max_tokens: Optional limit on output tokens

        Returns:
            Formatted context string
        """
        if not self.items:
            return ""

        parts = ["=== SALIENT INFORMATION (Layer 2) ==="]

        # Group by category
        by_category: Dict[SalienceCategory, List[SalientItem]] = {}
        for item in self.items.values():
            by_category.setdefault(item.category, []).append(item)

        # Render in priority order
        for category in sorted(by_category.keys(), key=lambda c: c.priority):
            category_items = sorted(
                by_category[category],
                key=lambda x: x.salience_score,
                reverse=True
            )

            parts.append(f"\n[{category.name}]")
            for item in category_items:
                score_indicator = "**" if item.salience_score > 0.8 else "*" if item.salience_score > 0.6 else ""
                parts.append(f"  {score_indicator}- {item.content}")

        rendered = "\n".join(parts)

        # Truncate if max_tokens specified
        if max_tokens is not None:
            current_tokens = self._count_tokens(rendered)
            if current_tokens > max_tokens:
                # Simple truncation - in production would be smarter
                ratio = max_tokens / current_tokens
                rendered = rendered[:int(len(rendered) * ratio)]

        return rendered

    def query(self, query: str, k: int = 5) -> List[SalientItem]:
        """
        Retrieve most relevant salient items.

        Uses semantic similarity if embeddings available,
        otherwise falls back to keyword matching.

        Args:
            query: Query string
            k: Maximum items to return

        Returns:
            List of relevant SalientItems
        """
        if not self.items:
            return []

        # Use semantic search if available
        if self._embedding_model is not None and self._embeddings_cache:
            return self._semantic_query(query, k)

        # Fallback to keyword matching
        return self._keyword_query(query, k)

    def _is_duplicate(self, content: str) -> bool:
        """
        Check if content is semantically similar to existing items.

        Uses cosine similarity with threshold (default 0.85).

        Args:
            content: Content to check

        Returns:
            True if duplicate found
        """
        if not self._embeddings_cache:
            return False

        if self._embedding_model is None:
            # Fallback: exact string matching
            return any(
                item.content.lower() == content.lower()
                for item in self.items.values()
            )

        try:
            content_embedding = self._embedding_model.encode(
                [content], show_progress_bar=False
            )[0]

            for existing_embedding in self._embeddings_cache.values():
                similarity = self._cosine_similarity(content_embedding, existing_embedding)
                if similarity > self.similarity_threshold:
                    return True

            return False

        except Exception as e:
            logger.warning(f"Deduplication check failed: {e}")
            return False

    def _semantic_query(self, query: str, k: int) -> List[SalientItem]:
        """Query using semantic similarity."""
        try:
            query_embedding = self._embedding_model.encode(
                [query], show_progress_bar=False
            )[0]

            scored = []
            for item_id, embedding in self._embeddings_cache.items():
                similarity = self._cosine_similarity(query_embedding, embedding)
                scored.append((similarity, self.items[item_id]))

            scored.sort(reverse=True)
            return [item for _, item in scored[:k]]

        except Exception as e:
            logger.warning(f"Semantic query failed: {e}")
            return self._keyword_query(query, k)

    def _keyword_query(self, query: str, k: int) -> List[SalientItem]:
        """Query using keyword matching."""
        query_terms = set(query.lower().split())

        scored = []
        for item in self.items.values():
            content_terms = set(item.content.lower().split())
            overlap = len(query_terms & content_terms)
            if overlap > 0:
                scored.append((overlap, item))

        scored.sort(reverse=True)
        return [item for _, item in scored[:k]]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _update_token_count(self) -> None:
        """Update token count based on current items."""
        total_tokens = 0
        for item in self.items.values():
            total_tokens += self._count_tokens(item.content)

        self._stats.current_tokens = total_tokens
        self._stats.item_count = len(self.items)
        self._update_stats()

    def get_by_category(self, category: SalienceCategory) -> List[SalientItem]:
        """Get all items in a specific category."""
        return [
            item for item in self.items.values()
            if item.category == category
        ]

    def get_high_salience(self, threshold: float = 0.8) -> List[SalientItem]:
        """Get items above a salience threshold."""
        return [
            item for item in self.items.values()
            if item.salience_score >= threshold
        ]

    def reset(self) -> None:
        """Reset the layer."""
        super().reset()
        self.items = {}
        self._embeddings_cache = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "items": [item.to_dict() for item in self.items.values()],
            "stats": self._stats.to_dict(),
            "similarity_threshold": self.similarity_threshold,
        }
