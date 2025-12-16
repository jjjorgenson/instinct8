"""
Episodes Layer (L5) - Compressed History for SFHM v2.

Stores compressed summaries of conversation history with salience-based retention.
Episodes are the "long-term memory" - compressed but retrievable.

Budget: 30% of context window
Compression: Archive low-salience episodes

Based on Strategy G's salience-aware compression and Strategy I's episode management.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
import logging
import re

import numpy as np

from .base import LayerBase, LayerType
from ..compression.budget import TokenCounter

if TYPE_CHECKING:
    from ..compression.adaptive import AdaptiveCompressor
    from ..salience.scorer import SalienceScorer

logger = logging.getLogger(__name__)

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False


@dataclass
class Episode:
    """
    A compressed episode from conversation history.

    Episodes represent chunks of conversation that have been
    summarized and indexed for retrieval.
    """
    id: str
    summary: str  # Compressed summary
    original_tokens: int  # How many tokens before compression
    compressed_tokens: int  # Current token count
    turn_range: Tuple[int, int]  # (start_turn, end_turn)
    key_decisions: List[str]  # Important decisions in this episode
    affected_entities: List[str]  # Code entities affected
    salience_score: float  # Average salience of content
    created_at: str
    is_archived: bool = False
    archived_at: Optional[str] = None
    embedding: Optional[List[float]] = None
    # NEW: Pinning prevents archival
    is_pinned: bool = False
    pin_reason: Optional[str] = None
    # NEW: Store original turns for cross-layer enforcement
    original_turns: Optional[List[Dict[str, Any]]] = None
    # NEW: Store per-turn salience scores
    turn_salience_scores: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "summary": self.summary,
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "turn_range": list(self.turn_range),
            "key_decisions": self.key_decisions,
            "affected_entities": self.affected_entities,
            "salience_score": self.salience_score,
            "created_at": self.created_at,
            "is_archived": self.is_archived,
            "is_pinned": self.is_pinned,
            "pin_reason": self.pin_reason,
        }


class EpisodesLayer(LayerBase):
    """
    Layer 5: Compressed history with salience-based retention.

    Episodes are:
    - Compressed summaries of conversation history
    - Retained based on salience scores
    - Archived (moved to cold storage) when budget exceeded

    This is the "long-term memory" - compressed but retrievable.

    Features:
    - Salience-based retention (high-salience episodes kept longer)
    - Semantic search for retrieval
    - Archival system for cold storage
    - Key decision extraction
    """

    DEFAULT_COMPRESSION_RATIO = 0.3  # Target 30% of original tokens
    DEFAULT_ARCHIVE_THRESHOLD = 0.3  # Archive if salience < 30%

    def __init__(
        self,
        context_window: int,
        token_counter: TokenCounter,
        compression_ratio: float = DEFAULT_COMPRESSION_RATIO,
        archive_threshold: float = DEFAULT_ARCHIVE_THRESHOLD,
    ):
        """
        Initialize the Episodes layer.

        Args:
            context_window: Total context window size
            token_counter: Token counting utility
            compression_ratio: Target compression ratio for new episodes
            archive_threshold: Salience threshold for archival
        """
        super().__init__(LayerType.EPISODES, context_window, token_counter)

        self.compression_ratio = compression_ratio
        self.archive_threshold = archive_threshold

        # Storage
        self.episodes: Dict[str, Episode] = {}
        self.archived_episodes: Dict[str, Episode] = {}  # Cold storage
        self._episode_embeddings: Dict[str, np.ndarray] = {}

        # Embedding model (lazy loaded)
        self._embedding_model = None

    def add(self, item: Episode) -> bool:
        """
        Add a new episode.

        Args:
            item: Episode to add

        Returns:
            True if added
        """
        self.episodes[item.id] = item

        # Store embedding if available
        if item.embedding is not None:
            self._episode_embeddings[item.id] = np.array(item.embedding)

        self._update_token_count()
        return True

    def create_episode(
        self,
        turns: List[Dict[str, Any]],
        salience_scores: Optional[List[float]] = None,
    ) -> Episode:
        """
        Create a new episode from conversation turns.

        Uses intelligent summarization that preserves high-salience content
        and includes decisions/entities.

        Args:
            turns: List of conversation turns
            salience_scores: Optional salience scores per turn

        Returns:
            Created Episode
        """
        if not turns:
            raise ValueError("Cannot create episode from empty turns")

        # Calculate salience - use provided scores or default
        if salience_scores and len(salience_scores) == len(turns):
            avg_salience = sum(salience_scores) / len(salience_scores)
            # Check if any turn has very high salience
            max_salience = max(salience_scores)
        else:
            avg_salience = 0.5  # Default moderate salience
            max_salience = 0.5
            salience_scores = [0.5] * len(turns)

        # Create summary (intelligent approach - preserves high-salience content)
        original_content = "\n".join(
            turn.get("content", "") for turn in turns
        )
        original_tokens = self._count_tokens(original_content)

        # Extract key decisions FIRST (used in summary)
        key_decisions = self._extract_decisions(turns)

        # Extract affected entities FIRST (used in summary)
        affected_entities = self._extract_entities(turns)

        # Intelligent extractive summary that includes decisions and entities
        summary = self._create_summary(turns, salience_scores, key_decisions, affected_entities)
        compressed_tokens = self._count_tokens(summary)

        # Create episode
        episode = Episode(
            id=f"ep_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{len(self.episodes)}",
            summary=summary,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            turn_range=(
                turns[0].get("id", 0),
                turns[-1].get("id", len(turns) - 1)
            ),
            key_decisions=key_decisions,
            affected_entities=affected_entities,
            salience_score=avg_salience,
            created_at=datetime.utcnow().isoformat(),
            # NEW: Store original turns for cross-layer enforcement
            original_turns=turns,
            # NEW: Store per-turn salience scores
            turn_salience_scores=salience_scores,
        )

        # Auto-pin if contains very high salience content
        if max_salience >= 0.9:
            episode.is_pinned = True
            episode.pin_reason = "Contains very high salience content"

        # Generate embedding for the summary
        episode.embedding = self._generate_embedding(summary)

        self.add(episode)
        logger.debug(f"Created episode {episode.id} with {compressed_tokens} tokens (from {original_tokens})")

        return episode

    def pin_episode(self, episode_id: str, reason: str) -> bool:
        """
        Pin an episode to prevent archival.

        Pinned episodes are NEVER archived, regardless of salience score
        or compression pressure.

        Args:
            episode_id: ID of episode to pin
            reason: Why the episode is being pinned

        Returns:
            True if pinned, False if episode not found
        """
        if episode_id in self.episodes:
            self.episodes[episode_id].is_pinned = True
            self.episodes[episode_id].pin_reason = reason
            logger.info(f"Pinned episode {episode_id}: {reason}")
            return True
        return False

    def unpin_episode(self, episode_id: str) -> bool:
        """
        Remove pin from an episode.

        Args:
            episode_id: ID of episode to unpin

        Returns:
            True if unpinned, False if episode not found
        """
        if episode_id in self.episodes:
            self.episodes[episode_id].is_pinned = False
            self.episodes[episode_id].pin_reason = None
            return True
        return False

    def compress(self, target_tokens: int) -> int:
        """
        Compress by archiving low-salience episodes.

        IMPORTANT: Pinned episodes are NEVER archived.

        Priority order for archival (first archived → last):
        1. NOT pinned (pinned episodes never archived)
        2. Lowest salience score
        3. Oldest episodes

        Args:
            target_tokens: Target token count after compression

        Returns:
            Number of tokens freed
        """
        if self._stats.current_tokens <= target_tokens:
            return 0

        tokens_freed = 0

        # Sort by: pinned status (unpinned first), then salience (ascending)
        sorted_episodes = sorted(
            self.episodes.values(),
            key=lambda e: (e.is_pinned, e.salience_score, e.created_at)
        )

        for episode in sorted_episodes:
            if self._stats.current_tokens - tokens_freed <= target_tokens:
                break

            # NEVER archive pinned episodes
            if episode.is_pinned:
                logger.debug(f"Skipping pinned episode {episode.id}: {episode.pin_reason}")
                continue

            # Archive if below threshold
            if episode.salience_score < self.archive_threshold:
                self._archive_episode(episode.id)
                tokens_freed += episode.compressed_tokens

        self._update_token_count()
        self._stats.last_compression = datetime.utcnow().isoformat()

        pinned_count = sum(1 for e in self.episodes.values() if e.is_pinned)
        logger.info(f"Compressed Episodes: freed {tokens_freed} tokens ({pinned_count} pinned episodes protected)")
        return tokens_freed

    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render episode summaries.

        Structure:
        1. Header
        2. Episodes sorted by recency
        3. Each episode with summary and key decisions

        Args:
            max_tokens: Optional limit on output tokens

        Returns:
            Formatted context string
        """
        if not self.episodes:
            return ""

        parts = ["=== EPISODE HISTORY (Layer 5) ==="]

        # Sort by recency
        sorted_episodes = sorted(
            self.episodes.values(),
            key=lambda e: e.created_at,
            reverse=True
        )

        for episode in sorted_episodes:
            salience_indicator = (
                "HIGH" if episode.salience_score > 0.7 else
                "MED" if episode.salience_score > 0.4 else
                "LOW"
            )
            pin_indicator = " [PINNED]" if episode.is_pinned else ""

            parts.append(f"\n[Episode {episode.id}] (salience: {salience_indicator}){pin_indicator}")
            parts.append(f"  Turns {episode.turn_range[0]}-{episode.turn_range[1]}")

            # FIXED: Don't truncate summary - the intelligent summary is valuable
            # Let the summary be rendered in full (token budget handles limits)
            parts.append(f"  {episode.summary}")

            # Only add decisions if not already in summary
            if episode.key_decisions and "DECISIONS:" not in episode.summary:
                parts.append("  Key Decisions:")
                for d in episode.key_decisions[:3]:
                    parts.append(f"    - {d}")

        return "\n".join(parts)

    def query(self, query: str, k: int = 5, include_archived: bool = True) -> List[Episode]:
        """
        Query episodes using semantic search, including archived episodes.

        If a highly relevant archived episode is found, it will be
        automatically unarchived (restored to active status).

        Falls back to keyword matching if embeddings unavailable.

        Args:
            query: Query string
            k: Maximum episodes to return
            include_archived: Whether to search archived episodes (default True)

        Returns:
            List of relevant episodes (may include just-unarchived episodes)
        """
        all_results = []

        # Search active episodes
        if self.episodes:
            if self._episode_embeddings and self._get_embedding_model() is not None:
                active_results = self._semantic_query(query, k, list(self.episodes.values()))
            else:
                active_results = self._keyword_query(query, k, list(self.episodes.values()))
            all_results.extend(active_results)

        # Search archived episodes if requested
        if include_archived and self.archived_episodes:
            archived_results = self._search_archived(query, k)

            # Auto-unarchive highly relevant results
            for episode, score in archived_results:
                if score > 0.75:  # High relevance threshold
                    if self._unarchive_episode(episode.id):
                        logger.info(f"Auto-unarchived episode {episode.id} (relevance: {score:.2f})")
                all_results.append(episode)

        # Sort by salience and return top k
        all_results.sort(key=lambda e: e.salience_score, reverse=True)
        return all_results[:k]

    def _search_archived(self, query: str, k: int) -> List[Tuple[Episode, float]]:
        """
        Search archived episodes and return with relevance scores.

        Args:
            query: Query string
            k: Maximum results

        Returns:
            List of (episode, relevance_score) tuples
        """
        if not self.archived_episodes:
            return []

        model = self._get_embedding_model()
        if model is None:
            # Keyword fallback for archived
            return self._keyword_search_archived(query, k)

        try:
            query_embedding = model.encode([query], show_progress_bar=False)[0]

            scored = []
            for episode in self.archived_episodes.values():
                if episode.embedding:
                    similarity = self._cosine_similarity(
                        query_embedding, np.array(episode.embedding)
                    )
                    scored.append((episode, similarity))

            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:k]

        except Exception as e:
            logger.warning(f"Archived search failed: {e}")
            return self._keyword_search_archived(query, k)

    def _keyword_search_archived(self, query: str, k: int) -> List[Tuple[Episode, float]]:
        """Keyword search in archived episodes."""
        query_terms = set(query.lower().split())

        scored = []
        for episode in self.archived_episodes.values():
            score = sum(
                1 for term in query_terms
                if term in episode.summary.lower()
            ) / max(len(query_terms), 1)

            if score > 0:
                scored.append((episode, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def _unarchive_episode(self, episode_id: str) -> bool:
        """
        Restore an archived episode to active status.

        Re-indexes the episode for semantic search.

        Args:
            episode_id: ID of episode to unarchive

        Returns:
            True if unarchived, False if not found
        """
        if episode_id in self.archived_episodes:
            episode = self.archived_episodes.pop(episode_id)
            episode.is_archived = False
            episode.archived_at = None
            self.episodes[episode_id] = episode

            # Re-index embedding
            if episode.embedding is not None:
                self._episode_embeddings[episode_id] = np.array(episode.embedding)

            self._update_token_count()
            return True
        return False

    def retrieve_archived(self, episode_id: str) -> Optional[Episode]:
        """
        Retrieve an archived episode (unarchive it).

        Args:
            episode_id: ID of archived episode

        Returns:
            Episode if found, None otherwise
        """
        if episode_id in self.archived_episodes:
            episode = self.archived_episodes[episode_id]
            episode.is_archived = False
            episode.archived_at = None
            self.episodes[episode_id] = episode
            del self.archived_episodes[episode_id]
            self._update_token_count()
            return episode
        return None

    def _archive_episode(self, episode_id: str) -> None:
        """
        Move episode to archive.

        NOTE: Embeddings are kept on the episode itself for archive search,
        but removed from the active index to reduce memory.
        """
        if episode_id in self.episodes:
            episode = self.episodes[episode_id]
            episode.is_archived = True
            episode.archived_at = datetime.utcnow().isoformat()
            self.archived_episodes[episode_id] = episode
            del self.episodes[episode_id]
            # Remove from active index but keep embedding on episode for archive search
            if episode_id in self._episode_embeddings:
                del self._episode_embeddings[episode_id]

    def _create_summary(
        self,
        turns: List[Dict[str, Any]],
        salience_scores: Optional[List[float]] = None,
        key_decisions: Optional[List[str]] = None,
        affected_entities: Optional[List[str]] = None,
    ) -> str:
        """
        Create an intelligent summary that preserves salient information.

        Strategy G approach: Include decisions, entities, and high-salience
        content verbatim. Only compress low-salience content.

        Args:
            turns: List of conversation turns
            salience_scores: Per-turn salience scores (0.0-1.0)
            key_decisions: Pre-extracted key decisions
            affected_entities: Pre-extracted entities

        Returns:
            Summary string preserving critical information
        """
        parts = []

        # 1. Include key decisions (most important for recall)
        if key_decisions:
            parts.append("DECISIONS:")
            for decision in key_decisions[:5]:
                parts.append(f"  • {decision}")

        # 2. Include affected entities
        if affected_entities:
            parts.append(f"ENTITIES: {', '.join(affected_entities[:10])}")

        # 3. Keep high-salience turns verbatim (threshold 0.7)
        high_salience_content = []
        if salience_scores and len(salience_scores) == len(turns):
            for turn, score in zip(turns, salience_scores):
                if score >= 0.7:
                    role = turn.get("role", "unknown")
                    content = turn.get("content", "")[:400]  # Generous limit for important content
                    high_salience_content.append(f"[{role}] {content}")

        if high_salience_content:
            parts.append("KEY CONTENT:")
            parts.extend(high_salience_content[:5])  # Up to 5 high-salience turns

        # 4. Create brief summary of remaining turns
        low_salience_turns = []
        if salience_scores and len(salience_scores) == len(turns):
            low_salience_turns = [
                turn for turn, score in zip(turns, salience_scores)
                if score < 0.7
            ]
        else:
            low_salience_turns = turns

        if low_salience_turns:
            # Extract key points from low-salience turns (not verbatim)
            context_parts = []
            for turn in low_salience_turns[:8]:  # Limit to 8 turns
                content = turn.get("content", "")
                role = turn.get("role", "unknown")

                # Get first meaningful sentence
                sentences = content.split(".")
                first_sentence = sentences[0].strip() if sentences else content[:80]
                if first_sentence and len(first_sentence) > 10:
                    context_parts.append(f"[{role}] {first_sentence[:100]}")

            if context_parts:
                parts.append("CONTEXT:")
                parts.extend(context_parts[:5])

        # Build final summary - no hard character limit, let token counting handle it
        summary = "\n".join(parts)

        # Only truncate if extremely long (>2000 chars)
        if len(summary) > 2000:
            summary = summary[:2000] + "\n[truncated]"

        return summary if summary else "[empty episode]"

    def _extract_decisions(self, turns: List[Dict[str, Any]]) -> List[str]:
        """Extract key decisions from turns."""
        decisions = []
        decision_keywords = ["chose", "decided", "selected", "will use", "going with", "using"]

        for turn in turns:
            content = turn.get("content", "").lower()
            if any(kw in content for kw in decision_keywords):
                # Extract the sentence containing the decision
                sentences = turn.get("content", "").split(".")
                for s in sentences:
                    if any(kw in s.lower() for kw in decision_keywords):
                        decisions.append(s.strip())

        return decisions[:5]  # Limit to 5 key decisions

    def _extract_entities(self, turns: List[Dict[str, Any]]) -> List[str]:
        """Extract code entities mentioned in turns."""
        entities = set()

        for turn in turns:
            content = turn.get("content", "")
            # File paths
            entities.update(re.findall(r'[\w/]+\.(?:py|js|ts|rs|go|java)', content))
            # Function names
            entities.update(re.findall(r'def\s+(\w+)', content))
            entities.update(re.findall(r'function\s+(\w+)', content))
            # Class names
            entities.update(re.findall(r'class\s+([A-Z]\w+)', content))

        return list(entities)[:10]  # Limit to 10 entities

    def _generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text."""
        model = self._get_embedding_model()
        if model is None:
            return None

        try:
            embedding = model.encode([text], show_progress_bar=False)[0]
            return embedding.tolist()
        except Exception as e:
            logger.warning(f"Failed to generate embedding: {e}")
            return None

    def _get_embedding_model(self) -> Optional['SentenceTransformer']:
        """Get or initialize embedding model."""
        if not EMBEDDINGS_AVAILABLE:
            return None

        if self._embedding_model is None:
            try:
                self._embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                logger.warning(f"Failed to load embedding model: {e}")
                return None

        return self._embedding_model

    def _semantic_query(self, query: str, k: int, episodes: Optional[List[Episode]] = None) -> List[Episode]:
        """Query using semantic similarity."""
        model = self._get_embedding_model()
        if model is None:
            return self._keyword_query(query, k, episodes)

        target_episodes = episodes if episodes is not None else list(self.episodes.values())
        if not target_episodes:
            return []

        try:
            query_embedding = model.encode([query], show_progress_bar=False)[0]

            scored = []
            for episode in target_episodes:
                # Use indexed embedding if available, otherwise use episode's stored embedding
                if episode.id in self._episode_embeddings:
                    embedding = self._episode_embeddings[episode.id]
                elif episode.embedding is not None:
                    embedding = np.array(episode.embedding)
                else:
                    continue

                similarity = self._cosine_similarity(query_embedding, embedding)
                scored.append((similarity, episode))

            scored.sort(reverse=True)
            return [ep for _, ep in scored[:k]]

        except Exception as e:
            logger.warning(f"Semantic query failed: {e}")
            return self._keyword_query(query, k, episodes)

    def _keyword_query(self, query: str, k: int, episodes: Optional[List[Episode]] = None) -> List[Episode]:
        """Query using keyword matching."""
        target_episodes = episodes if episodes is not None else list(self.episodes.values())
        if not target_episodes:
            return []

        query_terms = set(query.lower().split())

        scored = []
        for episode in target_episodes:
            score = sum(
                1 for term in query_terms
                if term in episode.summary.lower()
            )
            if score > 0:
                scored.append((score, episode))

        scored.sort(reverse=True)
        return [ep for _, ep in scored[:k]]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _update_token_count(self) -> None:
        """Update token count based on current episodes."""
        total = sum(ep.compressed_tokens for ep in self.episodes.values())
        self._stats.current_tokens = total
        self._stats.item_count = len(self.episodes)
        self._update_stats()

    def reset(self) -> None:
        """Reset the layer."""
        super().reset()
        self.episodes = {}
        self.archived_episodes = {}
        self._episode_embeddings = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "episodes": [ep.to_dict() for ep in self.episodes.values()],
            "archived_count": len(self.archived_episodes),
            "stats": self._stats.to_dict(),
        }
