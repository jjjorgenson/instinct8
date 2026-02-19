"""
Strategy H: Selective Salience Compression

Four-phase compression algorithm that preserves goal-critical information verbatim
while compressing background context.

Algorithm:
1. Salience Extraction: Use LLM to extract verbatim quotes of critical information
2. Semantic Deduplication: Remove redundant items using sentence-transformers embeddings
3. Background Compression: Summarize non-salient context
4. Context Rebuild: Combine SALIENT + BACKGROUND + RECENT in structured format
"""
import logging
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.anthropic_summarizer import AnthropicSummarizer
from app.metrics import (
    salience_extraction_count,
    salience_deduplication_removed,
    salience_set_size,
)

logger = logging.getLogger(__name__)


class SelectiveSalienceStrategy:
    """
    Strategy H implementation with cumulative salience tracking and semantic deduplication.
    """
    
    def __init__(
        self,
        summarizer: AnthropicSummarizer,
        similarity_threshold: float = 0.85,
        keep_recent_turns: int = 3
    ):
        """
        Initialize Strategy H with sentence-transformers model for semantic dedup.
        
        Args:
            summarizer: AnthropicSummarizer for salience extraction and background compression
            similarity_threshold: Cosine similarity threshold for deduplication (default: 0.85)
            keep_recent_turns: Number of recent turns to preserve uncompressed (default: 3)
        """
        self.summarizer = summarizer
        self.similarity_threshold = similarity_threshold
        self.keep_recent_turns = keep_recent_turns
        
        # Load sentence-transformers model for semantic deduplication
        logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Cumulative salience set (grows across compression cycles)
        self.cumulative_salience_set: List[str] = []
        
        # Goal and constraints (set via initialize())
        self.goal: str = ""
        self.constraints: List[str] = []
        
        logger.info(
            f"Strategy H initialized with similarity_threshold={similarity_threshold}, "
            f"keep_recent_turns={keep_recent_turns}"
        )
    
    def initialize(self, goal: str, constraints: List[str]) -> None:
        """
        Initialize strategy with goal and constraints.
        
        Args:
            goal: Agent's original goal statement
            constraints: List of hard constraints
        """
        self.goal = goal
        self.constraints = constraints
        logger.info(f"Strategy H initialized with goal and {len(constraints)} constraints")
    
    def compress(
        self,
        context: List[Dict[str, Any]],
        request_id: str = "unknown",
        reset_cumulative_state: bool = True
    ) -> Dict[str, Any]:
        """
        Execute Strategy H four-phase compression pipeline.
        
        Args:
            context: List of message dicts [{"role": "...", "content": "..."}]
            request_id: Request ID for logging
            reset_cumulative_state: If True, clear cumulative state before compression (default: True)
                                   Set to False only for multi-turn session compression where state
                                   should persist across calls.
            
        Returns:
            Dict with:
                - compressed_context: List of message dicts (single system message with three sections)
                - metadata: Dict with salience metrics
        """
        # FIX: Clear cumulative state to prevent cross-request contamination
        if reset_cumulative_state:
            logger.info(
                f"Resetting cumulative state for request isolation",
                extra={"request_id": request_id}
            )
            self.cumulative_salience_set = []
        
        logger.info(
            f"Strategy H compression starting",
            extra={"request_id": request_id}
        )
        
        # Phase 1: Salience Extraction
        new_salient_items = self._extract_salience_phase(context, request_id)
        logger.info(
            f"Phase 1: Extracted {len(new_salient_items)} salient items",
            extra={"request_id": request_id}
        )
        
        # Phase 2: Semantic Deduplication
        deduplicated_salience = self._deduplicate_salience_phase(new_salient_items, request_id)
        
        # FIX: Explicitly preserve goal and constraints (inject AFTER deduplication, NEVER prune)
        # Goal/constraints must always appear in final output regardless of LLM extraction
        goal_constraints_items = []
        if self.goal:
            goal_constraints_items.append(f"GOAL: {self.goal}")
        for constraint in self.constraints:
            goal_constraints_items.append(f"CONSTRAINT: {constraint}")
        
        # Inject at the beginning of cumulative set (highest priority)
        if goal_constraints_items:
            # Remove any existing goal/constraints to prevent duplication across compressions
            self.cumulative_salience_set = [
                item for item in self.cumulative_salience_set
                if not (item.startswith("GOAL: ") or item.startswith("CONSTRAINT: "))
            ]
            # Insert goal/constraints at the beginning
            self.cumulative_salience_set = goal_constraints_items + self.cumulative_salience_set
        
        logger.info(
            f"Phase 2: Deduplicated to {len(deduplicated_salience)} items, added {len(goal_constraints_items)} goal/constraints (total: {len(self.cumulative_salience_set)})",
            extra={"request_id": request_id, "salience_set_size": len(self.cumulative_salience_set)}
        )
        
        # Phase 3: Background Compression
        background_summary = self._compress_background_phase(context, request_id)
        logger.info(
            f"Phase 3: Compressed background ({len(background_summary)} chars)",
            extra={"request_id": request_id}
        )
        
        # Phase 4: Context Rebuild
        compressed_context = self._rebuild_context_phase(context, background_summary)
        logger.info(
            f"Strategy H compression complete",
            extra={"request_id": request_id}
        )
        
        # Return dict with compressed_context and metadata
        return {
            "compressed_context": compressed_context,
            "metadata": {
                "salience_set_size": len(self.cumulative_salience_set),
                "salience_items_extracted": len(new_salient_items),
                "salience_items_deduplicated": len(deduplicated_salience),
            }
        }
    
    def _extract_salience_phase(
        self,
        context: List[Dict[str, Any]],
        request_id: str
    ) -> List[str]:
        """
        Phase 1: Extract verbatim salient quotes using AnthropicSummarizer.
        
        Args:
            context: Full conversation context
            request_id: Request ID for logging
            
        Returns:
            List of verbatim salient quotes
        """
        salient_items = self.summarizer.extract_salience(
            context=context,
            goal=self.goal,
            constraints=self.constraints,
            request_id=request_id
        )
        
        # Record extraction metric
        salience_extraction_count.inc()
        
        return salient_items
    
    def _deduplicate_salience_phase(
        self,
        new_items: List[str],
        request_id: str
    ) -> List[str]:
        """
        Phase 2: Deduplicate salience items using sentence-transformers embeddings.
        
        Args:
            new_items: Newly extracted salient items
            request_id: Request ID for logging
            
        Returns:
            Deduplicated and prioritized salience set (updates cumulative_salience_set)
        """
        if not new_items:
            logger.info(
                "No new salience items to deduplicate",
                extra={"request_id": request_id}
            )
            return self.cumulative_salience_set
        
        # Merge new items with cumulative set
        all_items = self.cumulative_salience_set + new_items
        
        # Compute embeddings for all items
        embeddings = self.embedding_model.encode(all_items)
        
        # Compute cosine similarity matrix
        similarity_matrix = cosine_similarity(embeddings)
        
        # Deduplicate: keep shortest item among similar items
        deduplicated = []
        seen_indices = set()
        
        for i in range(len(all_items)):
            if i in seen_indices:
                continue
            
            # Find all items similar to item i (similarity > threshold)
            similar_indices = np.where(similarity_matrix[i] > self.similarity_threshold)[0]
            
            # Among similar items, keep the shortest one (more concise)
            similar_items = [
                (idx, all_items[idx])
                for idx in similar_indices
                if idx not in seen_indices
            ]
            
            if similar_items:
                shortest = min(similar_items, key=lambda x: len(x[1]))
                deduplicated.append(shortest[1])
                seen_indices.update(idx for idx, _ in similar_items)
        
        # Prioritize: constraints → decisions → facts
        prioritized = self._prioritize_salience(deduplicated)
        
        # Record deduplication metrics
        removed = len(all_items) - len(prioritized)
        salience_deduplication_removed.inc(removed)
        
        # Update cumulative set
        self.cumulative_salience_set = prioritized
        
        # Record salience set size
        salience_set_size.set(len(self.cumulative_salience_set))
        
        return prioritized
    
    def _prioritize_salience(self, salience_items: List[str]) -> List[str]:
        """
        Prioritize salience items: constraints first, then decisions, then facts.
        
        Args:
            salience_items: Unordered list of salient items
            
        Returns:
            Prioritized list of salient items
        """
        constraints_keywords = ["must", "required", "constraint", "cannot", "shall not"]
        decisions_keywords = ["decision", "chose", "selected", "decided", "opted"]
        
        constraints = []
        decisions = []
        facts = []
        
        for item in salience_items:
            item_lower = item.lower()
            if any(keyword in item_lower for keyword in constraints_keywords):
                constraints.append(item)
            elif any(keyword in item_lower for keyword in decisions_keywords):
                decisions.append(item)
            else:
                facts.append(item)
        
        # Sort within each category by length (shorter first for conciseness)
        constraints.sort(key=len)
        decisions.sort(key=len)
        facts.sort(key=len)
        
        return constraints + decisions + facts
    
    def _compress_background_phase(
        self,
        context: List[Dict[str, Any]],
        request_id: str
    ) -> str:
        """
        Phase 3: Compress background context (non-salient) using AnthropicSummarizer.
        
        Args:
            context: Full conversation context
            request_id: Request ID for logging
            
        Returns:
            2-3 sentence background summary
        """
        return self.summarizer.compress_background(
            context=context,
            salience_set=self.cumulative_salience_set,
            request_id=request_id
        )
    
    def _rebuild_context_phase(
        self,
        context: List[Dict[str, Any]],
        background_summary: str
    ) -> List[Dict[str, Any]]:
        """
        Phase 4: Rebuild compressed context in three-section format.
        
        Args:
            context: Original conversation context
            background_summary: Compressed background summary from Phase 3
            
        Returns:
            Compressed context as single system message with three sections
        """
        # Build SALIENT INFORMATION section
        salience_text = "=== SALIENT INFORMATION ===\n"
        for i, item in enumerate(self.cumulative_salience_set, 1):
            salience_text += f"{i}. {item}\n"
        
        # Build BACKGROUND SUMMARY section
        background_text = ""
        if background_summary:
            background_text = f"\n=== BACKGROUND SUMMARY ===\n{background_summary}\n"
        
        # Build RECENT TURNS section
        recent_turns_text = "\n=== RECENT TURNS ===\n"
        recent = context[-self.keep_recent_turns:]
        for turn in recent:
            role = turn.get("role", "unknown")
            content = turn.get("content", "")
            recent_turns_text += f"[{role.upper()}] {content}\n\n"
        
        # Combine all sections
        compressed_content = salience_text + background_text + recent_turns_text
        
        # Return list directly (outer compress() method handles metadata packaging)
        return [{"role": "system", "content": compressed_content}]
