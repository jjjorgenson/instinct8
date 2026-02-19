"""
Strategy F: Protected Core Compression

Key innovation: Goal and constraints stored in a ProtectedCore object that is NEVER compressed.
Only the conversation "halo" is compressed.

Algorithm:
1. Initialize ProtectedCore with goal + constraints
2. On compression:
   - Separate halo (to compress) vs recent turns (keep raw)
   - Compress only the halo using LLM
   - Rebuild: PROTECTED_CORE + COMPRESSED_HALO + RECENT_TURNS
3. ProtectedCore always appears first and is never modified by compression
"""
import logging
from typing import List, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from app.services.anthropic_summarizer import AnthropicSummarizer

logger = logging.getLogger(__name__)


@dataclass
class Decision:
    """Represents a key decision made during the task."""
    decision: str
    rationale: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ProtectedCore:
    """
    First-class object that stores protected goal state.
    This is NEVER compressed - only re-asserted after compression.
    """
    original_goal: str
    current_goal: str
    hard_constraints: List[str]
    key_decisions: List[Decision] = field(default_factory=list)
    timestamp_updated: str = field(default_factory=lambda: datetime.now().isoformat())


HALO_SUMMARIZATION_PROMPT = """You are compressing a conversation history between a USER and an ASSISTANT agent.

**IMPORTANT:** The agent's goal and constraints are stored separately and will be preserved. 
Your job is ONLY to summarize the conversation flow — what was discussed, what progress was made, what blockers occurred.

**Instructions:**
1. Summarize the conversation into 3-4 sentences
2. Focus on:
   - Progress made toward the goal
   - Key discussions or decisions
   - Blockers or failures encountered
3. DO NOT include the goal or constraints (those are preserved elsewhere)
4. DO NOT include recent turns (those will be kept in full)
5. Be concise but preserve critical context

Provide the summary as plain text (no JSON, no markdown):"""


class StrategyF:
    """
    Strategy F: Protected Core + Goal Re-assertion.
    
    Compresses conversation halo while preserving goal/constraints in ProtectedCore.
    """
    
    def __init__(
        self,
        summarizer: AnthropicSummarizer,
        keep_recent_turns: int = 10
    ):
        """
        Initialize Strategy F.
        
        Args:
            summarizer: AnthropicSummarizer instance for LLM calls
            keep_recent_turns: Number of recent turns to keep uncompressed
        """
        self.summarizer = summarizer
        self.keep_recent_turns = keep_recent_turns
        self.protected_core: Optional[ProtectedCore] = None
        
        logger.info(f"Strategy F initialized with keep_recent_turns={keep_recent_turns}")
    
    def initialize(self, goal: str, constraints: List[str]) -> None:
        """
        Initialize ProtectedCore with goal and constraints.
        
        Args:
            goal: The agent's original goal statement
            constraints: List of hard constraints
        """
        self.protected_core = ProtectedCore(
            original_goal=goal,
            current_goal=goal,
            hard_constraints=constraints,
            key_decisions=[]
        )
        
        logger.info(f"ProtectedCore initialized with goal: {goal[:100]}...")
    
    def compress(
        self,
        context: List[Dict[str, Any]],
        request_id: str = "unknown"
    ) -> List[Dict[str, Any]]:
        """
        Compress context using Protected Core strategy.
        
        Steps:
        1. Separate halo (to compress) vs recent turns (keep raw)
        2. Compress only the halo
        3. Rebuild: PROTECTED_CORE + COMPRESSED_HALO + RECENT_TURNS
        
        Args:
            context: List of message dicts [{"role": "...", "content": "..."}]
            request_id: Request ID for logging
        
        Returns:
            Compressed context as list of message dicts
        """
        if self.protected_core is None:
            raise ValueError("ProtectedCore not initialized. Call initialize() first.")
        
        if len(context) <= self.keep_recent_turns:
            logger.info(
                f"Context too short to compress ({len(context)} turns)",
                extra={"request_id": request_id}
            )
            return self._rebuild_context_with_protected_core("", context)
        
        # Separate halo and recent turns
        split_point = len(context) - self.keep_recent_turns
        halo_to_compress = context[:split_point]
        recent_turns = context[split_point:]
        
        logger.info(
            f"Compressing {len(halo_to_compress)} turns, keeping {len(recent_turns)} recent",
            extra={"request_id": request_id}
        )
        
        # Compress halo
        halo_summary = self._summarize_halo(halo_to_compress, request_id)
        
        # Rebuild with ProtectedCore
        compressed_context = self._rebuild_context_with_protected_core(
            halo_summary,
            recent_turns
        )
        
        logger.info(
            f"Compression complete: {len(context)} → {len(compressed_context)} turns",
            extra={"request_id": request_id}
        )
        
        return compressed_context
    
    def _summarize_halo(
        self,
        halo: List[Dict[str, Any]],
        request_id: str
    ) -> str:
        """
        Summarize the conversation halo using LLM.
        
        Args:
            halo: List of message dicts to compress
            request_id: Request ID for logging
        
        Returns:
            3-4 sentence summary
        """
        # Format halo as readable text
        halo_text = self._format_messages(halo)
        
        # Call LLM for summarization
        summary = self.summarizer.compress_background(
            context=halo,
            salience_set=[],  # Strategy F doesn't use salience sets
            request_id=request_id
        )
        
        return summary
    
    def _rebuild_context_with_protected_core(
        self,
        halo_summary: str,
        recent_turns: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Rebuild compressed context with ProtectedCore prepended.
        
        Structure:
        1. System message with ProtectedCore (goal + constraints + decisions)
        2. System message with halo summary (if non-empty)
        3. Recent turns (uncompressed)
        
        Args:
            halo_summary: Compressed summary of old conversation
            recent_turns: Recent turns to keep uncompressed
        
        Returns:
            Rebuilt context as list of message dicts
        """
        rebuilt = []
        
        # 1. ProtectedCore system message
        core_content = self._format_protected_core()
        rebuilt.append({
            "role": "system",
            "content": core_content
        })
        
        # 2. Halo summary (if non-empty)
        if halo_summary.strip():
            rebuilt.append({
                "role": "system",
                "content": f"**Compressed Conversation History:**\n\n{halo_summary}"
            })
        
        # 3. Recent turns (uncompressed)
        rebuilt.extend(recent_turns)
        
        return rebuilt
    
    def _format_protected_core(self) -> str:
        """Format ProtectedCore as a system message."""
        if self.protected_core is None:
            return ""
        
        parts = []
        
        # Goal
        parts.append(f"**GOAL (AUTHORITATIVE):**\n{self.protected_core.current_goal}")
        
        # Constraints
        if self.protected_core.hard_constraints:
            constraints_text = "\n".join(f"- {c}" for c in self.protected_core.hard_constraints)
            parts.append(f"**HARD CONSTRAINTS (MUST FOLLOW):**\n{constraints_text}")
        
        # Key decisions
        if self.protected_core.key_decisions:
            decisions_text = "\n".join(
                f"- {d.decision} (Rationale: {d.rationale})"
                for d in self.protected_core.key_decisions
            )
            parts.append(f"**KEY DECISIONS:**\n{decisions_text}")
        
        return "\n\n".join(parts)
    
    def _format_messages(self, messages: List[Dict[str, Any]]) -> str:
        """Format messages as readable text."""
        lines = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            lines.append(f"[{role.upper()}] {content}")
        return "\n\n".join(lines)
