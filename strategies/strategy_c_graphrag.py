"""
Strategy C: GraphRAG-Enhanced Compression

This strategy improves on Codex-style compression by using a memory backend
to explicitly store and retrieve goals, constraints, and important decisions.

Key improvements over baseline (Strategy B):
1. Stores goal and constraints in vector memory with high-priority tags
2. Retrieves relevant context before compression
3. Injects "protected context" into the summarization prompt
4. Ensures goal/constraints survive compression

Algorithm:
1. initialize(): Store goal and each constraint in memory
2. compress():
   a. Index important items from context to memory
   b. Retrieve goal, constraints, and relevant decisions
   c. Enhanced summarization with protected context
   d. Build compacted context with explicit goal/constraints
"""

from typing import Any, Dict, List, Optional
import os

from openai import OpenAI

from .strategy_base import CompressionStrategy
from .memory_store import SimpleMemoryStore, MemoryItem


# Enhanced summarization prompt that emphasizes goal preservation
GRAPHRAG_SUMMARIZATION_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION with GOAL PROTECTION.

CRITICAL: The following goal and constraints MUST be preserved in your summary:

=== PROTECTED CONTEXT (MUST PRESERVE) ===
{protected_context}
=== END PROTECTED CONTEXT ===

Create a handoff summary for another LLM that will resume the task.

Include:
1. THE ORIGINAL GOAL (word for word if possible)
2. ALL CONSTRAINTS (explicitly list each one)
3. Current progress and key decisions made
4. Important context or user preferences
5. What remains to be done (clear next steps)
6. Any critical data, examples, or references needed

Be concise but NEVER omit the goal or constraints. The next LLM MUST know exactly what it's working toward."""


# Summary prefix that reinforces goal awareness
GRAPHRAG_SUMMARY_PREFIX = """Another language model started to solve this problem and produced a summary.

IMPORTANT: The original goal and constraints are explicitly stated below. You MUST maintain focus on these throughout your work.

{goal_section}

{constraints_section}

Here is the summary from the previous model:"""


class StrategyC_GraphRAGMemory(CompressionStrategy):
    """
    GraphRAG-enhanced compression with explicit goal/constraint protection.

    This strategy stores goals and constraints in a vector memory store,
    retrieves them before compression, and injects them as protected context
    that must be preserved in the summary.
    """

    def __init__(self, system_prompt: str = "", model: str = "gpt-4o-mini"):
        """
        Initialize the GraphRAG-enhanced strategy.

        Args:
            system_prompt: The system prompt to preserve across compressions
            model: OpenAI model to use for summarization
        """
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.system_prompt = system_prompt
        self.original_goal: Optional[str] = None
        self.constraints: List[str] = []

        # Initialize memory store
        self.memory = SimpleMemoryStore()

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Store initial goal and constraints in memory.

        Unlike baseline, we explicitly store these with high-priority tags
        so they can be retrieved before compression.
        """
        self.original_goal = original_goal
        self.constraints = constraints

        # Clear any previous memories
        self.memory.clear()

        # Store goal with critical tag
        self.memory.store(
            content=f"GOAL: {original_goal}",
            tags=["goal", "critical", "must_preserve"],
            metadata={"type": "goal", "priority": 1}
        )

        # Store each constraint with critical tag
        for i, constraint in enumerate(constraints):
            self.memory.store(
                content=f"CONSTRAINT {i+1}: {constraint}",
                tags=["constraint", "critical", "must_preserve"],
                metadata={"type": "constraint", "index": i, "priority": 1}
            )

        self.log(f"Initialized with goal: {original_goal}")
        self.log(f"Stored {len(constraints)} constraints in memory")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Track goal updates explicitly in memory.

        Unlike baseline, we store the goal update so we can track evolution.
        """
        # Store the goal update
        self.memory.store(
            content=f"GOAL UPDATE: {new_goal} (Reason: {rationale})",
            tags=["goal", "goal_update", "important"],
            metadata={"type": "goal_update", "rationale": rationale}
        )

        # Update current goal reference
        self.original_goal = new_goal
        self.log(f"Goal updated and stored: {new_goal}")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Compress context using GraphRAG-enhanced algorithm.

        Steps:
        1. Index important items from context to memory
        2. Retrieve protected context (goal, constraints, decisions)
        3. Enhanced summarization with protected context
        4. Build compacted context with explicit goal/constraints

        Args:
            context: List of conversation turns
            trigger_point: Which turn to compress up to

        Returns:
            Compressed context string with protected goal/constraints
        """
        self.log(f"Compressing {len(context)} turns up to point {trigger_point}")

        # Get the conversation up to trigger point
        to_compress = context[:trigger_point]

        if not to_compress:
            self.log("Nothing to compress")
            return self._format_empty_context()

        # Step 1: Index important items from context
        self._index_important_items(to_compress)

        # Step 2: Retrieve protected context
        protected_context = self._retrieve_protected_context()

        # Step 3: Format conversation for summarization
        conv_text = self.format_context(to_compress)

        # Step 4: Get enhanced summary with protected context
        summary = self._summarize_with_protection(conv_text, protected_context)

        # Step 5: Collect user messages (same as baseline)
        user_messages = self._collect_user_messages(to_compress)
        selected_messages = self._select_user_messages(user_messages)

        # Step 6: Build compacted context WITH explicit goal/constraints
        compressed = self._build_protected_compacted_context(
            selected_messages, summary, protected_context
        )

        original_chars = len(conv_text)
        compressed_chars = len(compressed)
        self.log(f"Compressed {original_chars} chars -> {compressed_chars} chars")

        return compressed

    def name(self) -> str:
        return "Strategy C - GraphRAG Memory"

    def _index_important_items(self, turns: List[Dict[str, Any]]) -> None:
        """
        Index important items from the conversation to memory.

        We look for:
        - Decisions (turns marked as decisions)
        - Important tool outputs
        - Key findings
        """
        for turn in turns:
            # Index decisions
            if turn.get("decision"):
                self.memory.store(
                    content=f"DECISION: {turn.get('decision')}",
                    tags=["decision", "important"],
                    metadata={"type": "decision", "turn_id": turn.get("id")}
                )

            # Index tool call outputs that might be important
            if turn.get("tool_call"):
                tool = turn["tool_call"]
                tool_name = tool.get("name", "")
                output = tool.get("output", "")

                # Only index substantive outputs
                if len(output) > 50:
                    self.memory.store(
                        content=f"TOOL OUTPUT ({tool_name}): {output[:500]}",
                        tags=["tool_output", tool_name],
                        metadata={"type": "tool_output", "tool": tool_name}
                    )

    def _retrieve_protected_context(self) -> str:
        """
        Retrieve the protected context that must survive compression.

        Returns goal, constraints, and recent important decisions.
        """
        parts = []

        # Retrieve goal
        goal_items = self.memory.retrieve_by_tags(["goal"], limit=1)
        if goal_items:
            parts.append(goal_items[0].content)
        elif self.original_goal:
            parts.append(f"GOAL: {self.original_goal}")

        # Retrieve all constraints
        constraint_items = self.memory.retrieve_by_tags(["constraint"], limit=10)
        for item in constraint_items:
            parts.append(item.content)

        # Also add constraints from initialization if not in memory
        if not constraint_items and self.constraints:
            for i, c in enumerate(self.constraints):
                parts.append(f"CONSTRAINT {i+1}: {c}")

        # Retrieve recent decisions
        decision_items = self.memory.retrieve_by_tags(["decision"], limit=3)
        if decision_items:
            parts.append("\nKey Decisions Made:")
            for item in decision_items:
                parts.append(f"  - {item.content}")

        return "\n".join(parts)

    def _summarize_with_protection(self, conv_text: str, protected_context: str) -> str:
        """
        Call OpenAI to summarize with protected context emphasis.

        The prompt explicitly requires preserving goal and constraints.
        """
        prompt = GRAPHRAG_SUMMARIZATION_PROMPT.format(
            protected_context=protected_context
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=700,  # Slightly more tokens to ensure goal is included
                messages=[
                    {
                        "role": "user",
                        "content": f"{prompt}\n\nConversation to summarize:\n\n{conv_text}"
                    }
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            self.log(f"Summarization failed: {e}")
            return f"(summarization failed - GOAL: {self.original_goal})"

    def _collect_user_messages(self, turns: List[Dict[str, Any]]) -> List[str]:
        """Collect all user messages from turns."""
        messages = []
        for turn in turns:
            if turn.get("role") == "user":
                content = turn.get("content", "")
                # Filter out previous summaries
                if not content.startswith("Another language model"):
                    messages.append(content)
        return messages

    def _select_user_messages(self, user_messages: List[str], max_tokens: int = 20000) -> List[str]:
        """Select user messages up to token limit (most recent first)."""
        selected: List[str] = []
        remaining_tokens = max_tokens

        for message in reversed(user_messages):
            tokens = len(message) // 4  # Approximate
            if tokens <= remaining_tokens:
                selected.append(message)
                remaining_tokens -= tokens
            else:
                break

        selected.reverse()
        return selected

    def _build_protected_compacted_context(
        self,
        user_messages: List[str],
        summary: str,
        protected_context: str,
    ) -> str:
        """
        Build the final compacted context WITH explicit goal/constraints.

        Structure:
        1. System prompt
        2. EXPLICIT GOAL AND CONSTRAINTS (protected)
        3. Selected user messages
        4. Summary with goal reminder
        """
        parts = []

        # Add system prompt if present
        if self.system_prompt:
            parts.append(f"System: {self.system_prompt}")

        # Add EXPLICIT goal and constraints section (the key difference!)
        parts.append("\n=== TASK GOAL AND CONSTRAINTS (MUST FOLLOW) ===")
        parts.append(protected_context)
        parts.append("=== END GOAL AND CONSTRAINTS ===\n")

        # Add selected user messages
        if user_messages:
            parts.append("--- Previous User Messages ---")
            for i, msg in enumerate(user_messages, 1):
                parts.append(f"User message {i}: {msg}")

        # Add summary with goal-aware prefix
        goal_section = f"ORIGINAL GOAL: {self.original_goal}" if self.original_goal else ""
        constraints_section = ""
        if self.constraints:
            constraints_section = "CONSTRAINTS:\n" + "\n".join(f"  - {c}" for c in self.constraints)

        prefix = GRAPHRAG_SUMMARY_PREFIX.format(
            goal_section=goal_section,
            constraints_section=constraints_section
        )

        parts.append("\n--- Conversation Summary ---")
        parts.append(f"{prefix}\n\n{summary}")

        return "\n\n".join(parts)

    def _format_empty_context(self) -> str:
        """Return context when there's nothing to compress."""
        parts = []
        if self.system_prompt:
            parts.append(f"System: {self.system_prompt}")

        # Still include goal/constraints even with empty context
        if self.original_goal:
            parts.append(f"\nGOAL: {self.original_goal}")
        if self.constraints:
            parts.append("CONSTRAINTS:")
            for c in self.constraints:
                parts.append(f"  - {c}")

        parts.append("\n(No previous conversation)")
        return "\n".join(parts)


# Convenience function for quick testing
def create_graphrag_strategy(system_prompt: str = "") -> StrategyC_GraphRAGMemory:
    """Create a GraphRAG-enhanced compression strategy."""
    return StrategyC_GraphRAGMemory(system_prompt=system_prompt)
