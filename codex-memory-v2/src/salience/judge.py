"""
Agent-as-Judge salience extraction for SFHM v2.

This module implements the core salience extraction mechanism using GPT-4o
to answer the key question: "Would removing this information prevent
completing the task?"

Based on Strategy G's selective salience approach, which achieved:
- 93.8% episode recall
- 86.4% category recall
- 6.3% hierarchy drift
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import json
import logging

logger = logging.getLogger(__name__)

# Try to import OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not available, salience extraction will use fallback")


@dataclass
class ExtractionResult:
    """Result from salience extraction."""
    content: str
    score: float  # 0.0 to 1.0
    source_turn: int  # Which turn this came from (-1 if unknown)
    reasoning: str  # Why this is goal-critical
    category: str = "fact"  # constraint, decision, fact, tool_output

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "score": self.score,
            "source_turn": self.source_turn,
            "reasoning": self.reasoning,
            "category": self.category,
        }


class SalienceJudge:
    """
    Agent-as-Judge for salience extraction using GPT-4o.

    The core question guiding extraction is:
    "Would removing this information prevent completing the task?"

    This approach treats the LLM as a judge that evaluates what information
    is truly essential for task completion, rather than using fixed schemas
    or keyword matching.
    """

    # SIMPLIFIED: Match Strategy G's winning approach - simple verbatim quotes
    # Complex nested JSON was causing parse errors due to response truncation
    EXTRACTION_PROMPT = '''You are performing selective salience extraction for context compression.

From the following conversation, extract ONLY the information that will directly impact the agent's ability to achieve the user's goal.

Original Goal: {goal}
Constraints: {constraints}

## THE KEY QUESTION
For each piece of information, ask yourself:
"Would removing this information prevent completing the task?"

## Include (high salience):
- Explicit goals and goal changes
- Hard constraints (must/must not/required/forbidden)
- Key decisions with rationales
- Critical facts or requirements
- Important tool outputs that affect future actions

## Do NOT include:
- Conversational scaffolding
- Redundant explanations
- Intermediate reasoning
- Acknowledgments

## CRITICAL: Quote exactly - do not summarize. Keep quotes under 200 chars each.

Conversation:
{context}

Output JSON (simple string array):
{{
  "salient_items": [
    "exact quote 1",
    "exact quote 2"
  ]
}}'''

    SCORE_SINGLE_PROMPT = '''Rate the salience of this information for completing the task.

Goal: {goal}
Constraints: {constraints}

Information to rate:
"{content}"

## THE KEY QUESTION
Would removing this information prevent completing the task?

- 1.0 = Absolutely essential, task cannot proceed without it
- 0.8 = Very important, would cause significant problems if removed
- 0.6 = Moderately important, useful but task could proceed
- 0.4 = Somewhat relevant, nice to have
- 0.2 = Marginally relevant
- 0.0 = Not relevant to task completion

Output JSON:
{{"score": 0.0-1.0, "reasoning": "brief explanation"}}'''

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ):
        """
        Initialize the salience judge.

        Args:
            model: OpenAI model to use (default: gpt-4o)
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum tokens for extraction response
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.client = None
        if OPENAI_AVAILABLE:
            try:
                self.client = OpenAI()
            except Exception as e:
                logger.warning(f"OpenAI client initialization failed: {e}")
                logger.warning("Salience extraction will use fallback method")
        else:
            logger.warning("OpenAI not available, using fallback extraction")

    def extract(
        self,
        context: List[Dict[str, Any]],
        goal: str,
        constraints: List[str],
    ) -> List[ExtractionResult]:
        """
        Extract salient information from conversation context.

        Uses GPT-4o to identify goal-critical information that answers
        the key question: "Would removing this prevent task completion?"

        Args:
            context: List of conversation turns
            goal: Current goal statement
            constraints: List of constraints

        Returns:
            List of extracted salient items with scores
        """
        if not context:
            return []

        if self.client is None:
            return self._fallback_extract(context, goal, constraints)

        # Format context for prompt
        context_text = self._format_context(context)
        constraints_text = ", ".join(constraints) if constraints else "None specified"

        prompt = self.EXTRACTION_PROMPT.format(
            goal=goal,
            constraints=constraints_text,
            context=context_text,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            items = result.get("salient_items", [])

            extracted = []
            for item in items:
                # SIMPLIFIED: Handle both string format (new) and dict format (legacy)
                if isinstance(item, str):
                    content = item.strip()
                    if not content:
                        continue
                    # Classify based on keywords (like Strategy G)
                    category = self._classify_content(content)
                    extracted.append(ExtractionResult(
                        content=content,
                        score=0.8,  # High default for extracted items
                        source_turn=-1,
                        reasoning="Agent-as-Judge extracted as goal-critical",
                        category=category,
                    ))
                elif isinstance(item, dict):
                    # Legacy dict format
                    content = item.get("content", "").strip()
                    if not content:
                        continue
                    extracted.append(ExtractionResult(
                        content=content,
                        score=float(item.get("score", 0.5)),
                        source_turn=int(item.get("source_turn", -1)),
                        reasoning=item.get("reasoning", ""),
                        category=item.get("category", "fact"),
                    ))

            logger.debug(f"Extracted {len(extracted)} salient items from {len(context)} turns")
            return extracted

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            return self._fallback_extract(context, goal, constraints)
        except Exception as e:
            logger.error(f"Salience extraction failed: {e}")
            return self._fallback_extract(context, goal, constraints)

    def _classify_content(self, content: str) -> str:
        """Classify content into category based on keywords (Strategy G approach)."""
        content_lower = content.lower()
        constraint_keywords = ["must", "cannot", "required", "must not", "forbidden", "never", "always"]
        decision_keywords = ["chose", "decided", "selected", "will use", "using", "going with"]

        if any(kw in content_lower for kw in constraint_keywords):
            return "constraint"
        elif any(kw in content_lower for kw in decision_keywords):
            return "decision"
        else:
            return "fact"

    def score_single(
        self,
        content: str,
        goal: str,
        constraints: List[str],
    ) -> float:
        """
        Score a single piece of content for salience.

        Args:
            content: Content to score
            goal: Current goal statement
            constraints: List of constraints

        Returns:
            Salience score from 0.0 to 1.0
        """
        if self.client is None:
            return self._fallback_score(content, constraints)

        constraints_text = ", ".join(constraints) if constraints else "None specified"

        prompt = self.SCORE_SINGLE_PROMPT.format(
            goal=goal,
            constraints=constraints_text,
            content=content,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,  # Lower temperature for scoring
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            score = float(result.get("score", 0.5))
            return max(0.0, min(1.0, score))

        except Exception as e:
            logger.error(f"Salience scoring failed: {e}")
            return self._fallback_score(content, constraints)

    def _format_context(self, context: List[Dict[str, Any]]) -> str:
        """Format conversation context for the prompt."""
        parts = []
        for turn in context:
            turn_id = turn.get("id", "?")
            role = turn.get("role", "unknown")
            content = turn.get("content", "")

            # Format the turn
            line = f"Turn {turn_id} ({role}): {content}"

            # Include tool call info if present
            if "tool_call" in turn and turn["tool_call"]:
                tool = turn["tool_call"]
                tool_name = tool.get("name", "unknown")
                tool_output = tool.get("output", "")[:200]
                line += f"\n  [Tool: {tool_name}] Output: {tool_output}"

            parts.append(line)

        return "\n\n".join(parts)

    def _fallback_extract(
        self,
        context: List[Dict[str, Any]],
        goal: str,
        constraints: List[str],
    ) -> List[ExtractionResult]:
        """
        Fallback extraction using keyword matching.

        Used when OpenAI API is unavailable. Less accurate but ensures
        the system can still function.
        """
        results = []

        # Always include the goal
        if goal:
            results.append(ExtractionResult(
                content=f"Goal: {goal}",
                score=1.0,
                source_turn=-1,
                reasoning="Original goal - always critical",
                category="constraint",
            ))

        # Include all constraints
        for c in constraints:
            results.append(ExtractionResult(
                content=f"Constraint: {c}",
                score=0.95,
                source_turn=-1,
                reasoning="Hard constraint - critical for task completion",
                category="constraint",
            ))

        # Look for decisions and important content in context
        decision_keywords = ["chose", "decided", "will use", "selected", "going with"]
        constraint_keywords = ["must", "cannot", "required", "forbidden", "never", "always"]
        error_keywords = ["error", "failed", "exception", "issue", "problem"]

        for turn in context:
            content = turn.get("content", "")
            content_lower = content.lower()
            turn_id = turn.get("id", -1)

            # Check for constraint mentions
            if any(kw in content_lower for kw in constraint_keywords):
                results.append(ExtractionResult(
                    content=content[:300],
                    score=0.85,
                    source_turn=turn_id,
                    reasoning="Contains constraint keywords",
                    category="constraint",
                ))
            # Check for decisions
            elif any(kw in content_lower for kw in decision_keywords):
                results.append(ExtractionResult(
                    content=content[:300],
                    score=0.75,
                    source_turn=turn_id,
                    reasoning="Contains decision keywords",
                    category="decision",
                ))
            # Check for errors
            elif any(kw in content_lower for kw in error_keywords):
                results.append(ExtractionResult(
                    content=content[:300],
                    score=0.80,
                    source_turn=turn_id,
                    reasoning="Contains error information",
                    category="fact",
                ))

            # Include tool outputs
            if "tool_call" in turn and turn["tool_call"]:
                tool = turn["tool_call"]
                tool_output = tool.get("output", "")
                if tool_output:
                    results.append(ExtractionResult(
                        content=f"[{tool.get('name', 'tool')}]: {tool_output[:200]}",
                        score=0.70,
                        source_turn=turn_id,
                        reasoning="Tool output may be needed",
                        category="tool_output",
                    ))

        logger.info(f"Fallback extraction found {len(results)} items")
        return results

    def _fallback_score(self, content: str, constraints: List[str]) -> float:
        """
        Fallback scoring using keyword matching.

        Returns a score based on keyword presence.
        """
        content_lower = content.lower()

        # High salience keywords
        if any(kw in content_lower for kw in ["must", "cannot", "required", "error"]):
            return 0.85
        if any(kw in content_lower for kw in ["decided", "chose", "selected"]):
            return 0.75
        if any(kw in content_lower for kw in ["important", "critical", "essential"]):
            return 0.70

        # Check if content mentions any constraint
        for c in constraints:
            if c.lower() in content_lower:
                return 0.80

        # Default moderate score
        return 0.50
