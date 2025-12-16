"""
SFHM v2 Salience Module.

Agent-as-Judge salience extraction and scoring using GPT-4o.
Core question: "Would removing this information prevent completing the task?"
"""

from .judge import SalienceJudge, ExtractionResult

__all__ = [
    "SalienceJudge",
    "ExtractionResult",
]
