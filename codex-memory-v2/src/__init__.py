"""
SFHM v2 - Salience-First Hierarchical Memory

A 5-layer hierarchical memory system for LLM context compression
with Strategy G's Agent-as-Judge salience scoring at its core.

Layers:
- L1 TaskIntent (10%): Goals, constraints - NEVER compressed
- L2 SalienceCore (25%): Agent-as-Judge extracted salient info
- L3 CodeGraph (15%): Structured code knowledge
- L4 WorkStream (20%): Active context, recent turns
- L5 Episodes (30%): Compressed history

Usage:
    from codex_memory_v2.src import SFHMMemoryManager

    manager = SFHMMemoryManager(context_window=128000)
    manager.initialize(goal="Build a REST API", constraints=["Must use Python"])

    # Ingest turns
    manager.ingest_turn({"role": "user", "content": "Let's start..."})

    # Build context for LLM
    context = manager.build_context()
"""

from .core.memory_manager import SFHMMemoryManager, MemoryStats
from .layers.base import LayerBase, LayerType, LayerStats
from .layers.task_intent import TaskIntentLayer
from .layers.salience_core import SalienceCoreLayer, SalientItem, SalienceCategory
from .layers.code_graph import CodeGraphLayer, CodeEntity, CodeRelation
from .layers.workstream import WorkStreamLayer, WorkStatus
from .layers.episodes import EpisodesLayer, Episode
from .salience.judge import SalienceJudge, ExtractionResult
from .compression.budget import TokenCounter, TokenBudgetManager

__version__ = "2.0.0"
__all__ = [
    # Core
    "SFHMMemoryManager",
    "MemoryStats",
    # Layers
    "LayerBase",
    "LayerType",
    "LayerStats",
    "TaskIntentLayer",
    "SalienceCoreLayer",
    "SalientItem",
    "SalienceCategory",
    "CodeGraphLayer",
    "CodeEntity",
    "CodeRelation",
    "WorkStreamLayer",
    "WorkStatus",
    "EpisodesLayer",
    "Episode",
    # Salience
    "SalienceJudge",
    "ExtractionResult",
    # Compression
    "TokenCounter",
    "TokenBudgetManager",
]
