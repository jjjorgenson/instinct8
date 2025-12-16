"""
SFHM v2 Memory Layers.

5-layer hierarchical memory system:
- L1 TaskIntent (10%): Goals, constraints - NEVER compressed
- L2 SalienceCore (25%): Agent-as-Judge extracted salient info
- L3 CodeGraph (15%): Structured code knowledge
- L4 WorkStream (20%): Active context, recent turns
- L5 Episodes (30%): Compressed history
"""

from .base import LayerBase, LayerType, LayerStats
from .task_intent import TaskIntentLayer
from .salience_core import SalienceCoreLayer, SalientItem, SalienceCategory
from .code_graph import CodeGraphLayer, CodeEntity, CodeRelation
from .workstream import WorkStreamLayer, WorkStatus
from .episodes import EpisodesLayer, Episode

__all__ = [
    # Base
    "LayerBase",
    "LayerType",
    "LayerStats",
    # L1
    "TaskIntentLayer",
    # L2
    "SalienceCoreLayer",
    "SalientItem",
    "SalienceCategory",
    # L3
    "CodeGraphLayer",
    "CodeEntity",
    "CodeRelation",
    # L4
    "WorkStreamLayer",
    "WorkStatus",
    # L5
    "EpisodesLayer",
    "Episode",
]
