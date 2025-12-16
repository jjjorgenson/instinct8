"""
SFHM v2 Core Module.

Main orchestration for the Salience-First Hierarchical Memory system.
"""

from .memory_manager import SFHMMemoryManager, MemoryStats

__all__ = [
    "SFHMMemoryManager",
    "MemoryStats",
]
