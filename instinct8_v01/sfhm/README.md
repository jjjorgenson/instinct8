# sfhm

**Salience-First Hierarchical Memory** - Context compression for long-running LLM agents.

This package provides Python bindings to the Rust SFHM implementation.

## Prerequisites

Build the Rust backend first:

```bash
cd ../sfhm-rs
maturin develop
```

## Installation

```bash
pip install -e .
```

## Usage

```python
from sfhm import SFHMStrategy

# Create strategy
strategy = SFHMStrategy(context_window=128000)

# Initialize with goal and constraints
strategy.initialize(
    original_goal="Build a REST API for user management",
    constraints=["Use Python 3.9+", "Include authentication"]
)

# Compress when context fills up
compressed = strategy.compress(conversation_turns, trigger_point=50)

# Get statistics
stats = strategy.get_stats()
```

## Architecture

The memory system uses a 5-layer hierarchy implemented in Rust:

```
┌─────────────────────────────────────────────────────────┐
│  L1 TaskIntent (10%)   │ Goals & Constraints - PROTECTED │
├─────────────────────────────────────────────────────────┤
│  L2 SalienceCore (25%) │ Agent-as-Judge Extracted Items  │
├─────────────────────────────────────────────────────────┤
│  L3 CodeGraph (15%)    │ Structured Code Knowledge       │
├─────────────────────────────────────────────────────────┤
│  L4 WorkStream (20%)   │ Active Context & Recent Turns   │
├─────────────────────────────────────────────────────────┤
│  L5 Episodes (30%)     │ Compressed History              │
└─────────────────────────────────────────────────────────┘
```

## API

### SFHMStrategy

Main strategy class for context compression.

- `initialize(original_goal, constraints)` - Set up task intent
- `update_goal(new_goal, rationale)` - Update goal when it evolves
- `compress(context, trigger_point)` - Compress context and return string
- `get_stats()` - Get memory statistics
- `reset()` - Reset for new evaluation
- `name()` - Get strategy name

### SFHMMemoryManager

Low-level memory manager for direct access to layers.

- `initialize(goal, constraints)` - Initialize task intent
- `ingest_turn(turn_dict)` - Process a conversation turn
- `build_context(query)` - Build context string
- `compress(target)` - Compress to target utilization
- `get_total_tokens()` - Get token count
- `get_stats()` - Get statistics
- `reset()` - Reset all layers
