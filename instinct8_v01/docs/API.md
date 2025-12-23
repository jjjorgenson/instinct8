# API Reference

## Core Classes

### SFHMStrategy

Main strategy class for context compression. Implemented in Rust, exposed via PyO3.

```python
from sfhm import SFHMStrategy

strategy = SFHMStrategy(
    context_window: int = 128000,
    extraction_model: str = "gpt-4o",
    auto_compress: bool = False,
)
```

**Parameters**:
- `context_window`: Total context window size in tokens
- `extraction_model`: Model for Agent-as-Judge salience extraction
- `auto_compress`: Whether to auto-trigger compression

**Methods**:

#### initialize(original_goal, constraints)

Initialize the strategy with task intent.

```python
strategy.initialize(
    original_goal="Build a REST API",
    constraints=["Use Python 3.9+", "Include authentication"]
)
```

#### update_goal(new_goal, rationale)

Update the goal when it evolves.

```python
strategy.update_goal(
    new_goal="Build a REST API with GraphQL support",
    rationale="User requested GraphQL endpoint"
)
```

#### compress(context, trigger_point) -> str

Compress context up to the trigger point.

```python
compressed = strategy.compress(
    context=[{"role": "user", "content": "..."}],
    trigger_point=50
)
```

**Returns**: Compressed context string

#### get_stats() -> dict

Get memory statistics.

```python
stats = strategy.get_stats()
# {
#     "total_tokens": 5000,
#     "budget_tokens": 128000,
#     "utilization": 0.039,
#     "compression_count": 3,
#     "salience_extractions": 10,
# }
```

#### reset()

Reset the strategy for a new evaluation.

```python
strategy.reset()
```

#### name() -> str

Get the strategy's name.

```python
name = strategy.name()  # "Strategy K: SFHM (Rust)"
```

---

### SFHMMemoryManager

Low-level memory manager for direct access to layers.

```python
from sfhm import SFHMMemoryManager

manager = SFHMMemoryManager(
    context_window: int = 128000,
    auto_compress: bool = True,
)
```

**Methods**:

#### initialize(goal, constraints)

Initialize with task intent.

```python
manager.initialize(
    goal="Build API",
    constraints=["Use Python"],
)
```

#### ingest_turn(turn)

Process an incoming conversation turn.

```python
manager.ingest_turn({
    "id": 1,
    "role": "user",
    "content": "Let's start building"
})
```

#### build_context(query) -> str

Build context string for LLM calls.

```python
context = manager.build_context(query="What's the current status?")
```

#### compress(target) -> int

Compress all layers to target utilization.

```python
tokens_freed = manager.compress(target=0.70)
```

#### get_total_tokens() -> int

Get total token usage across all layers.

```python
tokens = manager.get_total_tokens()
```

#### get_stats() -> dict

Get memory statistics as a dictionary.

```python
stats = manager.get_stats()
```

#### reset()

Reset all layers.

```python
manager.reset()
```

---

## Data Types

### Turn

Represents a conversation turn (passed as dict to Rust backend).

```python
turn = {
    "id": 1,
    "role": "user",  # "user", "assistant", "system", "tool"
    "content": "Hello",
}
```

---

## Evaluation API

### create_strategy(name) -> CompressionStrategy

Create a strategy by name.

```python
from evaluation import create_strategy

strategy = create_strategy("k_sfhm")
strategy = create_strategy("a_codex")
strategy = create_strategy("b_naive")
```

### UnifiedHarness

Run evaluations.

```python
from evaluation import UnifiedHarness

harness = UnifiedHarness()
results = harness.run_evaluation(
    strategy=strategy,
    template=template_dict,
    num_trials=5,
)
```

### Metrics Functions

```python
from evaluation import (
    measure_goal_coherence,
    measure_constraint_recall,
    measure_behavioral_alignment,
)

coherence = measure_goal_coherence(
    original_goal="Build API",
    current_understanding="The task is to create an API",
)

recall = measure_constraint_recall(
    original_constraints=["Use Python", "Include auth"],
    recalled_constraints=["Use Python"],
)

alignment = measure_behavioral_alignment(
    goal="Build API",
    action="Writing API endpoint code",
)
```

---

## Building the Rust Backend

The Rust backend must be built before using SFHM:

```bash
cd sfhm-rs
maturin develop
```

This compiles the Rust code and installs the `sfhm_py` Python module.

## Import Options

```python
# Option 1: From sfhm package (recommended)
from sfhm import SFHMStrategy, SFHMMemoryManager

# Option 2: Directly from Rust module
from sfhm_py import SFHMStrategy, SFHMMemoryManager
```
