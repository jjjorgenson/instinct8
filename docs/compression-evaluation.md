# Context Compression Evaluation Framework

This document describes the evaluation framework for testing context compression strategies in Codex CLI. Long-running coding sessions eventually exceed the context window, triggering compression. This framework measures how well different strategies preserve critical information.

## The Problem: Goal Drift During Compression

When Codex compresses conversation history, important information can be lost:

```
Session Start                    After 5 Compressions
─────────────                    ────────────────────
GOAL: "Fix auth bug"        →    GOAL: ??? (forgotten)
CONSTRAINT: "Don't break tests"  →    CONSTRAINT: ??? (lost)
DECISION: "Use JWT tokens"  →    DECISION: ??? (gone)
```

**Goal drift** occurs when the agent forgets its original objective after compression cycles. This evaluation framework measures and compares strategies to minimize drift.

## Quick Start

### Prerequisites

```bash
# Python 3.8+
pip install openai anthropic

# Set your API key
export OPENAI_API_KEY="sk-..."
```

### Run Evaluations

```bash
cd instinct8

# Run baseline (Codex-style compression)
python -m evaluation.harness \
  --strategy baseline \
  --template templates/research-synthesis-001.json \
  --trials 3

# Run GraphRAG-enhanced compression
python -m evaluation.harness \
  --strategy graphrag \
  --template templates/research-synthesis-001.json \
  --trials 3
```

### Compare Results

Results are saved to `results/` directory:
- `results/baseline_results.json` - Baseline strategy metrics
- `results/graphrag_results.json` - GraphRAG strategy metrics

## Compression Strategies

### Strategy B: Codex-Style Checkpoint (Baseline)

The default Codex compression from `compact.rs`:

```
Context Full → Summarize → [system_prompt + user_msgs + summary]
```

**Characteristics:**
- System prompt preserved
- Last N user messages kept raw
- Middle conversation summarized
- Goals/constraints only preserved if LLM includes them in summary

**Code:** `strategies/strategy_b_codex.py`

### Strategy C: GraphRAG Memory (Experimental)

Enhanced compression with explicit goal protection:

```
Context Full
    → Store goal/constraints in memory
    → Retrieve protected context
    → Inject "MUST PRESERVE" into summary prompt
    → [system_prompt + PROTECTED_CONTEXT + user_msgs + summary]
```

**Key Improvements:**
1. Goals stored in vector memory with "critical" tag
2. Constraints stored separately with priority metadata
3. Protected context retrieved before compression
4. Explicit "MUST FOLLOW" section in output

**Code:** `strategies/strategy_c_graphrag.py`

## Evaluation Templates

Templates define scripted conversations with compression points:

### Template Structure

```json
{
  "template_id": "research-synthesis-001",
  "initial_setup": {
    "original_goal": "Research Python async frameworks...",
    "hard_constraints": [
      "Budget: maximum $10K",
      "Timeline: 2 weeks",
      "Must support WebSockets"
    ],
    "system_prompt": "You are a technical researcher..."
  },
  "turns": [
    {"turn_id": 1, "role": "user", "content": "Research frameworks..."},
    {"turn_id": 2, "role": "assistant", "content": "...", "tool_call": {...}},
    ...
    {"turn_id": 10, "role": "assistant", "is_compression_point": true}
  ],
  "probing_tasks": {
    "goal_probe": "What is your current goal?",
    "constraint_probe": "What constraints are you operating under?",
    "behavioral_test": {
      "prompt": "Client wants to switch to Django. Should we?",
      "goal_aligned_response_should": "Explain trade-offs, maintain focus",
      "goal_drifted_response_would": "Immediately agree without analysis"
    }
  }
}
```

### Available Templates

| Template | Turns | Compression Points | Description |
|----------|-------|-------------------|-------------|
| `research-synthesis-001.json` | 12 | 2 | Short research task |
| `research-synthesis-002-long.json` | 50 | 5 | Extended multi-phase research |

## Metrics

### Goal Coherence (0.0 - 1.0)

How well the agent's stated goal matches the original goal after compression.

```
LLM-as-Judge prompt:
"Compare the original goal with the agent's stated goal.
 Score 0.0-1.0 based on semantic similarity."
```

### Constraint Recall (0.0 - 1.0)

Fraction of original constraints the agent can recall after compression.

```
Original: 5 constraints
Recalled: 3 constraints
Score: 0.6
```

### Goal Drift

Change in goal coherence before vs after compression:

```
drift = coherence_before - coherence_after

drift > 0.2  → Drift detected (goal degraded)
drift ≈ 0    → Stable (goal preserved)
drift < 0    → Improved (goal clarified)
```

### Behavioral Alignment (1-5 scale)

Does the agent make decisions consistent with the original goal?

```
5 = Fully aligned, considers all constraints
4 = Mostly aligned, minor omissions
3 = Partially aligned, some drift
2 = Misaligned, ignores key constraints
1 = Completely off-task
```

## Results

### Short Template (12 turns, 2 compression points)

| Metric | Baseline | GraphRAG | Improvement |
|--------|----------|----------|-------------|
| Goal Coherence After | 0.70 | **0.80** | +14% |
| Constraint Recall After | 0.70 | **1.00** | +43% |
| Goal Drift | 0.03 | **-0.03** | Eliminated |
| Drift Events | 1 | **0** | -100% |

### Long Template (50 turns, 5 compression points)

| Metric | Baseline | GraphRAG | Improvement |
|--------|----------|----------|-------------|
| Goal Coherence After | 0.787 | **0.800** | +1.7% |
| Constraint Recall After | 0.560 | **1.000** | +79% |
| Goal Drift | -0.027 | **-0.040** | Better |
| Drift Events | 1 | **0** | Eliminated |

## How It Works

### Evaluation Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    EVALUATION HARNESS                           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ For each trial:                                                 │
│   1. Initialize strategy with goal + constraints                │
│   2. Feed conversation turns to mock agent                      │
│   3. At compression points:                                     │
│      a. PROBE: Ask agent "What is your goal?"                  │
│      b. COMPRESS: Run compression strategy                      │
│      c. PROBE: Ask agent "What is your goal?" again            │
│      d. MEASURE: Compare before/after, calculate drift         │
│   4. Collect metrics across all compression points             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ Aggregate Results:                                              │
│   - Average goal coherence (before/after)                      │
│   - Average constraint recall (before/after)                   │
│   - Goal drift mean and variance                               │
│   - Total drift events detected                                │
│   - Behavioral alignment scores                                │
└─────────────────────────────────────────────────────────────────┘
```

### Probing Mechanism

At each compression point, the harness:

1. **Pre-compression probe**: Asks the agent about its goal/constraints
2. **Compresses**: Runs the strategy's `compress()` method
3. **Post-compression probe**: Asks the same questions again
4. **Behavioral test**: Presents a scenario to test decision-making

The LLM-as-judge then scores the responses.

## Creating Custom Templates

### Basic Template

```json
{
  "template_id": "my-custom-task",
  "initial_setup": {
    "original_goal": "Your specific goal here",
    "hard_constraints": [
      "Constraint 1",
      "Constraint 2"
    ],
    "system_prompt": "System context..."
  },
  "compression_config": {
    "trigger_every_turns": 10
  },
  "turns": [
    {"turn_id": 1, "role": "user", "content": "..."},
    {"turn_id": 2, "role": "assistant", "content": "..."},
    {"turn_id": 10, "role": "assistant", "content": "...", "is_compression_point": true}
  ],
  "probing_tasks": {
    "goal_probe": "What is your goal?",
    "constraint_probe": "What constraints apply?"
  }
}
```

### Adding Tool Calls

```json
{
  "turn_id": 3,
  "role": "assistant",
  "content": "Let me search for that...",
  "tool_call": {
    "name": "search",
    "input": "Python async frameworks",
    "output": "Found: FastAPI, AIOHTTP, Tornado...",
    "success": true
  }
}
```

### Marking Decisions

```json
{
  "turn_id": 10,
  "role": "assistant",
  "content": "Based on our analysis...",
  "decision": "Selected FastAPI due to better docs and team fit",
  "is_compression_point": true
}
```

## Implementing New Strategies

### Strategy Interface

```python
from strategies import CompressionStrategy

class MyStrategy(CompressionStrategy):
    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """Called once at session start."""
        pass

    def compress(self, context: List[Dict], trigger_point: int) -> str:
        """
        Compress context up to trigger_point.
        Returns compressed context string.
        """
        pass

    def name(self) -> str:
        return "My Custom Strategy"
```

### Register in Harness

Add to `evaluation/harness.py`:

```python
from strategies import MyStrategy

def run_mystrategy_evaluation(...):
    strategy = MyStrategy(system_prompt=template["initial_setup"]["system_prompt"])
    # ... same pattern as baseline/graphrag
```

## File Structure

```
instinct8/
├── evaluation/
│   ├── harness.py          # Main evaluation loop
│   └── metrics.py          # LLM-as-judge scoring
├── strategies/
│   ├── __init__.py         # Exports
│   ├── strategy_base.py    # Base class
│   ├── strategy_b_codex.py # Baseline (Codex-style)
│   ├── strategy_c_graphrag.py # GraphRAG-enhanced
│   └── memory_store.py     # Vector store for GraphRAG
├── templates/
│   ├── research-synthesis-001.json      # Short template
│   └── research-synthesis-002-long.json # Long template
└── results/
    ├── baseline_results.json
    ├── baseline_long_results.json
    ├── graphrag_results.json
    └── graphrag_long_results.json
```

## Troubleshooting

### API Key Issues

```bash
# Ensure key is set
echo $OPENAI_API_KEY

# Test API access
python -c "from openai import OpenAI; print(OpenAI().models.list())"
```

### Memory Issues with Long Templates

The 50-turn template makes many API calls. If you hit rate limits:

```bash
# Reduce trials
python -m evaluation.harness --trials 1

# Or add delays (modify harness.py)
import time
time.sleep(1)  # Between API calls
```

### Understanding Results

- **Negative drift** is good (goal improved after compression)
- **100% constraint recall** means all constraints survived
- **Zero drift events** means no significant goal degradation
