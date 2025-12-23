# Instinct8: SFHM Context Compression

**Salience-First Hierarchical Memory** - A context compression middleware for long-running LLM agents that prevents goal drift.

## Overview

Instinct8 provides a 5-layer hierarchical memory system with Agent-as-Judge salience scoring to maintain goal coherence across unlimited conversation turns. When LLM context windows fill up, traditional compression causes agents to forget their original objectives. SFHM solves this.

### Key Results

| Metric | SFHM | Codex Baseline | Naive |
|--------|------|----------------|-------|
| Goal Coherence | **100%** | 77% | 72% |
| Constraint Recall | **100%** | 70% | 76% |
| Compression Ratio | ~2-3% | ~11% | ~4% |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    SFHM Memory System                    │
├─────────────────────────────────────────────────────────┤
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

## Quick Start

### Installation

```bash
# Build the Rust backend (required)
cd sfhm-rs
maturin develop

# Install the Python package
cd ../sfhm
pip install -e .
```

### Basic Usage

```python
from sfhm import SFHMStrategy

# Initialize strategy
strategy = SFHMStrategy(context_window=128000)

# Set goal and constraints
strategy.initialize(
    original_goal="Build a REST API for user management",
    constraints=[
        "Must use Python 3.9+",
        "Must include authentication",
        "Must have 90% test coverage",
    ]
)

# Compress when context fills up
compressed = strategy.compress(conversation_turns, trigger_point=50)
```

### Running Evaluations

```bash
# Quick evaluation
make eval-quick

# Full benchmark
make eval-rigorous

# Compare strategies
python -m evaluation.harness --strategy k_sfhm --template research-synthesis-001
```

## Package Structure

```
instinct8_v01/
├── sfhm/               # Python package (re-exports from Rust)
│   └── src/            # Single __init__.py
├── sfhm-rs/            # Rust backend (required)
│   ├── sfhm-core/      # Core library (5-layer implementation)
│   ├── sfhm-cli/       # CLI tool
│   └── sfhm-py/        # PyO3 Python bindings
├── evaluation/         # Evaluation framework (Python)
├── docs/               # Documentation
├── scripts/            # Utility scripts
├── templates/          # Conversation templates
└── tests/              # Test suite
```

## Documentation

- [Quick Start Guide](docs/QUICKSTART.md)
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Evaluation Guide](docs/EVALUATION.md)
- [API Reference](docs/API.md)

## Metrics

SFHM tracks three core metrics:

1. **Goal Coherence (0-1)**: Semantic similarity between original and current goal understanding
2. **Constraint Recall (0-1)**: Percentage of constraints the agent remembers
3. **Compression Ratio**: Size reduction achieved (lower is better compression)

## Requirements

- Python >= 3.9
- Rust toolchain (for building sfhm-rs)
- maturin (`pip install maturin`)

## License

Apache-2.0 - See [LICENSE](LICENSE) for details.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
