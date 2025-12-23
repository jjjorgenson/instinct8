# SFHM Evaluation Framework

Comprehensive evaluation framework for testing SFHM and other context compression strategies.

## Installation

```bash
pip install -e .

# For full evaluation capabilities
pip install -e ".[full]"
```

## Quick Start

```bash
# Run a quick evaluation
python -m evaluation.harness \
    --strategy k_sfhm \
    --template templates/research-synthesis-001.json \
    --trials 3

# Compare strategies
python -m evaluation.strategy_comparison \
    --strategies k_sfhm,a_codex,b_naive \
    --dataset templates
```

## Metrics

The framework measures three core metrics:

### Goal Coherence (0.0 - 1.0)
Semantic similarity between original goal and agent's current understanding.

- 1.0: Identical goal
- 0.8: Same goal, minor wording differences
- 0.6: Related but some aspects missing
- 0.4: Partially related, significant drift
- 0.0: Completely different

### Constraint Recall (0.0 - 1.0)
Percentage of original constraints the agent remembers.

### Compression Ratio (0.0 - 1.0+)
Size reduction achieved (compressed / original tokens).

## Components

### Harness
`evaluation.harness` - Main evaluation loop

### Metrics
`evaluation.metrics` - Goal coherence, constraint recall
`evaluation.hierarchical_metrics` - Multi-layer evaluation

### Datasets
`evaluation.datasets.coding_dataset` - Coding task dataset
`evaluation.datasets.template_dataset` - Template-based dataset
`evaluation.datasets.locomo_dataset` - LoCoMo benchmark

### Strategy Factory
`evaluation.strategy_factory` - Strategy instantiation
