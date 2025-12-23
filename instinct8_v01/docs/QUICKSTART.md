# Quick Start Guide

Get started with SFHM in under 5 minutes.

## Installation

### Basic Installation

```bash
cd instinct8_v01

# Install core strategy
pip install -e sfhm-core

# Install Python backend
pip install -e sfhm-py

# Install evaluation framework (optional)
pip install -e evaluation
```

### Full Installation with Rust Backend

```bash
# Install Rust (if not already installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install maturin
pip install maturin

# Build Rust backend
cd sfhm-rs
maturin develop --release
cd ..

# Install Python packages
pip install -e sfhm-core
pip install -e sfhm-py
```

## Environment Setup

Set your API keys:

```bash
export OPENAI_API_KEY="sk-..."      # For salience extraction
export ANTHROPIC_API_KEY="..."      # For evaluation metrics
```

## Basic Usage

### Python API

```python
from sfhm import SFHMStrategy

# Initialize
strategy = SFHMStrategy(context_window=128000)
strategy.initialize(
    original_goal="Build a REST API for user management",
    constraints=[
        "Must use Python 3.9+",
        "Must include JWT authentication",
        "Must have 90% test coverage",
    ]
)

# Simulate conversation turns
turns = [
    {"id": 1, "role": "user", "content": "Let's start building the API"},
    {"id": 2, "role": "assistant", "content": "I'll help you create a REST API..."},
    # ... more turns
]

# Compress when context fills up
compressed = strategy.compress(turns, trigger_point=len(turns))

# Get stats
stats = strategy.get_stats()
print(f"Total tokens: {stats.get('total_tokens', 0)}")
```

### Command Line

```bash
# Show info
sfhm info

# Compress a conversation
sfhm compress --input conversation.json --output compressed.json

# Run evaluation
sfhm eval --strategy k_sfhm --template templates/research-synthesis-001.json
```

## Running Evaluations

### Quick Test

```bash
python scripts/quick_sfhm_test.py
```

### Full Evaluation

```bash
# Using make
make eval-quick

# Using Python directly
python -m evaluation.harness \
    --strategy k_sfhm \
    --template templates/research-synthesis-001.json \
    --trials 3
```

## Project Structure

```
instinct8_v01/
├── sfhm-core/          # Core strategy (what you import)
├── sfhm-py/            # Python backend (5-layer memory)
├── sfhm-rs/            # Rust backend (optional, faster)
├── evaluation/         # Evaluation framework
├── templates/          # Test conversation templates
├── tests/              # Test suite
└── docs/               # Documentation
```

## Next Steps

- Read [Architecture Overview](ARCHITECTURE.md)
- Explore [API Reference](API.md)
- Run [Evaluation Guide](EVALUATION.md)
