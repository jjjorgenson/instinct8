# sfhm-rs

High-performance Rust backend for SFHM (Salience-First Hierarchical Memory).

## Workspace Structure

```
sfhm-rs/
├── sfhm-core/     # Core library (5-layer implementation)
├── sfhm-cli/      # CLI tool
└── sfhm-py/       # Python bindings (PyO3)
```

## Building

### Prerequisites

- Rust 1.70+ (install via [rustup](https://rustup.rs))
- Python 3.9+ (for PyO3 bindings)
- maturin (for building Python wheels)

### Build Steps

```bash
# Build all crates
cargo build --release

# Build Python bindings
pip install maturin
maturin develop --release
```

## Usage

### From Python (recommended)

```python
from sfhm_py import SFHMStrategy

# Create and initialize strategy
strategy = SFHMStrategy(context_window=128000)
strategy.initialize(
    original_goal="Build a REST API",
    constraints=["Use Python 3.9+", "Include authentication"]
)

# Compress context
compressed = strategy.compress(conversation_turns, trigger_point=50)

# Get statistics
stats = strategy.get_stats()
```

### Low-level API

```python
from sfhm_py import SFHMMemoryManager

manager = SFHMMemoryManager(context_window=128000)
manager.initialize("Build a REST API", ["Use Python 3.9+"])

manager.ingest_turn({"role": "user", "content": "Let's start..."})
context = manager.build_context()
```

### From Rust

```rust
use sfhm_core::{MemoryManager, MemoryConfig};

let config = MemoryConfig::default();
let mut manager = MemoryManager::new(config);
manager.initialize("Build a REST API", vec!["Use Python 3.9+".to_string()]);

manager.ingest_turn(Turn {
    role: Role::User,
    content: "Let's start...".to_string(),
    ..Default::default()
});

let context = manager.build_context(None)?;
```

## Crates

### sfhm-core

Core library implementing the 5-layer hierarchy:
- L1 TaskIntent - Protected goals and constraints (NEVER compressed)
- L2 SalienceCore - Agent-as-Judge extracted items
- L3 CodeGraph - Structured code knowledge
- L4 WorkStream - Active context and recent turns
- L5 Episodes - Compressed history

### sfhm-cli

Command-line interface for SFHM operations.

### sfhm-py

Python bindings using PyO3. Exports:
- `SFHMStrategy` - Main strategy class for compression
- `SFHMMemoryManager` - Low-level memory manager

## Performance

The Rust backend provides significant performance improvements:
- 10-50x faster token counting
- Lower memory footprint
- Efficient compression operations
