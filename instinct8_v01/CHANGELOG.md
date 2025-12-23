# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-12-17

### Added

- Initial release of SFHM (Salience-First Hierarchical Memory)
- 5-layer hierarchical memory architecture:
  - L1 TaskIntent: Protected goals and constraints (10% budget)
  - L2 SalienceCore: Agent-as-Judge extracted items (25% budget)
  - L3 CodeGraph: Structured code knowledge (15% budget)
  - L4 WorkStream: Active context and recent turns (20% budget)
  - L5 Episodes: Compressed history (30% budget)
- Agent-as-Judge salience scoring for intelligent extraction
- Python memory backend (`sfhm-py`)
- Rust backend for performance (`sfhm-rs`) with PyO3 bindings
- Comprehensive evaluation framework
- Support for multiple compression strategies (A-K)
- Conversation templates for benchmarking
- Metrics: Goal Coherence, Constraint Recall, Compression Ratio

### Performance

- 100% goal coherence through 120+ turns
- 100% constraint recall maintained
- Compression ratios as low as 1.7% at 120 turns
- Supports unlimited conversation length through automatic summarization

### Documentation

- Quick start guide
- Architecture overview
- Evaluation guide
- API reference
