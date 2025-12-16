#!/usr/bin/env python3
"""Quick SFHM test - validate strategy works without full benchmark."""

import sys
import os
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

print("=== SFHM Quick Validation Test ===")
print()

# Check API key
api_key = os.environ.get("OPENAI_API_KEY", "")
print(f"OPENAI_API_KEY: {'✓ Set' if api_key else '✗ Missing'}")
print()

# Test imports
print("Testing imports...")
try:
    from strategies.strategy_k_sfhm import StrategyK_SFHM, PYTHON_BACKEND_AVAILABLE, RUST_BACKEND_AVAILABLE
    print(f"  Strategy K: ✓ Imported")
    print(f"  Python backend: {'✓ Available' if PYTHON_BACKEND_AVAILABLE else '✗ Not available'}")
    print(f"  Rust backend: {'✓ Available' if RUST_BACKEND_AVAILABLE else '✗ Not available'}")
except Exception as e:
    print(f"  Strategy K: ✗ Failed - {e}")
    sys.exit(1)

try:
    from evaluation.strategy_factory import create_strategy, STRATEGY_REGISTRY
    print(f"  Strategy factory: ✓ Imported")
except Exception as e:
    print(f"  Strategy factory: ✗ Failed - {e}")
    sys.exit(1)

print()

# Test data
GOAL = "Build a REST API for user authentication"
CONSTRAINTS = ["Must use Python", "Must use JWT tokens", "Must support OAuth2"]
TURNS = [
    {"id": 1, "role": "user", "content": "I need help creating an authentication API with login and logout endpoints."},
    {"id": 2, "role": "assistant", "content": "I'll create a REST API using FastAPI with JWT authentication. Let me set up the project structure."},
    {"id": 3, "role": "user", "content": "Great, what dependencies do we need?"},
    {"id": 4, "role": "assistant", "content": "We'll need fastapi, python-jose for JWT handling, and passlib for password hashing."},
]

print("=== Testing Strategy K (SFHM) ===")
print()

# Create strategy
print("Creating Strategy K...")
try:
    strategy_k = StrategyK_SFHM(context_window=128000)
    print(f"  Name: {strategy_k.name()}")
except Exception as e:
    print(f"  ✗ Failed: {e}")
    sys.exit(1)

# Initialize
print("Initializing with goal and constraints...")
strategy_k.initialize(GOAL, CONSTRAINTS)
print("  ✓ Initialized")

# Compress
print("Compressing 4 turns...")
try:
    compressed_k = strategy_k.compress(TURNS, len(TURNS))
    print(f"  ✓ Compressed to {len(compressed_k)} chars")
except Exception as e:
    print(f"  ✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Check goal preservation
print("Checking goal preservation...")
goal_preserved = GOAL in compressed_k
print(f"  Goal in output: {'✓ Yes' if goal_preserved else '✗ No'}")

# Check constraint preservation
print("Checking constraint preservation...")
constraints_found = sum(1 for c in CONSTRAINTS if c in compressed_k)
print(f"  Constraints found: {constraints_found}/{len(CONSTRAINTS)}")

print()
print("=== Compressed Context Preview ===")
print(compressed_k[:1000])
print("...")
print()

# Test Strategy A for comparison
print("=== Testing Strategy A (Baseline) for comparison ===")
print()

try:
    from strategies import StrategyA_CodexCheckpoint
    print("Creating Strategy A...")
    strategy_a = StrategyA_CodexCheckpoint(system_prompt="", backend="openai")
    print(f"  Name: {strategy_a.name()}")

    strategy_a.initialize(GOAL, CONSTRAINTS)
    print("  ✓ Initialized")

    compressed_a = strategy_a.compress(TURNS, len(TURNS))
    print(f"  ✓ Compressed to {len(compressed_a)} chars")

    goal_preserved_a = GOAL in compressed_a or "authentication" in compressed_a.lower()
    print(f"  Goal in output: {'✓ Yes' if goal_preserved_a else '✗ No'}")

except Exception as e:
    print(f"  Strategy A: ✗ Failed - {e}")

print()
print("=== Summary ===")
print(f"Strategy K (SFHM): {'✓ Working' if goal_preserved else '✗ Issues'}")
print(f"  - Goal preserved: {goal_preserved}")
print(f"  - Constraints: {constraints_found}/{len(CONSTRAINTS)}")
print(f"  - Output length: {len(compressed_k)} chars")
print()
print("Test complete!")
