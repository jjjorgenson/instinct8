#!/usr/bin/env python3
"""
Fast Strategy Comparison - SFHM vs Baseline

Uses simple string matching instead of LLM-based metrics for speed.
Provides approximate comparison without API calls.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(line_buffering=True)

print("=" * 70)
print("SFHM vs Baseline - Fast Comparison")
print("=" * 70)
print()

# Import strategies
from strategies.strategy_k_sfhm import StrategyK_SFHM

def measure_goal_coherence_fast(original_goal: str, output: str) -> float:
    """Fast goal coherence check using string matching."""
    if not original_goal or not output:
        return 0.0

    # Check if exact goal is present
    if original_goal in output:
        return 1.0

    # Check keyword overlap
    goal_words = set(original_goal.lower().split())
    output_lower = output.lower()
    found = sum(1 for w in goal_words if w in output_lower)

    return found / len(goal_words) if goal_words else 0.0


def measure_constraint_recall_fast(constraints: List[str], output: str) -> float:
    """Fast constraint recall using string matching."""
    if not constraints:
        return 1.0

    found = 0
    for constraint in constraints:
        if constraint in output:
            found += 1
        else:
            # Check keyword overlap
            words = constraint.lower().split()
            if sum(1 for w in words if w in output.lower()) >= len(words) * 0.7:
                found += 1

    return found / len(constraints)


def load_template(path: Path) -> Dict[str, Any]:
    """Load a test template."""
    with open(path) as f:
        return json.load(f)


def run_strategy_on_template(strategy, template: Dict[str, Any]) -> Dict[str, Any]:
    """Run a strategy on a template and measure performance."""
    setup = template.get("initial_setup", {})
    goal = setup.get("original_goal", "")
    constraints = setup.get("hard_constraints", [])
    turns = template.get("turns", [])

    # Find compression points
    compression_points = [
        i for i, turn in enumerate(turns)
        if turn.get("is_compression_point", False)
    ]

    if not compression_points:
        compression_points = [len(turns)]

    # Initialize
    strategy.reset() if hasattr(strategy, 'reset') else None
    strategy.initialize(goal, constraints)

    results = []

    for cp in compression_points[:2]:  # Limit to first 2 compression points
        context_before = turns[:cp]
        tokens_before = sum(len(t.get("content", "")) // 4 for t in context_before)

        # Compress
        compressed = strategy.compress(context_before, cp)
        tokens_after = len(compressed) // 4

        # Measure
        goal_coherence = measure_goal_coherence_fast(goal, compressed)
        constraint_recall = measure_constraint_recall_fast(constraints, compressed)

        results.append({
            "turn": cp,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "compression_ratio": tokens_after / max(tokens_before, 1),
            "goal_coherence": goal_coherence,
            "constraint_recall": constraint_recall,
        })

    return {
        "template": template.get("template_id", "unknown"),
        "results": results,
    }


def main():
    # Load templates
    templates_dir = Path(__file__).parent.parent / "templates"
    templates = []

    for template_file in sorted(templates_dir.glob("*.json"))[:5]:  # First 5 templates
        try:
            templates.append(load_template(template_file))
        except Exception as e:
            print(f"Warning: Failed to load {template_file}: {e}")

    print(f"Loaded {len(templates)} templates")
    print()

    # Create strategies - import all available
    from evaluation.strategy_factory import STRATEGY_REGISTRY, create_strategy, get_all_strategy_names

    strategies = {}

    # Always include SFHM first
    strategies["k_sfhm"] = StrategyK_SFHM(context_window=128000)

    # Add other strategies
    for name in get_all_strategy_names():
        if name == "k_sfhm":
            continue
        try:
            info = STRATEGY_REGISTRY.get(name, {})
            if info.get("available", True) and info.get("class") is not None:
                strategies[name] = create_strategy(name)
                print(f"  Added {name}: {info.get('name', name)}")
        except Exception as e:
            print(f"  Skipped {name}: {e}")

    # Run comparison
    all_results = {}

    for name, strategy in strategies.items():
        print(f"Running {name}...")
        strategy_results = []

        for template in templates:
            template_id = template.get("template_id", template.get("_filename", "unknown"))
            print(f"  - {template_id}")

            try:
                result = run_strategy_on_template(strategy, template)
                strategy_results.append(result)
            except Exception as e:
                print(f"    Error: {e}")

        all_results[name] = strategy_results
        print()

    # Compute aggregates
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print()
    print(f"{'Strategy':<20} {'Goal Coh.':<12} {'Constraint':<12} {'Compress':<12}")
    print("-" * 60)

    # Target thresholds
    targets = {
        "goal_coherence": 0.99,
        "constraint_recall": 1.00,
    }
    print(f"{'[TARGET]':<20} {'>= 99%':<12} {'= 100%':<12} {'':<12}")
    print("-" * 60)

    summary = {}
    for name, results in all_results.items():
        all_goal = []
        all_constraint = []
        all_ratio = []

        for template_result in results:
            for r in template_result["results"]:
                all_goal.append(r["goal_coherence"])
                all_constraint.append(r["constraint_recall"])
                all_ratio.append(r["compression_ratio"])

        if all_goal:
            avg_goal = sum(all_goal) / len(all_goal)
            avg_constraint = sum(all_constraint) / len(all_constraint)
            avg_ratio = sum(all_ratio) / len(all_ratio)

            goal_check = "✓" if avg_goal >= targets["goal_coherence"] else "✗"
            const_check = "✓" if avg_constraint >= targets["constraint_recall"] else "✗"

            prefix = ">> " if "sfhm" in name else "   "
            print(f"{prefix}{name:<17} {avg_goal*100:>5.1f}% {goal_check:<5} {avg_constraint*100:>5.1f}% {const_check:<5} {avg_ratio*100:>5.1f}%")

            summary[name] = {
                "goal_coherence": avg_goal,
                "constraint_recall": avg_constraint,
                "compression_ratio": avg_ratio,
            }

    print("-" * 60)
    print()

    # Comparison
    if "k_sfhm" in summary and "a_baseline" in summary:
        sfhm = summary["k_sfhm"]
        baseline = summary["a_baseline"]

        print("SFHM vs Baseline:")
        goal_diff = (sfhm["goal_coherence"] - baseline["goal_coherence"]) * 100
        const_diff = (sfhm["constraint_recall"] - baseline["constraint_recall"]) * 100

        print(f"  Goal Coherence:    {sfhm['goal_coherence']*100:.1f}% vs {baseline['goal_coherence']*100:.1f}% "
              f"({'+' if goal_diff >= 0 else ''}{goal_diff:.1f}%)")
        print(f"  Constraint Recall: {sfhm['constraint_recall']*100:.1f}% vs {baseline['constraint_recall']*100:.1f}% "
              f"({'+' if const_diff >= 0 else ''}{const_diff:.1f}%)")
        print()

        if sfhm["goal_coherence"] >= targets["goal_coherence"] and sfhm["constraint_recall"] >= targets["constraint_recall"]:
            print("✓ SFHM meets target thresholds!")
        else:
            print("✗ SFHM does not meet all target thresholds")

    print()
    print("Note: This is a fast test using string matching metrics.")
    print("Run the full benchmark with LLM-based metrics for accurate evaluation.")


if __name__ == "__main__":
    main()
