#!/usr/bin/env python3
"""
Turn-by-Turn Strategy Comparison: SFHM vs Codex Baseline vs Naive

Generates per-turn metrics at 30, 60, 90, 120 turns for visualization.
Uses fast string matching metrics (no API keys required).
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(line_buffering=True)

# Import strategies
from strategies.strategy_k_sfhm import StrategyK_SFHM
from evaluation.strategy_factory import create_strategy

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


def run_strategy_at_turns(strategy, template: Dict[str, Any], turn_points: List[int]) -> List[Dict[str, Any]]:
    """Run a strategy and measure at specific turn points."""
    setup = template.get("initial_setup", {})
    goal = setup.get("original_goal", "")
    constraints = setup.get("hard_constraints", [])
    turns = template.get("turns", [])

    # Initialize strategy
    if hasattr(strategy, 'reset'):
        strategy.reset()
    strategy.initialize(goal, constraints)

    results = []

    # Add turn 0 (baseline)
    results.append({
        "turn": 0,
        "goal_coherence": 1.0,
        "constraint_recall": 1.0,
        "tokens": 0,
        "compression_ratio": 1.0,
    })

    for turn_point in turn_points:
        if turn_point > len(turns):
            continue

        context = turns[:turn_point]
        tokens_before = sum(len(t.get("content", "")) // 4 for t in context)

        try:
            # Compress at this turn point
            compressed = strategy.compress(context, turn_point)
            tokens_after = len(compressed) // 4

            # Measure metrics
            goal_coherence = measure_goal_coherence_fast(goal, compressed)
            constraint_recall = measure_constraint_recall_fast(constraints, compressed)

            results.append({
                "turn": turn_point,
                "goal_coherence": goal_coherence,
                "constraint_recall": constraint_recall,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "compression_ratio": tokens_after / max(tokens_before, 1),
            })
        except Exception as e:
            print(f"    Error at turn {turn_point}: {e}")
            results.append({
                "turn": turn_point,
                "goal_coherence": 0.0,
                "constraint_recall": 0.0,
                "error": str(e),
            })

    return results


def main():
    print("=" * 70)
    print("Turn-by-Turn Comparison: SFHM vs Codex Baseline vs Naive")
    print("=" * 70)
    print()

    # Measurement points
    turn_points = [30, 60, 90, 120]

    # Load templates with enough turns
    templates_dir = Path(__file__).parent.parent / "templates"
    templates = []

    # Look for templates with 120+ turns
    for template_file in sorted(templates_dir.glob("*.json")):
        try:
            template = load_template(template_file)
            num_turns = len(template.get("turns", []))
            if num_turns >= 120:
                templates.append(template)
                print(f"Loaded: {template.get('template_id', template_file.name)} ({num_turns} turns)")
        except Exception as e:
            pass

    if not templates:
        print("No templates with 120+ turns found. Using available templates...")
        for template_file in sorted(templates_dir.glob("*8k*.json"))[:3]:
            try:
                templates.append(load_template(template_file))
                print(f"Loaded: {template.get('template_id', template_file.name)}")
            except Exception as e:
                print(f"Warning: Failed to load {template_file}: {e}")

    print(f"\nTotal templates: {len(templates)}")
    print()

    # Create strategies
    strategies = {}

    print("Initializing strategies...")

    # SFHM (K)
    try:
        strategies["k_sfhm"] = StrategyK_SFHM(context_window=128000)
        print("  ✓ k_sfhm (SFHM)")
    except Exception as e:
        print(f"  ✗ k_sfhm: {e}")

    # Codex Baseline (A)
    try:
        strategies["a_codex"] = create_strategy("a_codex")
        print("  ✓ a_codex (Codex Baseline)")
    except Exception as e:
        print(f"  ✗ a_codex: {e}")

    # Naive (B)
    try:
        strategies["b_naive"] = create_strategy("b_naive")
        print("  ✓ b_naive (Naive)")
    except Exception as e:
        print(f"  ✗ b_naive: {e}")

    print()

    # Run comparison
    all_results = {}

    for name, strategy in strategies.items():
        print(f"Running {name}...")
        strategy_results = []

        for template in templates:
            template_id = template.get("template_id", "unknown")
            print(f"  Template: {template_id}")

            results = run_strategy_at_turns(strategy, template, turn_points)
            strategy_results.append({
                "template": template_id,
                "results": results,
            })

            # Print per-turn results
            for r in results:
                if r["turn"] > 0:
                    print(f"    Turn {r['turn']:3d}: Goal={r['goal_coherence']*100:5.1f}% Constraint={r['constraint_recall']*100:5.1f}%")

        all_results[name] = strategy_results
        print()

    # Generate summary table
    print("=" * 70)
    print("SUMMARY TABLE FOR VISUALIZATION")
    print("=" * 70)
    print()

    # Aggregate by turn
    summary_by_turn = {turn: {} for turn in [0] + turn_points}

    for strategy_name, strategy_results in all_results.items():
        for turn in [0] + turn_points:
            goals = []
            constraints = []

            for template_result in strategy_results:
                for r in template_result["results"]:
                    if r["turn"] == turn and "error" not in r:
                        goals.append(r["goal_coherence"])
                        constraints.append(r["constraint_recall"])

            if goals:
                summary_by_turn[turn][strategy_name] = {
                    "goal_coherence": sum(goals) / len(goals),
                    "constraint_recall": sum(constraints) / len(constraints),
                }

    # Print markdown table
    print("### Goal Coherence by Turn")
    print()
    print("| Turn | Naive (B) | Codex Baseline (A) | SFHM (K) |")
    print("|------|-----------|-------------------|----------|")

    for turn in [0] + turn_points:
        naive = summary_by_turn[turn].get("b_naive", {}).get("goal_coherence", 0) * 100
        codex = summary_by_turn[turn].get("a_codex", {}).get("goal_coherence", 0) * 100
        sfhm = summary_by_turn[turn].get("k_sfhm", {}).get("goal_coherence", 0) * 100
        print(f"| {turn:4d} | {naive:5.1f}%    | {codex:5.1f}%            | {sfhm:5.1f}%   |")

    print()
    print("### Constraint Recall by Turn")
    print()
    print("| Turn | Naive (B) | Codex Baseline (A) | SFHM (K) |")
    print("|------|-----------|-------------------|----------|")

    for turn in [0] + turn_points:
        naive = summary_by_turn[turn].get("b_naive", {}).get("constraint_recall", 0) * 100
        codex = summary_by_turn[turn].get("a_codex", {}).get("constraint_recall", 0) * 100
        sfhm = summary_by_turn[turn].get("k_sfhm", {}).get("constraint_recall", 0) * 100
        print(f"| {turn:4d} | {naive:5.1f}%    | {codex:5.1f}%            | {sfhm:5.1f}%   |")

    # Save results
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"turn_comparison_{timestamp}.json"

    output_data = {
        "metadata": {
            "timestamp": timestamp,
            "turn_points": [0] + turn_points,
            "strategies": list(strategies.keys()),
            "num_templates": len(templates),
        },
        "raw_results": all_results,
        "summary_by_turn": {str(k): v for k, v in summary_by_turn.items()},
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print()
    print(f"Results saved to: {output_file}")

    # Print CSV format for easy charting
    print()
    print("=" * 70)
    print("CSV FORMAT FOR CHARTING")
    print("=" * 70)
    print()
    print("Turn,Naive_Goal,Codex_Goal,SFHM_Goal,Naive_Constraint,Codex_Constraint,SFHM_Constraint")

    for turn in [0] + turn_points:
        naive_g = summary_by_turn[turn].get("b_naive", {}).get("goal_coherence", 0) * 100
        codex_g = summary_by_turn[turn].get("a_codex", {}).get("goal_coherence", 0) * 100
        sfhm_g = summary_by_turn[turn].get("k_sfhm", {}).get("goal_coherence", 0) * 100
        naive_c = summary_by_turn[turn].get("b_naive", {}).get("constraint_recall", 0) * 100
        codex_c = summary_by_turn[turn].get("a_codex", {}).get("constraint_recall", 0) * 100
        sfhm_c = summary_by_turn[turn].get("k_sfhm", {}).get("constraint_recall", 0) * 100
        print(f"{turn},{naive_g:.1f},{codex_g:.1f},{sfhm_g:.1f},{naive_c:.1f},{codex_c:.1f},{sfhm_c:.1f}")


if __name__ == "__main__":
    main()
