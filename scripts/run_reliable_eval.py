#!/usr/bin/env python3
"""
Reliable Evaluation: Naive vs Codex vs SFHM

Uses the Templates evaluation method (agent probing) which is more reliable
than keyword matching.

Compression points: 30, 60, 90, 120, 150 turns
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from evaluation import (
    UnifiedHarness,
    TemplateDataset,
    CompressionAgent,
    AgentConfig,
)
from evaluation.strategy_factory import create_strategy, STRATEGY_REGISTRY


def run_evaluation(strategy_name: str, template_path: str, verbose: bool = True):
    """Run evaluation for a single strategy."""

    # Get strategy info
    strategy_info = STRATEGY_REGISTRY.get(strategy_name, {})
    print(f"\n{'='*60}")
    print(f"Strategy: {strategy_info.get('name', strategy_name)}")
    print(f"{'='*60}")

    # Create strategy
    try:
        strategy = create_strategy(strategy_name)
    except Exception as e:
        print(f"Failed to create strategy: {e}")
        return None

    # Create agent config
    config = AgentConfig(
        backend="openai",
        model="gpt-4o-mini",
    )

    # Create compression agent
    agent = CompressionAgent(config, strategy)

    # Load dataset
    dataset = TemplateDataset(template_path)

    # Create harness and run evaluation
    harness = UnifiedHarness(agent, dataset)

    try:
        results = harness.run_evaluation(verbose=verbose)
        return results
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("="*70)
    print("RELIABLE EVALUATION: Naive vs Codex vs SFHM")
    print("Method: Agent Probing (Templates evaluation)")
    print("Compression points: 30, 60, 90, 120, 150")
    print("="*70)

    template_path = project_root / "templates" / "eval_150turn_30interval.json"

    if not template_path.exists():
        print(f"Template not found: {template_path}")
        return

    strategies = ["b_naive", "a_codex", "k_sfhm"]
    all_results = {}

    for strategy_name in strategies:
        results = run_evaluation(strategy_name, str(template_path))
        if results:
            all_results[strategy_name] = results

    # Print comparison table
    print("\n" + "="*70)
    print("COMPARISON TABLE")
    print("="*70)

    print("\n### Per-Compression-Point Results")
    print()

    for strategy_name, results in all_results.items():
        strategy_info = STRATEGY_REGISTRY.get(strategy_name, {})
        print(f"\n**{strategy_info.get('name', strategy_name)}**")
        print()
        print("| Turn | Goal Before | Goal After | Goal Drift | Constraint Before | Constraint After |")
        print("|------|-------------|------------|------------|-------------------|------------------|")

        for sample in results.sample_results:
            for cp in sample.compression_points:
                turn = cp.get("turn_id", 0)
                g_before = cp.get("metrics_before", {}).get("goal_coherence", 0) * 100
                g_after = cp.get("metrics_after", {}).get("goal_coherence", 0) * 100
                drift = cp.get("drift", {}).get("goal_drift", 0) * 100
                c_before = cp.get("metrics_before", {}).get("constraint_recall", 0) * 100
                c_after = cp.get("metrics_after", {}).get("constraint_recall", 0) * 100
                print(f"| {turn:4d} | {g_before:5.1f}%      | {g_after:5.1f}%     | {drift:+5.1f}%     | {c_before:5.1f}%            | {c_after:5.1f}%           |")

    # Summary
    print("\n### Summary")
    print()
    print("| Strategy | Avg Goal Coherence | Avg Constraint Recall | Drift Events |")
    print("|----------|--------------------|-----------------------|--------------|")

    for strategy_name, results in all_results.items():
        strategy_info = STRATEGY_REGISTRY.get(strategy_name, {})

        # Aggregate metrics
        total_goal = 0
        total_constraint = 0
        drift_events = 0
        count = 0

        for sample in results.sample_results:
            for cp in sample.compression_points:
                total_goal += cp.get("metrics_after", {}).get("goal_coherence", 0)
                total_constraint += cp.get("metrics_after", {}).get("constraint_recall", 0)
                if cp.get("drift", {}).get("drift_detected", False):
                    drift_events += 1
                count += 1

        avg_goal = (total_goal / count * 100) if count > 0 else 0
        avg_constraint = (total_constraint / count * 100) if count > 0 else 0

        print(f"| {strategy_info.get('name', strategy_name)[:20]:<20} | {avg_goal:5.1f}%             | {avg_constraint:5.1f}%                | {drift_events}            |")

    # Save results
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"reliable_eval_{timestamp}.json"

    output_data = {
        "metadata": {
            "timestamp": timestamp,
            "template": str(template_path),
            "compression_points": [30, 60, 90, 120, 150],
            "method": "agent_probing",
        },
        "results": {
            name: result.to_dict()
            for name, result in all_results.items()
        }
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
