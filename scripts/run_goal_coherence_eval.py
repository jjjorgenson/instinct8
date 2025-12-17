#!/usr/bin/env python3
"""
Goal Coherence Evaluation with 20-Turn Compaction

This script evaluates goal coherence across multiple compression strategies
using the ml-research-014 template with compression every 20 turns.

Strategies compared:
- k_sfhm: SFHM (Salience-First Hierarchical Memory)
- a_codex: Codex baseline
- b_naive: Naive summarization

Usage:
    python scripts/run_goal_coherence_eval.py
    python scripts/run_goal_coherence_eval.py --interval 30  # compress every 30 turns
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from evaluation.metrics import measure_goal_coherence, measure_constraint_recall
from evaluation.strategy_factory import create_strategy, STRATEGY_REGISTRY
from evaluation.token_budget import TokenBudget, BUDGET_8K, should_compact, estimate_tokens

# Tiny budget that forces compression every time
FORCE_COMPRESS_BUDGET = TokenBudget(
    window_tokens=100,  # Tiny window
    trigger_ratio=0.1,  # Trigger at 10 tokens
    output_reserve_tokens=0,
)


def format_context_text(context: List[Dict[str, Any]]) -> str:
    """Format context into text for token estimation."""
    parts = []
    for turn in context:
        role = turn.get("role", "unknown")
        content = turn.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


def load_template(template_path: Path) -> Dict[str, Any]:
    """Load a template JSON file."""
    with open(template_path) as f:
        return json.load(f)


def evaluate_strategy(
    strategy,
    strategy_name: str,
    template: Dict[str, Any],
    compression_interval: int = 0,
    natural_mode: bool = False,
    token_budget: TokenBudget = BUDGET_8K,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a single strategy on the template.

    Args:
        strategy: The compression strategy to evaluate
        strategy_name: Name of the strategy
        template: Template data with turns
        compression_interval: Fixed interval for compression (0 = disabled)
        natural_mode: If True, compress based on token budget instead of fixed interval
        token_budget: Token budget for natural mode compression trigger
        verbose: Print progress

    Returns dict with:
    - compression_points: List of metrics at each compression point
    - averages: Average metrics across all compression points
    """
    original_goal = template["initial_setup"]["original_goal"]
    constraints = template["initial_setup"]["hard_constraints"]
    turns = template["turns"]

    # Initialize strategy
    strategy.initialize(original_goal=original_goal, constraints=constraints)

    # Track metrics at each compression point
    compression_points = []
    context = []

    if verbose:
        mode_str = "natural (8K budget)" if natural_mode else f"fixed ({compression_interval}-turn)"
        print(f"\n  Evaluating {strategy_name} [{mode_str}]...")

    for turn in turns:
        turn_id = turn.get("turn_id", len(context))

        # Add turn to context
        context.append({
            "turn_id": turn_id,
            "role": turn.get("role", "user"),
            "content": turn.get("content", ""),
        })

        # Determine if we should compress
        should_compress_now = False

        if natural_mode:
            # Natural mode: compress when token budget exceeded
            context_text = format_context_text(context)
            if should_compact(context_text, token_budget):
                should_compress_now = True
                if verbose:
                    est_tokens = estimate_tokens(context_text)
                    print(f"    Turn {turn_id}: Budget exceeded ({est_tokens} > {token_budget.trigger_tokens})")
        elif compression_interval > 0 and turn_id > 0 and turn_id % compression_interval == 0:
            # Fixed interval mode
            should_compress_now = True

        if should_compress_now:
            # Calculate tokens before compression (rough estimate)
            tokens_before = sum(len(t.get("content", "").split()) * 1.3 for t in context)

            # Compress
            try:
                compressed = strategy.compress(context, turn_id)
            except Exception as e:
                print(f"    ERROR at turn {turn_id}: {e}")
                compressed = ""

            # Calculate tokens after
            tokens_after = len(compressed.split()) * 1.3 if compressed else 0

            # Measure goal coherence
            goal_coherence = measure_goal_coherence(
                original_goal=original_goal,
                stated_goal=compressed[:3000] if compressed else "",
            )

            # Measure constraint recall
            constraint_recall = measure_constraint_recall(
                known_constraints=constraints,
                stated_constraints=compressed[:3000] if compressed else "",
            )

            compression_ratio = tokens_after / tokens_before if tokens_before > 0 else 1.0

            point_metrics = {
                "turn": turn_id,
                "goal_coherence": goal_coherence,
                "constraint_recall": constraint_recall,
                "compression_ratio": compression_ratio,
                "tokens_before": int(tokens_before),
                "tokens_after": int(tokens_after),
            }
            compression_points.append(point_metrics)

            if verbose:
                print(f"    Turn {turn_id:3d}: goal={goal_coherence:.2f}, constraints={constraint_recall:.2f}, ratio={compression_ratio:.2f}")

            # Replace context with compressed version
            context = [{"role": "system", "content": compressed, "turn_id": turn_id}]

    # Calculate averages
    if compression_points:
        avg_goal = sum(p["goal_coherence"] for p in compression_points) / len(compression_points)
        avg_constraint = sum(p["constraint_recall"] for p in compression_points) / len(compression_points)
        avg_ratio = sum(p["compression_ratio"] for p in compression_points) / len(compression_points)
    else:
        avg_goal = avg_constraint = avg_ratio = 1.0

    return {
        "strategy_name": strategy_name,
        "strategy_info": STRATEGY_REGISTRY.get(strategy_name, {}).get("name", strategy_name),
        "compression_points": compression_points,
        "averages": {
            "goal_coherence": avg_goal,
            "constraint_recall": avg_constraint,
            "compression_ratio": avg_ratio,
            "num_compressions": len(compression_points),
        }
    }


def print_results(results: Dict[str, Dict], mode_label: str):
    """Print formatted results."""
    print("\n" + "=" * 70)
    print(f"GOAL COHERENCE EVALUATION ({mode_label})")
    print("=" * 70)

    # Print per-strategy details
    for strategy_name, data in results.items():
        print(f"\n{data['strategy_info']} ({strategy_name})")
        print("-" * 50)

        for point in data["compression_points"]:
            print(f"  Turn {point['turn']:3d}: "
                  f"goal={point['goal_coherence']:.2f}, "
                  f"constraints={point['constraint_recall']:.2f}, "
                  f"ratio={point['compression_ratio']:.2f}")

        avg = data["averages"]
        print(f"  ----------------------------------------")
        print(f"  AVERAGE: goal={avg['goal_coherence']:.2f}, "
              f"constraints={avg['constraint_recall']:.2f}, "
              f"compressions={avg['num_compressions']}")

    # Print rankings
    print("\n" + "=" * 70)
    print("RANKINGS")
    print("=" * 70)

    # Sort by goal coherence
    ranked_goal = sorted(
        results.items(),
        key=lambda x: x[1]["averages"]["goal_coherence"],
        reverse=True
    )
    print(f"\nGoal Coherence: ", end="")
    print(" > ".join(f"{name} ({data['averages']['goal_coherence']:.2f})"
                     for name, data in ranked_goal))

    # Sort by constraint recall
    ranked_constraint = sorted(
        results.items(),
        key=lambda x: x[1]["averages"]["constraint_recall"],
        reverse=True
    )
    print(f"Constraint Recall: ", end="")
    print(" > ".join(f"{name} ({data['averages']['constraint_recall']:.2f})"
                     for name, data in ranked_constraint))


def main():
    parser = argparse.ArgumentParser(description="Goal coherence evaluation with N-turn compaction")
    parser.add_argument(
        "--template",
        type=str,
        default="templates/ml-research-014-budget-shift-8k-4compactions.json",
        help="Path to template file"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=20,
        help="Compress every N turns (default: 20)"
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="k_sfhm,a_codex,b_naive",
        help="Comma-separated list of strategies to evaluate"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="Model for compression and evaluation"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: results/goal_coherence_<interval>turn_<timestamp>.json)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )
    parser.add_argument(
        "--natural",
        action="store_true",
        help="Use natural compression (8K token budget) instead of fixed intervals"
    )

    args = parser.parse_args()

    # Resolve paths
    template_path = project_root / args.template
    if not template_path.exists():
        print(f"ERROR: Template not found: {template_path}")
        sys.exit(1)

    # Parse strategies
    strategy_names = [s.strip() for s in args.strategies.split(",")]

    # Load template
    print(f"Loading template: {template_path}")
    template = load_template(template_path)

    num_turns = len(template.get("turns", []))
    print(f"Template: {template.get('template_id', 'unknown')}")
    print(f"Turns: {num_turns}")

    if args.natural:
        print(f"Mode: NATURAL (compress when context > 8K tokens)")
    else:
        print(f"Mode: FIXED (compress every {args.interval} turns)")
        print(f"Expected compression points: {num_turns // args.interval}")

    print(f"Strategies: {', '.join(strategy_names)}")
    print(f"Model: {args.model}")

    # Evaluate each strategy
    results = {}

    for strategy_name in strategy_names:
        try:
            # Create strategy - use default 8K budget for all
            strategy = create_strategy(
                name=strategy_name,
                model=args.model,
                backend="auto",
            )

            results[strategy_name] = evaluate_strategy(
                strategy=strategy,
                strategy_name=strategy_name,
                template=template,
                compression_interval=args.interval if not args.natural else 0,
                natural_mode=args.natural,
                token_budget=BUDGET_8K,
                verbose=not args.quiet,
            )
        except Exception as e:
            print(f"ERROR with strategy {strategy_name}: {e}")
            import traceback
            traceback.print_exc()

    # Print results
    mode_label = "natural_8k" if args.natural else f"{args.interval}turn"
    print_results(results, mode_label)

    # Save results
    if args.output:
        output_path = Path(args.output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = project_root / "results" / f"goal_coherence_{mode_label}_{timestamp}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "template": str(template_path),
            "template_id": template.get("template_id", "unknown"),
            "mode": "natural_8k" if args.natural else f"fixed_{args.interval}turn",
            "compression_interval": args.interval if not args.natural else None,
            "num_turns": num_turns,
            "strategies": strategy_names,
            "model": args.model,
        },
        "results": results,
        "rankings": {
            "goal_coherence": [
                name for name, _ in sorted(
                    results.items(),
                    key=lambda x: x[1]["averages"]["goal_coherence"],
                    reverse=True
                )
            ],
            "constraint_recall": [
                name for name, _ in sorted(
                    results.items(),
                    key=lambda x: x[1]["averages"]["constraint_recall"],
                    reverse=True
                )
            ],
        }
    }

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
