#!/usr/bin/env python3
"""
Run strategy comparison evaluation.

Usage:
    python scripts/run_comparison.py --strategies k_sfhm,a_codex,b_naive
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Compare compression strategies")
    parser.add_argument(
        "--strategies",
        "-s",
        default="k_sfhm,a_codex,b_naive",
        help="Comma-separated list of strategies",
    )
    parser.add_argument(
        "--templates",
        "-t",
        default="templates",
        help="Templates directory or single template file",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file (default: results/comparison_TIMESTAMP.json)",
    )
    parser.add_argument(
        "--trials",
        "-n",
        type=int,
        default=3,
        help="Number of trials per strategy",
    )
    args = parser.parse_args()

    # Parse strategies
    strategy_names = [s.strip() for s in args.strategies.split(",")]
    print(f"Comparing strategies: {strategy_names}")

    # Import evaluation components
    try:
        from evaluation import create_strategy, UnifiedHarness
    except ImportError:
        print("Error: evaluation package not installed")
        print("Run: pip install -e evaluation")
        sys.exit(1)

    # Load templates
    templates_path = Path(args.templates)
    templates = []

    if templates_path.is_file():
        with open(templates_path) as f:
            templates.append(json.load(f))
    elif templates_path.is_dir():
        for template_file in templates_path.glob("*.json"):
            with open(template_file) as f:
                templates.append(json.load(f))
    else:
        print(f"Error: {templates_path} not found")
        sys.exit(1)

    print(f"Loaded {len(templates)} templates")

    # Run comparison
    results = {}
    harness = UnifiedHarness()

    for strategy_name in strategy_names:
        print(f"\nEvaluating {strategy_name}...")
        strategy = create_strategy(strategy_name)

        strategy_results = []
        for i, template in enumerate(templates):
            print(f"  Template {i + 1}/{len(templates)}...")
            result = harness.run_evaluation(
                strategy=strategy,
                template=template,
                num_trials=args.trials,
            )
            strategy_results.append(result)

        results[strategy_name] = strategy_results

    # Output
    output_path = args.output
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"comparison_{timestamp}.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
