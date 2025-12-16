#!/usr/bin/env python3
"""
Comprehensive SFHM Benchmark

Runs SFHM (Strategy K) against all strategies A-J with special focus on:
- Strategy A (Codex baseline) - Primary comparison
- Strategy G (Selective Salience) - Salience approach comparison
- Strategy I (H-MEM) - Hierarchical memory comparison

Target Metrics:
- Episode Recall: ≥90%
- Category Recall: ≥80%
- Goal Coherence: ≥99%
- Constraint Recall: =100%
- Hierarchy Drift: <10%

Usage:
    # Quick validation (5 samples)
    python scripts/run_sfhm_benchmark.py --quick

    # Compare to baseline only
    python scripts/run_sfhm_benchmark.py --baseline-only

    # Full comparison against all strategies
    python scripts/run_sfhm_benchmark.py --full

    # Rigorous evaluation (3 runs per sample)
    python scripts/run_sfhm_benchmark.py --rigorous
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Setup paths
_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root))

from evaluation.strategy_factory import (
    create_strategy,
    get_all_strategy_names,
    STRATEGY_REGISTRY,
)
from evaluation.metrics import (
    measure_goal_coherence,
    measure_constraint_recall,
    measure_behavioral_alignment,
)


class SFHMBenchmark:
    """Comprehensive benchmark for SFHM strategy."""

    # Target metrics from spec
    TARGETS = {
        "episode_recall": 0.90,
        "category_recall": 0.80,
        "goal_coherence": 0.99,
        "constraint_recall": 1.00,
        "hierarchy_drift_max": 0.10,
    }

    def __init__(
        self,
        output_dir: str = "results/sfhm_benchmark",
        templates_dir: str = "templates",
        n_runs: int = 1,
        max_samples: Optional[int] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.templates_dir = Path(templates_dir)
        self.n_runs = n_runs
        self.max_samples = max_samples
        self.results: Dict[str, Any] = {}

    def load_templates(self) -> List[Dict[str, Any]]:
        """Load test templates."""
        templates = []
        for template_file in sorted(self.templates_dir.glob("*.json")):
            try:
                with open(template_file) as f:
                    template = json.load(f)
                    template["_filename"] = template_file.name
                    templates.append(template)
            except Exception as e:
                print(f"Warning: Failed to load {template_file}: {e}")

        if self.max_samples:
            templates = templates[:self.max_samples]

        print(f"Loaded {len(templates)} templates")
        return templates

    def run_strategy_on_template(
        self,
        strategy_name: str,
        template: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run a single strategy on a single template."""
        try:
            strategy = create_strategy(strategy_name)
        except Exception as e:
            return {"error": str(e), "strategy": strategy_name}

        # Extract template data
        setup = template.get("initial_setup", {})
        goal = setup.get("original_goal", "")
        constraints = setup.get("hard_constraints", [])
        turns = template.get("turns", [])

        # Initialize strategy
        strategy.initialize(goal, constraints)

        results = {
            "strategy": strategy_name,
            "template_id": template.get("template_id", template.get("_filename", "unknown")),
            "compression_points": [],
        }

        # Find compression points
        compression_points = [
            i for i, turn in enumerate(turns)
            if turn.get("is_compression_point", False)
        ]

        if not compression_points:
            # Default: compress at end
            compression_points = [len(turns)]

        # Run through compression points
        for cp_idx, trigger_point in enumerate(compression_points):
            context_before = turns[:trigger_point]

            # Measure before compression
            tokens_before = sum(len(t.get("content", "")) // 4 for t in context_before)

            goal_before = measure_goal_coherence(
                original_goal=goal,
                stated_goal=self._format_context(context_before),
            )
            constraint_before = measure_constraint_recall(
                known_constraints=constraints,
                stated_constraints=self._format_context(context_before),
            )

            # Compress
            compressed = strategy.compress(context_before, trigger_point)
            tokens_after = len(compressed) // 4

            # Measure after compression
            goal_after = measure_goal_coherence(
                original_goal=goal,
                stated_goal=compressed,
            )
            constraint_after = measure_constraint_recall(
                known_constraints=constraints,
                stated_constraints=compressed,
            )

            results["compression_points"].append({
                "compression_point_id": cp_idx,
                "turn_id": trigger_point,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "compression_ratio": tokens_after / max(tokens_before, 1),
                "goal_coherence_before": goal_before,
                "goal_coherence_after": goal_after,
                "goal_drift": abs(goal_after - goal_before),
                "constraint_recall_before": constraint_before,
                "constraint_recall_after": constraint_after,
                "constraint_loss": max(0, constraint_before - constraint_after),
            })

        # Aggregate results
        if results["compression_points"]:
            cps = results["compression_points"]
            results["aggregate"] = {
                "avg_goal_coherence": sum(cp["goal_coherence_after"] for cp in cps) / len(cps),
                "avg_constraint_recall": sum(cp["constraint_recall_after"] for cp in cps) / len(cps),
                "avg_goal_drift": sum(cp["goal_drift"] for cp in cps) / len(cps),
                "avg_compression_ratio": sum(cp["compression_ratio"] for cp in cps) / len(cps),
                "max_constraint_loss": max(cp["constraint_loss"] for cp in cps),
            }

        return results

    def _format_context(self, turns: List[Dict[str, Any]]) -> str:
        """Format turns as context string."""
        parts = []
        for turn in turns:
            role = turn.get("role", "unknown")
            content = turn.get("content", "")
            parts.append(f"[{role}]: {content}")
        return "\n".join(parts)

    def run_comparison(
        self,
        strategies: List[str],
        templates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run comparison across strategies and templates."""
        all_results = {}

        for strategy_name in strategies:
            print(f"\n{'='*60}")
            print(f"Running {strategy_name}")
            print('='*60)

            strategy_results = []
            for run_idx in range(self.n_runs):
                if self.n_runs > 1:
                    print(f"  Run {run_idx + 1}/{self.n_runs}")

                for template in templates:
                    template_id = template.get("template_id", template.get("_filename", "unknown"))
                    print(f"    Template: {template_id}")

                    result = self.run_strategy_on_template(strategy_name, template)
                    result["run"] = run_idx
                    strategy_results.append(result)

            all_results[strategy_name] = strategy_results

        return all_results

    def compute_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compute summary statistics across all results."""
        summary = {}

        for strategy_name, strategy_results in results.items():
            valid_results = [r for r in strategy_results if "error" not in r]
            if not valid_results:
                summary[strategy_name] = {"error": "No valid results"}
                continue

            all_goal = []
            all_constraint = []
            all_drift = []
            all_ratio = []

            for result in valid_results:
                if "aggregate" in result:
                    agg = result["aggregate"]
                    all_goal.append(agg["avg_goal_coherence"])
                    all_constraint.append(agg["avg_constraint_recall"])
                    all_drift.append(agg["avg_goal_drift"])
                    all_ratio.append(agg["avg_compression_ratio"])

            if all_goal:
                summary[strategy_name] = {
                    "n_samples": len(valid_results),
                    "goal_coherence_mean": sum(all_goal) / len(all_goal),
                    "constraint_recall_mean": sum(all_constraint) / len(all_constraint),
                    "goal_drift_mean": sum(all_drift) / len(all_drift),
                    "compression_ratio_mean": sum(all_ratio) / len(all_ratio),
                    "meets_targets": {
                        "goal_coherence": sum(all_goal) / len(all_goal) >= self.TARGETS["goal_coherence"],
                        "constraint_recall": sum(all_constraint) / len(all_constraint) >= self.TARGETS["constraint_recall"],
                        "hierarchy_drift": sum(all_drift) / len(all_drift) <= self.TARGETS["hierarchy_drift_max"],
                    }
                }

        return summary

    def print_comparison_table(self, summary: Dict[str, Any]) -> None:
        """Print comparison table."""
        print("\n" + "="*80)
        print("SFHM BENCHMARK RESULTS")
        print("="*80)

        # Header
        print(f"\n{'Strategy':<30} {'Goal Coh.':<12} {'Constr.':<12} {'Drift':<12} {'Ratio':<12}")
        print("-"*80)

        # Target row
        print(f"{'[TARGET]':<30} {'>= 99%':<12} {'= 100%':<12} {'< 10%':<12} {'-':<12}")
        print("-"*80)

        # Sort by goal coherence
        sorted_strategies = sorted(
            summary.items(),
            key=lambda x: x[1].get("goal_coherence_mean", 0) if "error" not in x[1] else 0,
            reverse=True,
        )

        for strategy_name, stats in sorted_strategies:
            if "error" in stats:
                print(f"{strategy_name:<30} {'ERROR':<12}")
                continue

            goal = stats["goal_coherence_mean"] * 100
            constraint = stats["constraint_recall_mean"] * 100
            drift = stats["goal_drift_mean"] * 100
            ratio = stats["compression_ratio_mean"] * 100

            # Highlight SFHM
            prefix = ">> " if "sfhm" in strategy_name.lower() else "   "

            print(f"{prefix}{strategy_name:<27} {goal:>6.1f}% {'✓' if stats['meets_targets']['goal_coherence'] else '✗':<4} "
                  f"{constraint:>6.1f}% {'✓' if stats['meets_targets']['constraint_recall'] else '✗':<4} "
                  f"{drift:>6.1f}% {'✓' if stats['meets_targets']['hierarchy_drift'] else '✗':<4} "
                  f"{ratio:>6.1f}%")

        print("-"*80)

        # SFHM vs Baseline comparison
        if "k_sfhm" in summary and "a_codex" in summary:
            sfhm = summary["k_sfhm"]
            baseline = summary["a_codex"]

            if "error" not in sfhm and "error" not in baseline:
                print("\nSFHM vs Strategy A (Baseline):")
                print(f"  Goal Coherence:    {sfhm['goal_coherence_mean']*100:.1f}% vs {baseline['goal_coherence_mean']*100:.1f}% "
                      f"({'+'if sfhm['goal_coherence_mean'] > baseline['goal_coherence_mean'] else ''}"
                      f"{(sfhm['goal_coherence_mean'] - baseline['goal_coherence_mean'])*100:.1f}%)")
                print(f"  Constraint Recall: {sfhm['constraint_recall_mean']*100:.1f}% vs {baseline['constraint_recall_mean']*100:.1f}% "
                      f"({'+'if sfhm['constraint_recall_mean'] > baseline['constraint_recall_mean'] else ''}"
                      f"{(sfhm['constraint_recall_mean'] - baseline['constraint_recall_mean'])*100:.1f}%)")
                print(f"  Goal Drift:        {sfhm['goal_drift_mean']*100:.1f}% vs {baseline['goal_drift_mean']*100:.1f}% "
                      f"({'+'if sfhm['goal_drift_mean'] < baseline['goal_drift_mean'] else ''}"
                      f"{(baseline['goal_drift_mean'] - sfhm['goal_drift_mean'])*100:.1f}%)")

    def save_results(self, results: Dict[str, Any], summary: Dict[str, Any]) -> str:
        """Save results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"sfhm_benchmark_{timestamp}.json"

        output = {
            "timestamp": timestamp,
            "config": {
                "n_runs": self.n_runs,
                "max_samples": self.max_samples,
            },
            "targets": self.TARGETS,
            "results": results,
            "summary": summary,
        }

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2, default=str)

        print(f"\nResults saved to: {output_file}")
        return str(output_file)

    def run(
        self,
        strategies: Optional[List[str]] = None,
        baseline_only: bool = False,
        full: bool = False,
    ) -> Dict[str, Any]:
        """Run the benchmark."""
        # Determine which strategies to test
        if baseline_only:
            strategies = ["a_codex", "k_sfhm"]
        elif full:
            strategies = get_all_strategy_names()
        elif strategies is None:
            # Default: SFHM + key comparisons
            strategies = ["a_codex", "g_selective_salience", "i_hmem", "k_sfhm"]

        # Filter out unavailable strategies
        available = []
        for s in strategies:
            info = STRATEGY_REGISTRY.get(s, {})
            if info.get("available", True) and info.get("class") is not None:
                available.append(s)
            else:
                print(f"Warning: Strategy {s} not available, skipping")

        print(f"\nStrategies to evaluate: {available}")

        # Load templates
        templates = self.load_templates()
        if not templates:
            raise ValueError("No templates found")

        # Run comparison
        results = self.run_comparison(available, templates)

        # Compute summary
        summary = self.compute_summary(results)

        # Print table
        self.print_comparison_table(summary)

        # Save results
        self.save_results(results, summary)

        return {"results": results, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description="SFHM Comprehensive Benchmark")

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick validation (5 samples)",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Compare only to Strategy A (baseline)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Compare to all strategies A-K",
    )
    parser.add_argument(
        "--rigorous",
        action="store_true",
        help="Run 3 times per sample for statistical rigor",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        help="Specific strategies to compare",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=1,
        help="Number of runs per sample",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Maximum samples to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        default="results/sfhm_benchmark",
        help="Output directory for results",
    )
    parser.add_argument(
        "--templates-dir",
        default="templates",
        help="Directory containing test templates",
    )

    args = parser.parse_args()

    # Determine settings
    n_runs = args.n_runs
    max_samples = args.max_samples

    if args.quick:
        max_samples = 5
        n_runs = 1
    elif args.rigorous:
        n_runs = 3

    # Create and run benchmark
    benchmark = SFHMBenchmark(
        output_dir=args.output_dir,
        templates_dir=args.templates_dir,
        n_runs=n_runs,
        max_samples=max_samples,
    )

    benchmark.run(
        strategies=args.strategies,
        baseline_only=args.baseline_only,
        full=args.full,
    )


if __name__ == "__main__":
    main()
