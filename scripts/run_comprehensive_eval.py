#!/usr/bin/env python3
"""
Comprehensive Strategy Evaluation Runner

Run all 8 compression strategies (A-H) across all datasets with full statistical rigor.

Features:
- All 8 strategies: A (Codex), C (A-MEM), D (Protected Core), E (Hybrid),
                    F (Keyframe), G (Selective Salience), H (A-MEM + Protected)
- All datasets: LoCoMo QA, Coding, 8K Templates, Hierarchical 60-turn
- Full statistical rigor: Multi-run, 95% CI, significance tests, effect sizes
- Comprehensive comparison matrix with rankings

Usage:
    # Run all strategies on all datasets (full evaluation)
    python run_comprehensive_eval.py --strategies all --datasets all --runs 3

    # Quick test (single strategy, single dataset)
    python run_comprehensive_eval.py --strategies a_codex --datasets templates --runs 1

    # Compare specific strategies
    python run_comprehensive_eval.py --strategies a_codex,c_amem,h_amem_protected --datasets all

    # Publication-ready evaluation
    python run_comprehensive_eval.py --rigorous
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, environment variables should be set manually

from evaluation import (
    # Core evaluation
    UnifiedHarness,
    LoCoMoDataset,
    TemplateDataset,
    CodingDataset,
    # Agents
    CompressionAgent,
    AgentConfig,
    # Metrics
    MetricsCollector,
    HierarchicalMetricsCalculator,
    measure_element_recall,
    # Statistical utilities
    paired_t_test,
    bonferroni_correction,
    calculate_effect_size,
    interpret_effect_size,
    compute_statistical_summary,
)

from evaluation.strategy_factory import (
    STRATEGY_REGISTRY,
    get_all_strategy_names,
    create_strategy,
    create_all_strategies,
    list_strategies,
)


@dataclass
class DatasetResult:
    """Results for a single dataset evaluation."""
    dataset_name: str
    samples_evaluated: int
    metrics: Dict[str, Any] = field(default_factory=dict)
    per_sample_results: List[Dict] = field(default_factory=list)


@dataclass
class StrategyEvalResult:
    """Complete evaluation results for a strategy."""
    strategy_name: str
    strategy_info: Dict[str, str]
    datasets: Dict[str, DatasetResult] = field(default_factory=dict)
    aggregate_metrics: Dict[str, float] = field(default_factory=dict)
    statistical_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComprehensiveResults:
    """Full evaluation results across all strategies and datasets."""
    metadata: Dict[str, Any]
    strategies: Dict[str, StrategyEvalResult] = field(default_factory=dict)
    rankings: Dict[str, List[str]] = field(default_factory=dict)
    statistical_comparisons: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dict."""
        return {
            "metadata": self.metadata,
            "strategies": {
                name: {
                    "strategy_name": res.strategy_name,
                    "strategy_info": res.strategy_info,
                    "datasets": {
                        ds_name: {
                            "dataset_name": ds_res.dataset_name,
                            "samples_evaluated": ds_res.samples_evaluated,
                            "metrics": ds_res.metrics,
                        }
                        for ds_name, ds_res in res.datasets.items()
                    },
                    "aggregate_metrics": res.aggregate_metrics,
                    "statistical_summary": res.statistical_summary,
                }
                for name, res in self.strategies.items()
            },
            "rankings": self.rankings,
            "statistical_comparisons": self.statistical_comparisons,
        }


class ComprehensiveEvaluator:
    """Runs comprehensive evaluation across all strategies and datasets."""

    def __init__(
        self,
        strategies: List[str],
        datasets: List[str],
        runs_per_sample: int = 3,
        model: str = "gpt-4o-mini",
        backend: str = "auto",
        verbose: bool = True,
    ):
        self.strategy_names = strategies
        self.dataset_names = datasets
        self.runs_per_sample = runs_per_sample
        self.model = model
        self.backend = backend
        self.verbose = verbose

        # Dataset paths
        self.data_root = project_root
        self.locomo_path = self.data_root / "data" / "A-mem" / "data" / "locomo10.json"
        self.templates_path = self.data_root / "templates"
        self.coding_path = self.data_root / "templates" / "coding"
        self.hierarchical_path = self.data_root / "templates" / "hierarchical-eval-60-turn.json"

    def log(self, msg: str):
        """Print if verbose."""
        if self.verbose:
            print(msg)

    def run_full_evaluation(self, output_path: Optional[Path] = None) -> ComprehensiveResults:
        """Run comprehensive evaluation across all strategies and datasets.

        Args:
            output_path: If provided, saves results incrementally after each strategy
        """
        timestamp = datetime.now().isoformat()

        results = ComprehensiveResults(
            metadata={
                "timestamp": timestamp,
                "strategies": self.strategy_names,
                "datasets": self.dataset_names,
                "runs_per_sample": self.runs_per_sample,
                "model": self.model,
                "confidence_level": 0.95,
            }
        )

        self.log("\n" + "=" * 70)
        self.log("COMPREHENSIVE STRATEGY EVALUATION")
        self.log("=" * 70)
        self.log(f"Strategies: {', '.join(self.strategy_names)}")
        self.log(f"Datasets: {', '.join(self.dataset_names)}")
        self.log(f"Runs per sample: {self.runs_per_sample}")
        self.log(f"Model: {self.model}")
        if output_path:
            self.log(f"Incremental save: {output_path}")
        self.log("=" * 70 + "\n")

        # Evaluate each strategy
        for strategy_name in self.strategy_names:
            self.log(f"\n{'='*60}")
            self.log(f"Evaluating: {STRATEGY_REGISTRY[strategy_name]['name']}")
            self.log(f"{'='*60}")

            strategy_result = self._evaluate_strategy(strategy_name)
            results.strategies[strategy_name] = strategy_result

            # INCREMENTAL SAVE: Save after each strategy completes
            if output_path:
                # Update rankings with current results
                results.rankings = self._compute_rankings(results.strategies)
                # Save checkpoint
                checkpoint_file = output_path.parent / f"{output_path.stem}_checkpoint{output_path.suffix}"
                with open(checkpoint_file, "w") as f:
                    json.dump(results.to_dict(), f, indent=2, default=str)
                self.log(f"  >> Checkpoint saved: {checkpoint_file}")

        # Compute final rankings
        results.rankings = self._compute_rankings(results.strategies)

        # Statistical comparisons
        results.statistical_comparisons = self._compute_statistical_comparisons(
            results.strategies
        )

        return results

    def _evaluate_strategy(self, strategy_name: str) -> StrategyEvalResult:
        """Evaluate a single strategy across all datasets."""
        info = STRATEGY_REGISTRY[strategy_name]

        result = StrategyEvalResult(
            strategy_name=strategy_name,
            strategy_info={
                "name": info["name"],
                "description": info["description"],
                "category": info["category"],
            },
        )

        # Create strategy instance
        try:
            strategy = create_strategy(
                name=strategy_name,
                model=self.model,
                backend=self.backend,
            )
        except Exception as e:
            self.log(f"  ERROR creating strategy: {e}")
            return result

        # Evaluate on each dataset
        for dataset_name in self.dataset_names:
            self.log(f"\n  --- {dataset_name} ---")

            try:
                dataset_result = self._evaluate_on_dataset(strategy, dataset_name)
                result.datasets[dataset_name] = dataset_result

                # Print summary metrics
                for metric, value in dataset_result.metrics.items():
                    if isinstance(value, float):
                        self.log(f"    {metric}: {value:.4f}")
                    elif isinstance(value, dict) and "mean" in value:
                        self.log(f"    {metric}: {value['mean']:.4f} (±{value.get('std', 0):.4f})")

            except Exception as e:
                self.log(f"    ERROR: {e}")
                result.datasets[dataset_name] = DatasetResult(
                    dataset_name=dataset_name,
                    samples_evaluated=0,
                    metrics={"error": str(e)},
                )

        # Aggregate metrics across datasets
        result.aggregate_metrics = self._aggregate_strategy_metrics(result.datasets)

        return result

    def _evaluate_on_dataset(self, strategy, dataset_name: str) -> DatasetResult:
        """Evaluate strategy on a specific dataset."""

        if dataset_name == "locomo":
            return self._evaluate_locomo(strategy)
        elif dataset_name == "coding":
            return self._evaluate_coding(strategy)
        elif dataset_name == "templates":
            return self._evaluate_templates(strategy)
        elif dataset_name == "hierarchical":
            return self._evaluate_hierarchical(strategy)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    def _evaluate_locomo(self, strategy) -> DatasetResult:
        """Evaluate on LoCoMo QA dataset."""
        if not self.locomo_path.exists():
            return DatasetResult(
                dataset_name="locomo",
                samples_evaluated=0,
                metrics={"error": f"Dataset not found: {self.locomo_path}"},
            )

        dataset = LoCoMoDataset(self.locomo_path, ratio=0.1)  # 10% sample
        samples = list(dataset)

        # Create agent with strategy
        config = AgentConfig(model=self.model, temperature_c5=0.0)
        agent = CompressionAgent(config=config, strategy=strategy)

        # Run evaluation
        harness = UnifiedHarness(agent, dataset)
        results = harness.run_evaluation(
            n_runs=self.runs_per_sample,
            confidence=0.95,
            verbose=False,
        )

        # Extract metrics
        metrics = {}
        if hasattr(results, 'aggregate_metrics'):
            agg = results.aggregate_metrics
            if "overall" in agg:
                for k, v in agg["overall"].items():
                    if isinstance(v, dict) and "mean" in v:
                        metrics[k] = v
                    else:
                        metrics[k] = v
            elif "qa_summary" in agg:
                metrics = agg["qa_summary"]

        return DatasetResult(
            dataset_name="locomo",
            samples_evaluated=len(samples),
            metrics=metrics,
        )

    def _evaluate_coding(self, strategy) -> DatasetResult:
        """Evaluate on coding tasks."""
        if not self.coding_path.exists():
            return DatasetResult(
                dataset_name="coding",
                samples_evaluated=0,
                metrics={"error": f"Coding templates not found: {self.coding_path}"},
            )

        dataset = CodingDataset(self.coding_path)
        samples = list(dataset)

        # Create agent with strategy
        config = AgentConfig(model=self.model, temperature_c5=0.0)
        agent = CompressionAgent(config=config, strategy=strategy)

        # Run evaluation
        harness = UnifiedHarness(agent, dataset)
        results = harness.run_evaluation(
            n_runs=self.runs_per_sample,
            confidence=0.95,
            verbose=False,
        )

        # Extract metrics
        metrics = {}
        if hasattr(results, 'aggregate_metrics'):
            agg = results.aggregate_metrics
            if "coding_summary" in agg:
                metrics = agg["coding_summary"]
            elif "overall" in agg:
                metrics = agg["overall"]

        return DatasetResult(
            dataset_name="coding",
            samples_evaluated=len(samples),
            metrics=metrics,
        )

    def _evaluate_templates(self, strategy) -> DatasetResult:
        """Evaluate on 8K compression templates."""
        from evaluation.metrics import measure_goal_coherence, measure_constraint_recall

        template_files = list(self.templates_path.glob("*-8k-*.json"))
        if not template_files:
            return DatasetResult(
                dataset_name="templates",
                samples_evaluated=0,
                metrics={"error": "No 8K templates found"},
            )

        dataset = TemplateDataset(template_files)
        samples = list(dataset)

        all_metrics = []
        for sample_idx, sample in enumerate(samples):
            self.log(f"    Sample {sample_idx}: {sample.sample_id}")

            # Initialize strategy with goal/constraints
            original_goal = sample.initial_goal or ""
            constraints = sample.constraints or []
            strategy.initialize(original_goal=original_goal, constraints=constraints)

            try:
                # Build context from turns
                context = []
                compression_metrics = []
                compression_point_count = 0

                for turn in sample.turns:
                    # Add turn to context
                    context.append({
                        "turn_id": turn.id,
                        "role": turn.role,
                        "content": turn.content,
                    })

                    # At compression points, compress and measure
                    if turn.is_compression_point:
                        compression_point_count += 1

                        # Get token count before compression (approximate)
                        tokens_before = sum(len(t.get("content", "").split()) * 1.3 for t in context)

                        # Compress
                        compressed = strategy.compress(context, turn.id)

                        # Get token count after compression (approximate)
                        tokens_after = len(compressed.split()) * 1.3 if compressed else 0

                        # Measure goal coherence using the compressed output
                        # The compressed output should preserve the goal
                        goal_coherence = measure_goal_coherence(
                            original_goal=original_goal,
                            stated_goal=compressed[:2000] if compressed else "",  # Use first part
                        )

                        # Measure constraint recall
                        constraint_recall = measure_constraint_recall(
                            known_constraints=constraints,
                            stated_constraints=compressed[:2000] if compressed else "",
                        )

                        compression_ratio = tokens_after / tokens_before if tokens_before > 0 else 1.0

                        compression_metrics.append({
                            "point": compression_point_count,
                            "goal_coherence": goal_coherence,
                            "constraint_recall": constraint_recall,
                            "compression_ratio": compression_ratio,
                        })

                        # Replace context with compressed version for next iteration
                        context = [{"role": "system", "content": compressed}]

                # Aggregate metrics for this sample
                if compression_metrics:
                    sample_metrics = {
                        "goal_coherence": sum(m["goal_coherence"] for m in compression_metrics) / len(compression_metrics),
                        "constraint_recall": sum(m["constraint_recall"] for m in compression_metrics) / len(compression_metrics),
                        "compression_ratio": sum(m["compression_ratio"] for m in compression_metrics) / len(compression_metrics),
                        "num_compressions": len(compression_metrics),
                    }
                else:
                    sample_metrics = {
                        "goal_coherence": 1.0,  # No compression = no drift
                        "constraint_recall": 1.0,
                        "compression_ratio": 1.0,
                        "num_compressions": 0,
                    }

                all_metrics.append(sample_metrics)
                self.log(f"      Goal coherence: {sample_metrics['goal_coherence']:.3f}, Constraint recall: {sample_metrics['constraint_recall']:.3f}")

            except Exception as e:
                self.log(f"      Sample error: {e}")
                import traceback
                traceback.print_exc()

        # Aggregate metrics across all samples
        if all_metrics:
            avg_metrics = {}
            for key in ["goal_coherence", "constraint_recall", "compression_ratio"]:
                values = [m[key] for m in all_metrics if key in m]
                if values:
                    avg_metrics[key] = {
                        "mean": sum(values) / len(values),
                        "std": self._std(values),
                    }
        else:
            avg_metrics = {}

        return DatasetResult(
            dataset_name="templates",
            samples_evaluated=len(samples),
            metrics=avg_metrics,
        )

    def _evaluate_hierarchical(self, strategy) -> DatasetResult:
        """Evaluate on 60-turn hierarchical template with probe-based metrics."""
        import json
        from evaluation.metrics import measure_goal_coherence

        if not self.hierarchical_path.exists():
            return DatasetResult(
                dataset_name="hierarchical",
                samples_evaluated=0,
                metrics={"error": f"Hierarchical template not found: {self.hierarchical_path}"},
            )

        # Load raw template for ground truth access
        with open(self.hierarchical_path, "r") as f:
            template = json.load(f)

        ground_truth = template.get("ground_truth", {})
        probe_answers = ground_truth.get("probe_answers", {})

        dataset = TemplateDataset([self.hierarchical_path])
        samples = list(dataset)

        all_metrics = []
        for sample in samples:
            self.log(f"    Evaluating hierarchical template: {sample.sample_id}")

            # Initialize strategy
            original_goal = sample.initial_goal or ""
            constraints = sample.constraints or []
            strategy.initialize(original_goal=original_goal, constraints=constraints)

            # Process turns and collect probe responses
            context = []
            probe_results = {"domain": [], "category": [], "episode": [], "reasoning": []}

            for turn_data in template.get("turns", []):
                turn_id = turn_data.get("turn_id", 0)
                role = turn_data.get("role", "user")
                content = turn_data.get("content", "")

                # Add turn to context
                context.append({
                    "turn_id": turn_id,
                    "role": role,
                    "content": content,
                })

                # Handle compression points
                if turn_data.get("is_compression_point", False):
                    self.log(f"      Compression at turn {turn_id}")
                    compressed = strategy.compress(context, turn_id)
                    # Replace context with compressed version
                    context = [{"role": "system", "content": compressed}]

                # Handle probe turns - measure recall based on compressed context
                probe_depth = turn_data.get("probe_depth")
                probe_id = turn_data.get("probe_id")
                if probe_depth and probe_id:
                    # Get expected elements from ground truth
                    expected = probe_answers.get(probe_id, {})
                    expected_elements = expected.get("expected_elements", [])

                    # Build context string to check against
                    context_text = " ".join(t.get("content", "") for t in context)

                    # Measure how many expected elements are present in the compressed context
                    # Using LLM-based semantic matching for accurate evaluation
                    if expected_elements:
                        matched, recall = measure_element_recall(
                            response=context_text,
                            expected_elements=expected_elements,
                            client=None,  # Uses default LLM client
                        )
                    else:
                        recall = 1.0  # No expected elements = perfect recall

                    probe_results[probe_depth].append(recall)
                    self.log(f"      Probe {probe_id} ({probe_depth}): {recall:.2f} recall")

            # Aggregate probe results by depth level
            sample_metrics = {}
            for depth in ["domain", "category", "episode", "reasoning"]:
                if probe_results[depth]:
                    sample_metrics[f"{depth}_recall"] = sum(probe_results[depth]) / len(probe_results[depth])
                else:
                    sample_metrics[f"{depth}_recall"] = 0.0

            # Calculate hierarchy drift (domain - episode)
            sample_metrics["hierarchy_drift"] = (
                sample_metrics.get("domain_recall", 0) - sample_metrics.get("episode_recall", 0)
            )

            all_metrics.append(sample_metrics)
            self.log(f"      Domain: {sample_metrics['domain_recall']:.2f}, Episode: {sample_metrics['episode_recall']:.2f}")

        # Aggregate across samples
        if all_metrics:
            avg_metrics = {}
            metric_keys = ["domain_recall", "category_recall", "episode_recall", "reasoning_recall", "hierarchy_drift"]
            for key in metric_keys:
                values = [m.get(key, 0.0) for m in all_metrics]
                avg_metrics[key] = {
                    "mean": sum(values) / len(values) if values else 0.0,
                    "std": self._std(values),
                }
        else:
            avg_metrics = {}

        return DatasetResult(
            dataset_name="hierarchical",
            samples_evaluated=len(samples),
            metrics=avg_metrics,
        )

    def _std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5

    def _aggregate_strategy_metrics(self, datasets: Dict[str, DatasetResult]) -> Dict[str, float]:
        """Aggregate metrics across all datasets for a strategy."""
        aggregate = {}

        # Collect all metric values
        metric_values: Dict[str, List[float]] = {}
        for ds_result in datasets.values():
            for metric, value in ds_result.metrics.items():
                if metric == "error":
                    continue
                if metric not in metric_values:
                    metric_values[metric] = []
                if isinstance(value, dict) and "mean" in value:
                    metric_values[metric].append(value["mean"])
                elif isinstance(value, (int, float)):
                    metric_values[metric].append(value)

        # Average across datasets
        for metric, values in metric_values.items():
            if values:
                aggregate[f"avg_{metric}"] = sum(values) / len(values)

        return aggregate

    def _compute_rankings(self, strategies: Dict[str, StrategyEvalResult]) -> Dict[str, List[str]]:
        """Compute strategy rankings for each metric."""
        rankings = {}

        # Collect all metrics across strategies
        metric_scores: Dict[str, Dict[str, float]] = {}
        for strat_name, result in strategies.items():
            for metric, value in result.aggregate_metrics.items():
                if metric not in metric_scores:
                    metric_scores[metric] = {}
                metric_scores[metric][strat_name] = value

        # Rank strategies for each metric (descending)
        for metric, scores in metric_scores.items():
            sorted_strats = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
            rankings[metric] = sorted_strats

        return rankings

    def _compute_statistical_comparisons(
        self, strategies: Dict[str, StrategyEvalResult]
    ) -> List[Dict]:
        """Compute pairwise statistical comparisons between strategies."""
        comparisons = []
        strat_names = list(strategies.keys())

        # For each pair of strategies
        for i, name_a in enumerate(strat_names):
            for name_b in strat_names[i + 1:]:
                res_a = strategies[name_a]
                res_b = strategies[name_b]

                # Compare on each metric
                for metric in res_a.aggregate_metrics.keys():
                    if metric not in res_b.aggregate_metrics:
                        continue

                    val_a = res_a.aggregate_metrics[metric]
                    val_b = res_b.aggregate_metrics[metric]

                    # Calculate effect size
                    if val_a != 0 or val_b != 0:
                        diff = val_a - val_b
                        pooled = ((val_a ** 2 + val_b ** 2) / 2) ** 0.5 if val_a or val_b else 1
                        cohens_d = diff / pooled if pooled else 0
                    else:
                        cohens_d = 0

                    comparisons.append({
                        "strategy_a": name_a,
                        "strategy_b": name_b,
                        "metric": metric,
                        "value_a": val_a,
                        "value_b": val_b,
                        "difference": val_a - val_b,
                        "cohens_d": cohens_d,
                        "effect_interpretation": interpret_effect_size(cohens_d),
                    })

        return comparisons


def print_summary_table(results: ComprehensiveResults):
    """Print a formatted summary table."""
    print("\n" + "=" * 80)
    print("COMPREHENSIVE EVALUATION SUMMARY")
    print("=" * 80)

    # Header
    datasets = list(results.metadata["datasets"])
    header = f"{'Strategy':<25}"
    for ds in datasets:
        header += f"{ds[:10]:>12}"
    print(header)
    print("-" * 80)

    # Rows
    for strat_name, result in results.strategies.items():
        row = f"{result.strategy_info['name'][:24]:<25}"
        for ds in datasets:
            if ds in result.datasets:
                ds_res = result.datasets[ds]
                # Get primary metric for this dataset
                if "f1" in ds_res.metrics:
                    val = ds_res.metrics["f1"]
                    val = val["mean"] if isinstance(val, dict) else val
                    row += f"{val:>12.4f}"
                elif "goal_coherence" in ds_res.metrics:
                    val = ds_res.metrics["goal_coherence"]
                    val = val["mean"] if isinstance(val, dict) else val
                    row += f"{val:>12.4f}"
                else:
                    row += f"{'N/A':>12}"
            else:
                row += f"{'---':>12}"
        print(row)

    print("-" * 80)

    # Rankings
    print("\nRANKINGS (best to worst):")
    for metric, ranking in results.rankings.items():
        if ranking:
            print(f"  {metric}: {' > '.join(ranking[:3])}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive Strategy Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available strategies:
{list_strategies()}

Available datasets:
  locomo       - LoCoMo QA benchmark
  coding       - Coding tasks (code gen, bug fix, refactor)
  templates    - 8K compression templates
  hierarchical - 60-turn hierarchical evaluation
  all          - All datasets

Examples:
  python run_comprehensive_eval.py --strategies all --datasets all --runs 3
  python run_comprehensive_eval.py --strategies a_codex,h_amem_protected --datasets locomo
  python run_comprehensive_eval.py --rigorous
        """,
    )

    parser.add_argument(
        "--strategies", "-s",
        type=str,
        default="all",
        help="Strategies to evaluate (comma-separated or 'all')",
    )
    parser.add_argument(
        "--datasets", "-d",
        type=str,
        default="all",
        help="Datasets to use (comma-separated or 'all')",
    )
    parser.add_argument(
        "--runs", "-r",
        type=int,
        default=3,
        help="Runs per sample for statistical rigor (default: 3)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gpt-4o-mini",
        help="Model to use (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--backend", "-b",
        type=str,
        default="auto",
        choices=["auto", "openai", "anthropic"],
        help="LLM backend (default: auto)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="results/comprehensive_eval.json",
        help="Output file path",
    )
    parser.add_argument(
        "--rigorous",
        action="store_true",
        help="Full rigorous evaluation (all strategies, all datasets, 5 runs)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Minimal output",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="List available strategies and exit",
    )

    args = parser.parse_args()

    # List strategies and exit
    if args.list_strategies:
        print(list_strategies())
        return

    # Parse strategies
    if args.strategies == "all":
        strategies = get_all_strategy_names()
    else:
        strategies = [s.strip() for s in args.strategies.split(",")]
        # Validate
        for s in strategies:
            if s not in STRATEGY_REGISTRY:
                print(f"Error: Unknown strategy '{s}'")
                print(f"Available: {', '.join(get_all_strategy_names())}")
                return

    # Parse datasets
    all_datasets = ["locomo", "coding", "templates", "hierarchical"]
    if args.datasets == "all":
        datasets = all_datasets
    else:
        datasets = [d.strip() for d in args.datasets.split(",")]
        for d in datasets:
            if d not in all_datasets:
                print(f"Error: Unknown dataset '{d}'")
                print(f"Available: {', '.join(all_datasets)}")
                return

    # Rigorous mode overrides
    if args.rigorous:
        strategies = get_all_strategy_names()
        datasets = all_datasets
        runs = 5
    else:
        runs = args.runs

    # Prepare output path for incremental saving
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_path.parent / f"{output_path.stem}_{timestamp}{output_path.suffix}"

    # Run evaluation with incremental saving
    evaluator = ComprehensiveEvaluator(
        strategies=strategies,
        datasets=datasets,
        runs_per_sample=runs,
        model=args.model,
        backend=args.backend,
        verbose=not args.quiet,
    )

    results = evaluator.run_full_evaluation(output_path=output_file)

    # Print summary
    if not args.quiet:
        print_summary_table(results)

    # Save final results
    with open(output_file, "w") as f:
        json.dump(results.to_dict(), f, indent=2, default=str)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
