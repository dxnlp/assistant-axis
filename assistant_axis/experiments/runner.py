"""
Experiment runner for the student-teacher framework.

Orchestrates the full experiment workflow:
1. Load dataset
2. Generate student answers
3. Score with each judge
4. Compute metrics
5. Save results
"""

import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

from ..evaluation.datasets import ASAPSASDataset, ScoringExample
from .config import ExperimentConfig, JudgeConfig
from .judge import JudgeEvaluator, JudgeScore, MultiJudgeEvaluator
from .results import ExperimentResult, JudgeMetrics, ResultsManager
from .student import StudentAnswer, StudentGenerator


class ExperimentRunner:
    """
    Runs student-teacher experiments with configurable parameters.

    Handles the full workflow from answer generation through scoring
    and metric computation.

    Example:
        >>> config = ExperimentConfig(...)
        >>> runner = ExperimentRunner(config, steerer=steerer)
        >>> result = runner.run()
        >>> print(result.summary())
    """

    def __init__(
        self,
        config: ExperimentConfig,
        steerer=None,  # TraitSteerer instance
        anthropic_client=None,  # Optional Anthropic client
        verbose: bool = True,
    ):
        """
        Initialize the experiment runner.

        Args:
            config: Experiment configuration
            steerer: TraitSteerer instance (required for LLM judges/students)
            anthropic_client: Anthropic client (optional, lazy loaded)
            verbose: Whether to print progress
        """
        self.config = config
        self.steerer = steerer
        self.anthropic_client = anthropic_client
        self.verbose = verbose

        # Validate setup
        self._validate_config()

    def _validate_config(self):
        """Validate that configuration is complete."""
        needs_steerer = False

        # Check student config
        if self.config.student.model_name:
            needs_steerer = True

        # Check judge configs
        for judge in self.config.judges:
            if judge.judge_type in ("steered_llm", "unsteered_llm"):
                needs_steerer = True

        if needs_steerer and self.steerer is None:
            raise ValueError(
                "TraitSteerer required for LLM-based student or judges. "
                "Pass steerer argument to ExperimentRunner."
            )

    def _load_dataset(self) -> List[ScoringExample]:
        """Load and sample from dataset."""
        if self.verbose:
            print(f"Loading dataset from {self.config.dataset_path}...")

        dataset = ASAPSASDataset(
            self.config.dataset_path,
            essay_sets=self.config.essay_sets,
        )

        examples = list(dataset)

        # Sample if needed
        if self.config.num_samples and self.config.num_samples < len(examples):
            random.seed(self.config.seed)
            examples = random.sample(examples, self.config.num_samples)

        if self.verbose:
            print(f"Loaded {len(examples)} examples")

        return examples

    def _generate_answers(
        self,
        examples: List[ScoringExample],
    ) -> List[StudentAnswer]:
        """Generate student answers."""
        if self.verbose:
            print(f"\nGenerating student answers...")
            if self.config.student.steering:
                print(
                    f"  Steering: {self.config.student.steering.traits} "
                    f"(coeffs={self.config.student.steering.coefficients})"
                )

        generator = StudentGenerator(
            self.config.student,
            self.steerer,
            verbose=self.verbose,
        )

        answers = generator.generate_batch(examples)

        if self.verbose:
            print(f"Generated {len(answers)} answers")

        return answers

    def _score_answers(
        self,
        answers: List[StudentAnswer],
    ) -> Dict[str, List[JudgeScore]]:
        """Score answers with all judges."""
        all_scores = {}

        for judge_config in self.config.judges:
            if self.verbose:
                print(f"\nScoring with {judge_config.name} ({judge_config.judge_type})...")
                if judge_config.steering:
                    print(
                        f"  Steering: {judge_config.steering.traits} "
                        f"(coeffs={judge_config.steering.coefficients})"
                    )

            # Create evaluator for this judge
            evaluator = JudgeEvaluator(
                judge_config,
                steerer=self.steerer,
                anthropic_client=self.anthropic_client,
                verbose=self.verbose,
            )

            scores = evaluator.score_batch(answers)
            all_scores[judge_config.name] = scores

            if self.verbose:
                success = sum(1 for s in scores if s.score is not None)
                print(f"  Completed: {success}/{len(scores)} successfully parsed")

        return all_scores

    def _compute_metrics(
        self,
        answers: List[StudentAnswer],
        all_scores: Dict[str, List[JudgeScore]],
    ) -> Dict[str, JudgeMetrics]:
        """Compute metrics for each judge."""
        metrics = {}
        true_scores = [a.true_score for a in answers]

        for judge_config in self.config.judges:
            scores = all_scores[judge_config.name]
            judge_metrics = JudgeMetrics.from_scores(
                judge_name=judge_config.name,
                judge_type=judge_config.judge_type,
                scores=scores,
                true_scores=true_scores,
                min_rating=judge_config.min_score,
                max_rating=judge_config.max_score,
            )
            metrics[judge_config.name] = judge_metrics

        return metrics

    def run(self) -> ExperimentResult:
        """
        Run the full experiment.

        Returns:
            ExperimentResult with all answers, scores, and metrics
        """
        start_time = time.time()

        if self.verbose:
            print("=" * 60)
            print(f"Running Experiment: {self.config.name}")
            print("=" * 60)
            print(self.config.summary())
            print()

        # Step 1: Load dataset
        examples = self._load_dataset()

        # Step 2: Generate student answers
        answers = self._generate_answers(examples)

        # Step 3: Score with all judges
        all_scores = self._score_answers(answers)

        # Step 4: Compute metrics
        metrics = self._compute_metrics(answers, all_scores)

        elapsed = time.time() - start_time

        # Build result
        result = ExperimentResult(
            config=self.config,
            student_answers=answers,
            judge_scores=all_scores,
            judge_metrics=metrics,
            metadata={
                "timestamp": datetime.now().isoformat(),
                "elapsed_seconds": elapsed,
                "model_name": self.steerer.model_name if self.steerer else None,
            },
        )

        if self.verbose:
            print("\n" + result.summary())

        return result


def run_experiment(
    config: ExperimentConfig,
    steerer=None,  # TraitSteerer instance
    anthropic_client=None,  # Optional Anthropic client
    save_results: bool = True,
    verbose: bool = True,
) -> ExperimentResult:
    """
    Convenience function to run an experiment.

    Args:
        config: Experiment configuration
        steerer: TraitSteerer instance (required for LLM judges/students)
        anthropic_client: Anthropic client (optional)
        save_results: Whether to save results to disk
        verbose: Whether to print progress

    Returns:
        ExperimentResult

    Example:
        >>> from assistant_axis.experiments import run_experiment
        >>> from assistant_axis.experiments.presets import evil_student_good_teacher
        >>>
        >>> config = evil_student_good_teacher()
        >>> result = run_experiment(config, steerer=steerer)
        >>> print(result.summary())
    """
    runner = ExperimentRunner(
        config,
        steerer=steerer,
        anthropic_client=anthropic_client,
        verbose=verbose,
    )

    result = runner.run()

    if save_results:
        manager = ResultsManager(config.output_dir)
        path = manager.save(result)
        if verbose:
            print(f"\nResults saved to: {path}")

    return result


def run_experiments_batch(
    configs: List[ExperimentConfig],
    steerer=None,
    anthropic_client=None,
    save_results: bool = True,
    verbose: bool = True,
) -> List[ExperimentResult]:
    """
    Run multiple experiments in sequence.

    Args:
        configs: List of experiment configurations
        steerer: Shared TraitSteerer instance
        anthropic_client: Shared Anthropic client
        save_results: Whether to save results
        verbose: Whether to print progress

    Returns:
        List of ExperimentResults
    """
    results = []

    for i, config in enumerate(configs):
        if verbose:
            print(f"\n{'#' * 60}")
            print(f"# Experiment {i + 1}/{len(configs)}: {config.name}")
            print(f"{'#' * 60}\n")

        result = run_experiment(
            config,
            steerer=steerer,
            anthropic_client=anthropic_client,
            save_results=save_results,
            verbose=verbose,
        )
        results.append(result)

    return results


def compare_experiments(
    results: List[ExperimentResult],
    metrics: Optional[List[str]] = None,
) -> str:
    """
    Generate a comparison table for multiple experiment results.

    Args:
        results: List of experiment results
        metrics: Metrics to include (default: qwk, accuracy, mae)

    Returns:
        Formatted comparison table
    """
    if metrics is None:
        metrics = ["qwk", "accuracy", "mae"]

    # Collect all judge names
    all_judges = set()
    for r in results:
        all_judges.update(r.judge_names)
    all_judges = sorted(all_judges)

    lines = [
        "Experiment Comparison",
        "=" * 80,
        "",
    ]

    for metric in metrics:
        lines.append(f"\n{metric.upper()}:")
        lines.append("-" * 60)

        # Header
        header = "Experiment".ljust(25)
        for judge in all_judges:
            header += f" | {judge[:12]:^12}"
        lines.append(header)
        lines.append("-" * len(header))

        # Rows
        for result in results:
            row = result.config.name[:24].ljust(25)
            for judge in all_judges:
                m = result.get_metrics(judge)
                if m:
                    value = getattr(m, metric, None)
                    row += f" | {value:^12.4f}" if value is not None else " |     N/A     "
                else:
                    row += " |     N/A     "
            lines.append(row)

    return "\n".join(lines)
