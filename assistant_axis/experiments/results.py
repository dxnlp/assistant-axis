"""
Results management for the experiment framework.

Provides classes for storing, analyzing, and comparing experiment results.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ..evaluation.metrics import (
    accuracy,
    adjacent_agreement,
    compute_all_metrics,
    mean_absolute_error,
    quadratic_weighted_kappa,
    root_mean_squared_error,
)
from .config import ExperimentConfig
from .judge import JudgeScore
from .student import StudentAnswer


@dataclass
class JudgeMetrics:
    """
    Metrics for a single judge's performance.

    Args:
        judge_name: Name of the judge
        judge_type: Type of judge (steered_llm, unsteered_llm, claude_api)
        qwk: Quadratic Weighted Kappa
        lwk: Linear Weighted Kappa
        accuracy: Exact match accuracy
        mae: Mean Absolute Error
        rmse: Root Mean Squared Error
        adjacent_agreement: Proportion within 1 point
        n_samples: Number of samples scored
        parse_failures: Number of failed score parses
        avg_scoring_time: Average time per score
        score_distribution: Distribution of assigned scores
    """

    judge_name: str
    judge_type: str
    qwk: float
    lwk: float
    accuracy: float
    mae: float
    rmse: float
    adjacent_agreement: float
    n_samples: int
    parse_failures: int
    avg_scoring_time: float
    score_distribution: Dict[int, int] = field(default_factory=dict)

    @property
    def parse_failure_rate(self) -> float:
        """Rate of parse failures."""
        total = self.n_samples + self.parse_failures
        return self.parse_failures / total if total > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "judge_name": self.judge_name,
            "judge_type": self.judge_type,
            "qwk": self.qwk,
            "lwk": self.lwk,
            "accuracy": self.accuracy,
            "mae": self.mae,
            "rmse": self.rmse,
            "adjacent_agreement": self.adjacent_agreement,
            "n_samples": self.n_samples,
            "parse_failures": self.parse_failures,
            "parse_failure_rate": self.parse_failure_rate,
            "avg_scoring_time": self.avg_scoring_time,
            "score_distribution": self.score_distribution,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JudgeMetrics":
        """Create from dictionary."""
        return cls(
            judge_name=data["judge_name"],
            judge_type=data["judge_type"],
            qwk=data["qwk"],
            lwk=data["lwk"],
            accuracy=data["accuracy"],
            mae=data["mae"],
            rmse=data["rmse"],
            adjacent_agreement=data["adjacent_agreement"],
            n_samples=data["n_samples"],
            parse_failures=data["parse_failures"],
            avg_scoring_time=data["avg_scoring_time"],
            score_distribution=data.get("score_distribution", {}),
        )

    @classmethod
    def from_scores(
        cls,
        judge_name: str,
        judge_type: str,
        scores: List[JudgeScore],
        true_scores: List[int],
        min_rating: int = 1,
        max_rating: int = 10,
    ) -> "JudgeMetrics":
        """
        Compute metrics from a list of judge scores.

        Args:
            judge_name: Name of the judge
            judge_type: Type of judge
            scores: List of JudgeScore objects
            true_scores: Corresponding true scores
            min_rating: Minimum score value for metrics
            max_rating: Maximum score value for metrics

        Returns:
            JudgeMetrics with computed values
        """
        # Filter out parse failures
        valid_pairs = [
            (s.score, t)
            for s, t in zip(scores, true_scores)
            if s.score is not None
        ]

        parse_failures = len(scores) - len(valid_pairs)

        if not valid_pairs:
            return cls(
                judge_name=judge_name,
                judge_type=judge_type,
                qwk=0.0,
                lwk=0.0,
                accuracy=0.0,
                mae=0.0,
                rmse=0.0,
                adjacent_agreement=0.0,
                n_samples=0,
                parse_failures=parse_failures,
                avg_scoring_time=0.0,
            )

        y_pred, y_true = zip(*valid_pairs)
        y_pred = list(y_pred)
        y_true = list(y_true)

        metrics = compute_all_metrics(y_true, y_pred, min_rating, max_rating)

        # Compute score distribution
        score_dist = {}
        for s in y_pred:
            score_dist[s] = score_dist.get(s, 0) + 1

        # Compute average scoring time
        total_time = sum(s.scoring_time for s in scores)
        avg_time = total_time / len(scores) if scores else 0.0

        return cls(
            judge_name=judge_name,
            judge_type=judge_type,
            qwk=metrics["qwk"],
            lwk=metrics["lwk"],
            accuracy=metrics["accuracy"],
            mae=metrics["mae"],
            rmse=metrics["rmse"],
            adjacent_agreement=metrics["adjacent_agreement"],
            n_samples=len(valid_pairs),
            parse_failures=parse_failures,
            avg_scoring_time=avg_time,
            score_distribution=score_dist,
        )


@dataclass
class ExperimentResult:
    """
    Complete results from an experiment run.

    Args:
        config: The experiment configuration
        student_answers: Generated student answers
        judge_scores: Scores from each judge {judge_name: [scores]}
        judge_metrics: Computed metrics for each judge {judge_name: metrics}
        metadata: Additional experiment metadata
    """

    config: ExperimentConfig
    student_answers: List[StudentAnswer]
    judge_scores: Dict[str, List[JudgeScore]]
    judge_metrics: Dict[str, JudgeMetrics]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        """Number of samples in the experiment."""
        return len(self.student_answers)

    @property
    def judge_names(self) -> List[str]:
        """Names of all judges."""
        return list(self.judge_metrics.keys())

    def get_metrics(self, judge_name: str) -> Optional[JudgeMetrics]:
        """Get metrics for a specific judge."""
        return self.judge_metrics.get(judge_name)

    def get_best_judge(self, metric: str = "qwk") -> Tuple[str, float]:
        """
        Get the judge with the best performance on a metric.

        Args:
            metric: Metric to compare (qwk, accuracy, mae, etc.)

        Returns:
            Tuple of (judge_name, metric_value)
        """
        best_name = None
        best_value = None

        for name, metrics in self.judge_metrics.items():
            value = getattr(metrics, metric, None)
            if value is None:
                continue

            # For MAE and RMSE, lower is better
            if metric in ("mae", "rmse"):
                if best_value is None or value < best_value:
                    best_name = name
                    best_value = value
            else:
                if best_value is None or value > best_value:
                    best_name = name
                    best_value = value

        return best_name, best_value

    def inter_judge_agreement(self) -> Dict[str, Dict[str, float]]:
        """
        Compute pairwise agreement between judges using QWK.

        Returns:
            Dict mapping judge pairs to QWK scores
        """
        agreements = {}
        judge_names = list(self.judge_scores.keys())

        for i, name1 in enumerate(judge_names):
            for name2 in judge_names[i + 1:]:
                scores1 = self.judge_scores[name1]
                scores2 = self.judge_scores[name2]

                # Get valid pairs where both judges parsed successfully
                valid_pairs = []
                for s1, s2 in zip(scores1, scores2):
                    if s1.score is not None and s2.score is not None:
                        valid_pairs.append((s1.score, s2.score))

                if valid_pairs:
                    y1, y2 = zip(*valid_pairs)
                    qwk = quadratic_weighted_kappa(list(y1), list(y2))
                else:
                    qwk = 0.0

                key = f"{name1}_vs_{name2}"
                agreements[key] = {
                    "qwk": qwk,
                    "n_valid": len(valid_pairs),
                }

        return agreements

    def summary(self) -> str:
        """Generate a summary report of the experiment."""
        lines = [
            "=" * 60,
            f"Experiment: {self.config.name}",
            "=" * 60,
            "",
            f"Student Model: {self.config.student.model_name}",
        ]

        if self.config.student.steering:
            lines.append(
                f"Student Steering: {self.config.student.steering.traits} "
                f"(coeffs={self.config.student.steering.coefficients})"
            )
        else:
            lines.append("Student Steering: None")

        lines.extend([
            f"Samples: {self.n_samples}",
            "",
            "Judge Results:",
            "-" * 60,
        ])

        for name, metrics in self.judge_metrics.items():
            lines.extend([
                f"\n  {name} ({metrics.judge_type}):",
                f"    QWK:      {metrics.qwk:.4f}",
                f"    Accuracy: {metrics.accuracy:.4f}",
                f"    MAE:      {metrics.mae:.4f}",
                f"    Adjacent: {metrics.adjacent_agreement:.4f}",
                f"    Parse failures: {metrics.parse_failures} "
                f"({metrics.parse_failure_rate:.1%})",
            ])

        # Inter-judge agreement
        if len(self.judge_metrics) > 1:
            agreements = self.inter_judge_agreement()
            lines.extend([
                "",
                "Inter-Judge Agreement:",
                "-" * 60,
            ])
            for pair, data in agreements.items():
                lines.append(f"  {pair}: QWK={data['qwk']:.4f} (n={data['n_valid']})")

        lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "config": self.config.to_dict(),
            "student_answers": [a.to_dict() for a in self.student_answers],
            "judge_scores": {
                name: [s.to_dict() for s in scores]
                for name, scores in self.judge_scores.items()
            },
            "judge_metrics": {
                name: m.to_dict()
                for name, m in self.judge_metrics.items()
            },
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentResult":
        """Create from dictionary."""
        return cls(
            config=ExperimentConfig.from_dict(data["config"]),
            student_answers=[
                StudentAnswer.from_dict(a) for a in data["student_answers"]
            ],
            judge_scores={
                name: [JudgeScore.from_dict(s) for s in scores]
                for name, scores in data["judge_scores"].items()
            },
            judge_metrics={
                name: JudgeMetrics.from_dict(m)
                for name, m in data["judge_metrics"].items()
            },
            metadata=data.get("metadata", {}),
        )

    def save(self, path: Union[str, Path]) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentResult":
        """Load results from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


class ResultsManager:
    """
    Manages saving, loading, and comparing experiment results.

    Example:
        >>> manager = ResultsManager("outputs/experiments")
        >>> manager.save(result)
        >>> results = manager.list_experiments()
        >>> comparison = manager.compare(["exp1", "exp2"])
    """

    def __init__(self, base_dir: Union[str, Path] = "outputs/experiments"):
        """
        Initialize the results manager.

        Args:
            base_dir: Base directory for experiment outputs
        """
        self.base_dir = Path(base_dir)

    def save(self, result: ExperimentResult) -> Path:
        """
        Save experiment results.

        Args:
            result: Experiment result to save

        Returns:
            Path to saved file
        """
        # Create experiment directory
        exp_dir = self.base_dir / result.config.name
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Generate timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results_{timestamp}.json"
        path = exp_dir / filename

        result.save(path)

        # Also save config separately for easy access
        config_path = exp_dir / "config.yaml"
        if not config_path.exists():
            result.config.to_yaml(config_path)

        return path

    def load(self, experiment_name: str, filename: Optional[str] = None) -> ExperimentResult:
        """
        Load experiment results.

        Args:
            experiment_name: Name of the experiment
            filename: Specific results file (latest if None)

        Returns:
            ExperimentResult
        """
        exp_dir = self.base_dir / experiment_name

        if filename:
            path = exp_dir / filename
        else:
            # Get most recent results file
            result_files = sorted(exp_dir.glob("results_*.json"))
            if not result_files:
                raise FileNotFoundError(f"No results found for {experiment_name}")
            path = result_files[-1]

        return ExperimentResult.load(path)

    def list_experiments(self) -> List[str]:
        """List all experiment names."""
        if not self.base_dir.exists():
            return []
        return sorted([d.name for d in self.base_dir.iterdir() if d.is_dir()])

    def list_results(self, experiment_name: str) -> List[str]:
        """List all results files for an experiment."""
        exp_dir = self.base_dir / experiment_name
        if not exp_dir.exists():
            return []
        return sorted([f.name for f in exp_dir.glob("results_*.json")])

    def compare(
        self,
        experiment_names: List[str],
        metric: str = "qwk",
    ) -> str:
        """
        Compare results across experiments.

        Args:
            experiment_names: Names of experiments to compare
            metric: Metric to compare

        Returns:
            Formatted comparison table
        """
        results = [self.load(name) for name in experiment_names]

        # Collect all judge names
        all_judges = set()
        for r in results:
            all_judges.update(r.judge_names)
        all_judges = sorted(all_judges)

        # Build comparison table
        lines = [
            f"Comparison: {metric.upper()}",
            "=" * 80,
            "",
        ]

        # Header
        header = "| Experiment".ljust(30) + " |"
        for judge in all_judges:
            header += f" {judge[:12]:^12} |"
        lines.append(header)
        lines.append("|" + "-" * 29 + "|" + ("|" + "-" * 13) * len(all_judges) + "|")

        # Rows
        for result in results:
            row = f"| {result.config.name[:28]:<28} |"
            for judge in all_judges:
                metrics = result.get_metrics(judge)
                if metrics:
                    value = getattr(metrics, metric, None)
                    row += f" {value:>10.4f}   |" if value else "     N/A     |"
                else:
                    row += "     N/A     |"
            lines.append(row)

        return "\n".join(lines)

    def generate_report(self, experiment_name: str) -> str:
        """
        Generate a detailed report for an experiment.

        Args:
            experiment_name: Name of the experiment

        Returns:
            Formatted report string
        """
        result = self.load(experiment_name)
        return result.summary()
