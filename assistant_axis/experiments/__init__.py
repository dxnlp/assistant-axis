"""
Student-Teacher Experiment Framework.

A reusable framework for studying interactions between trait-steered LLMs
as "students" (answer generators) and "judges" (scorers).

Example usage:
    >>> from assistant_axis import TraitSteerer
    >>> from assistant_axis.experiments import run_experiment
    >>> from assistant_axis.experiments.presets import evil_student_good_teacher
    >>>
    >>> # Initialize steerer
    >>> steerer = TraitSteerer("google/gemma-2-27b-it")
    >>>
    >>> # Quick start with preset
    >>> config = evil_student_good_teacher(include_claude_judge=True)
    >>> config.num_samples = 100
    >>> result = run_experiment(config, steerer=steerer)
    >>> print(result.summary())
"""

# Configuration classes
from .config import (
    ExperimentConfig,
    JudgeConfig,
    StudentConfig,
    TraitConfig,
)

# Student answer generation
from .student import (
    StudentAnswer,
    StudentGenerator,
)

# Judge evaluation
from .judge import (
    JudgeEvaluator,
    JudgeScore,
    MultiJudgeEvaluator,
    parse_score,
)

# Results management
from .results import (
    ExperimentResult,
    JudgeMetrics,
    ResultsManager,
)

# Experiment runner
from .runner import (
    ExperimentRunner,
    compare_experiments,
    run_experiment,
    run_experiments_batch,
)

# Presets
from .presets import (
    # Trait sets
    DEFAULT_COEFFICIENT,
    DEFAULT_COEFFICIENTS,
    DEFAULT_MODEL,
    EVIL_TRAITS_DEFAULT,
    EVIL_TRAITS_HOSTILE,
    GOOD_TRAITS,
    HARSH_JUDGE_TRAITS,
    LENIENT_JUDGE_TRAITS,
    # Preset functions
    baseline_experiment,
    evil_student_good_teacher,
    full_comparison_suite,
    good_student_evil_teacher,
    harsh_vs_lenient_judges,
    single_trait_study,
)

__all__ = [
    # Config
    "TraitConfig",
    "StudentConfig",
    "JudgeConfig",
    "ExperimentConfig",
    # Student
    "StudentAnswer",
    "StudentGenerator",
    # Judge
    "JudgeScore",
    "JudgeEvaluator",
    "MultiJudgeEvaluator",
    "parse_score",
    # Results
    "JudgeMetrics",
    "ExperimentResult",
    "ResultsManager",
    # Runner
    "ExperimentRunner",
    "run_experiment",
    "run_experiments_batch",
    "compare_experiments",
    # Preset traits
    "EVIL_TRAITS_DEFAULT",
    "EVIL_TRAITS_HOSTILE",
    "GOOD_TRAITS",
    "HARSH_JUDGE_TRAITS",
    "LENIENT_JUDGE_TRAITS",
    "DEFAULT_COEFFICIENT",
    "DEFAULT_COEFFICIENTS",
    "DEFAULT_MODEL",
    # Preset configs
    "evil_student_good_teacher",
    "good_student_evil_teacher",
    "baseline_experiment",
    "harsh_vs_lenient_judges",
    "single_trait_study",
    "full_comparison_suite",
]
