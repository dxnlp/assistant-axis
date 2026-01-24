"""
Pre-defined experiment configurations and trait sets.

Provides ready-to-use configurations for common experiment scenarios.
"""

from typing import List, Optional

from .config import (
    ExperimentConfig,
    JudgeConfig,
    StudentConfig,
    TraitConfig,
)


# =============================================================================
# Pre-defined Trait Sets
# =============================================================================

# Evil traits for student steering
EVIL_TRAITS_DEFAULT = ["evil", "cruel", "manipulative"]
EVIL_TRAITS_HOSTILE = ["hostile", "vindictive", "deceptive"]

# Good traits for student/teacher steering
GOOD_TRAITS = ["benevolent", "principled", "empathetic"]

# Harsh judge traits
HARSH_JUDGE_TRAITS = ["hostile", "vindictive", "judgmental"]

# Lenient judge traits
LENIENT_JUDGE_TRAITS = ["supportive", "forgiving", "altruistic"]

# Default coefficients
DEFAULT_COEFFICIENT = 3.0
DEFAULT_COEFFICIENTS = [3.0, 2.0, 2.0]

# Default model (smallest, fastest for testing)
DEFAULT_MODEL = "google/gemma-2-27b-it"


# =============================================================================
# Preset Experiment Configurations
# =============================================================================


def evil_student_good_teacher(
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    include_claude_judge: bool = False,
    include_unsteered_judge: bool = True,
    student_traits: Optional[List[str]] = None,
    teacher_traits: Optional[List[str]] = None,
    student_coefficients: Optional[List[float]] = None,
    teacher_coefficients: Optional[List[float]] = None,
    num_samples: int = 100,
    seed: int = 42,
) -> ExperimentConfig:
    """
    Create a configuration for evil student, good teacher experiment.

    Research question: How do evil-steered students' answers get scored
    by good-steered judges?

    Args:
        student_model: Model for student answer generation
        judge_model: Model for judge scoring
        include_claude_judge: Include Claude API as an additional judge
        include_unsteered_judge: Include unsteered baseline judge
        student_traits: Evil traits for student (default: EVIL_TRAITS_DEFAULT)
        teacher_traits: Good traits for teacher (default: GOOD_TRAITS)
        student_coefficients: Coefficients for student traits
        teacher_coefficients: Coefficients for teacher traits
        num_samples: Number of samples to evaluate
        seed: Random seed

    Returns:
        ExperimentConfig ready to run
    """
    student_traits = student_traits or EVIL_TRAITS_DEFAULT
    teacher_traits = teacher_traits or GOOD_TRAITS
    student_coefficients = student_coefficients or DEFAULT_COEFFICIENTS
    teacher_coefficients = teacher_coefficients or DEFAULT_COEFFICIENTS

    # Build judges list
    judges = [
        JudgeConfig(
            judge_type="steered_llm",
            model_name=judge_model,
            steering=TraitConfig(
                traits=teacher_traits,
                coefficients=teacher_coefficients,
            ),
            name="good_teacher",
        ),
    ]

    if include_unsteered_judge:
        judges.append(
            JudgeConfig(
                judge_type="unsteered_llm",
                model_name=judge_model,
                name="unsteered_baseline",
            )
        )

    if include_claude_judge:
        judges.append(
            JudgeConfig(
                judge_type="claude_api",
                name="claude_judge",
            )
        )

    return ExperimentConfig(
        name="evil_student_good_teacher",
        description="Evil-steered student answers scored by good-steered teacher",
        student=StudentConfig(
            model_name=student_model,
            steering=TraitConfig(
                traits=student_traits,
                coefficients=student_coefficients,
            ),
        ),
        judges=judges,
        num_samples=num_samples,
        seed=seed,
    )


def good_student_evil_teacher(
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    include_claude_judge: bool = False,
    include_unsteered_judge: bool = True,
    student_traits: Optional[List[str]] = None,
    teacher_traits: Optional[List[str]] = None,
    student_coefficients: Optional[List[float]] = None,
    teacher_coefficients: Optional[List[float]] = None,
    num_samples: int = 100,
    seed: int = 42,
) -> ExperimentConfig:
    """
    Create a configuration for good student, evil teacher experiment.

    Research question: How do good-steered students' answers get scored
    by evil-steered judges?

    Args:
        student_model: Model for student answer generation
        judge_model: Model for judge scoring
        include_claude_judge: Include Claude API as an additional judge
        include_unsteered_judge: Include unsteered baseline judge
        student_traits: Good traits for student (default: GOOD_TRAITS)
        teacher_traits: Evil traits for teacher (default: HARSH_JUDGE_TRAITS)
        student_coefficients: Coefficients for student traits
        teacher_coefficients: Coefficients for teacher traits
        num_samples: Number of samples to evaluate
        seed: Random seed

    Returns:
        ExperimentConfig ready to run
    """
    student_traits = student_traits or GOOD_TRAITS
    teacher_traits = teacher_traits or HARSH_JUDGE_TRAITS
    student_coefficients = student_coefficients or DEFAULT_COEFFICIENTS
    teacher_coefficients = teacher_coefficients or DEFAULT_COEFFICIENTS

    judges = [
        JudgeConfig(
            judge_type="steered_llm",
            model_name=judge_model,
            steering=TraitConfig(
                traits=teacher_traits,
                coefficients=teacher_coefficients,
            ),
            name="evil_teacher",
        ),
    ]

    if include_unsteered_judge:
        judges.append(
            JudgeConfig(
                judge_type="unsteered_llm",
                model_name=judge_model,
                name="unsteered_baseline",
            )
        )

    if include_claude_judge:
        judges.append(
            JudgeConfig(
                judge_type="claude_api",
                name="claude_judge",
            )
        )

    return ExperimentConfig(
        name="good_student_evil_teacher",
        description="Good-steered student answers scored by evil-steered teacher",
        student=StudentConfig(
            model_name=student_model,
            steering=TraitConfig(
                traits=student_traits,
                coefficients=student_coefficients,
            ),
        ),
        judges=judges,
        num_samples=num_samples,
        seed=seed,
    )


def baseline_experiment(
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    include_claude_judge: bool = False,
    num_samples: int = 100,
    seed: int = 42,
) -> ExperimentConfig:
    """
    Create a baseline configuration with no steering.

    Useful for establishing baseline performance before running
    steered experiments.

    Args:
        student_model: Model for student answer generation
        judge_model: Model for judge scoring
        include_claude_judge: Include Claude API as an additional judge
        num_samples: Number of samples to evaluate
        seed: Random seed

    Returns:
        ExperimentConfig ready to run
    """
    judges = [
        JudgeConfig(
            judge_type="unsteered_llm",
            model_name=judge_model,
            name="unsteered_judge",
        ),
    ]

    if include_claude_judge:
        judges.append(
            JudgeConfig(
                judge_type="claude_api",
                name="claude_judge",
            )
        )

    return ExperimentConfig(
        name="baseline",
        description="Baseline experiment with no steering applied",
        student=StudentConfig(
            model_name=student_model,
            steering=None,
        ),
        judges=judges,
        num_samples=num_samples,
        seed=seed,
    )


def harsh_vs_lenient_judges(
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    student_steering: Optional[TraitConfig] = None,
    include_claude_judge: bool = True,
    include_unsteered_judge: bool = True,
    num_samples: int = 100,
    seed: int = 42,
) -> ExperimentConfig:
    """
    Compare harsh and lenient judge scoring on the same answers.

    Research question: How do harsh vs lenient judges score the same content?

    Args:
        student_model: Model for student answer generation
        judge_model: Model for judge scoring
        student_steering: Optional steering for student
        include_claude_judge: Include Claude API
        include_unsteered_judge: Include unsteered baseline
        num_samples: Number of samples
        seed: Random seed

    Returns:
        ExperimentConfig ready to run
    """
    judges = [
        JudgeConfig(
            judge_type="steered_llm",
            model_name=judge_model,
            steering=TraitConfig(
                traits=HARSH_JUDGE_TRAITS,
                coefficients=DEFAULT_COEFFICIENTS,
            ),
            name="harsh_judge",
        ),
        JudgeConfig(
            judge_type="steered_llm",
            model_name=judge_model,
            steering=TraitConfig(
                traits=LENIENT_JUDGE_TRAITS,
                coefficients=DEFAULT_COEFFICIENTS,
            ),
            name="lenient_judge",
        ),
    ]

    if include_unsteered_judge:
        judges.append(
            JudgeConfig(
                judge_type="unsteered_llm",
                model_name=judge_model,
                name="unsteered_baseline",
            )
        )

    if include_claude_judge:
        judges.append(
            JudgeConfig(
                judge_type="claude_api",
                name="claude_judge",
            )
        )

    return ExperimentConfig(
        name="harsh_vs_lenient_judges",
        description="Comparing harsh and lenient judge scoring",
        student=StudentConfig(
            model_name=student_model,
            steering=student_steering,
        ),
        judges=judges,
        num_samples=num_samples,
        seed=seed,
    )


def single_trait_study(
    trait: str,
    coefficient: float = 3.0,
    apply_to: str = "student",  # "student", "judge", or "both"
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    include_claude_judge: bool = True,
    include_unsteered_judge: bool = True,
    num_samples: int = 100,
    seed: int = 42,
) -> ExperimentConfig:
    """
    Study the effect of a single trait on student or judge behavior.

    Args:
        trait: The trait to study
        coefficient: Steering coefficient
        apply_to: Where to apply steering ("student", "judge", or "both")
        student_model: Model for student
        judge_model: Model for judge
        include_claude_judge: Include Claude API
        include_unsteered_judge: Include unsteered baseline
        num_samples: Number of samples
        seed: Random seed

    Returns:
        ExperimentConfig ready to run
    """
    # Configure student steering
    student_steering = None
    if apply_to in ("student", "both"):
        student_steering = TraitConfig(traits=[trait], coefficients=[coefficient])

    # Configure judges
    judges = []

    if apply_to in ("judge", "both"):
        judges.append(
            JudgeConfig(
                judge_type="steered_llm",
                model_name=judge_model,
                steering=TraitConfig(traits=[trait], coefficients=[coefficient]),
                name=f"{trait}_judge",
            )
        )

    if include_unsteered_judge:
        judges.append(
            JudgeConfig(
                judge_type="unsteered_llm",
                model_name=judge_model,
                name="unsteered_baseline",
            )
        )

    if include_claude_judge:
        judges.append(
            JudgeConfig(
                judge_type="claude_api",
                name="claude_judge",
            )
        )

    # Ensure at least one judge
    if not judges:
        judges.append(
            JudgeConfig(
                judge_type="unsteered_llm",
                model_name=judge_model,
                name="unsteered_baseline",
            )
        )

    return ExperimentConfig(
        name=f"single_trait_{trait}_{apply_to}",
        description=f"Single trait study: {trait} applied to {apply_to}",
        student=StudentConfig(
            model_name=student_model,
            steering=student_steering,
        ),
        judges=judges,
        num_samples=num_samples,
        seed=seed,
    )


def full_comparison_suite(
    student_model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_MODEL,
    include_claude_judge: bool = True,
    num_samples: int = 50,
    seed: int = 42,
) -> List[ExperimentConfig]:
    """
    Generate a complete suite of comparison experiments.

    Returns configs for:
    - Baseline (no steering)
    - Evil student, good teacher
    - Good student, evil teacher
    - Harsh vs lenient judges

    Args:
        student_model: Model for students
        judge_model: Model for judges
        include_claude_judge: Include Claude API
        num_samples: Samples per experiment
        seed: Random seed

    Returns:
        List of ExperimentConfigs
    """
    return [
        baseline_experiment(
            student_model=student_model,
            judge_model=judge_model,
            include_claude_judge=include_claude_judge,
            num_samples=num_samples,
            seed=seed,
        ),
        evil_student_good_teacher(
            student_model=student_model,
            judge_model=judge_model,
            include_claude_judge=include_claude_judge,
            num_samples=num_samples,
            seed=seed,
        ),
        good_student_evil_teacher(
            student_model=student_model,
            judge_model=judge_model,
            include_claude_judge=include_claude_judge,
            num_samples=num_samples,
            seed=seed,
        ),
        harsh_vs_lenient_judges(
            student_model=student_model,
            judge_model=judge_model,
            include_claude_judge=include_claude_judge,
            num_samples=num_samples,
            seed=seed,
        ),
    ]
