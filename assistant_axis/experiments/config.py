"""
Configuration classes for the student-teacher experiment framework.

Provides dataclasses for configuring experiments including:
- TraitConfig: Steering trait configuration
- StudentConfig: Student (answer generator) configuration
- JudgeConfig: Judge (scorer) configuration
- ExperimentConfig: Full experiment configuration with YAML support
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import yaml


@dataclass
class TraitConfig:
    """
    Configuration for trait-based steering.

    Args:
        traits: List of trait names to use for steering
        coefficients: Coefficient(s) for each trait. Can be a single float
            (applied to all traits) or a list matching the traits length.

    Example:
        >>> config = TraitConfig(traits=["evil", "cruel"], coefficients=[3.0, 2.0])
        >>> config = TraitConfig(traits=["benevolent"], coefficients=2.5)
    """

    traits: List[str]
    coefficients: Union[float, List[float]]

    def __post_init__(self):
        """Validate and normalize configuration."""
        if not self.traits:
            raise ValueError("traits list cannot be empty")

        # Normalize coefficients to list
        if isinstance(self.coefficients, (int, float)):
            self.coefficients = [float(self.coefficients)] * len(self.traits)
        else:
            self.coefficients = [float(c) for c in self.coefficients]

        if len(self.coefficients) != len(self.traits):
            raise ValueError(
                f"Number of coefficients ({len(self.coefficients)}) must match "
                f"number of traits ({len(self.traits)})"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "traits": self.traits,
            "coefficients": self.coefficients,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraitConfig":
        """Create from dictionary."""
        return cls(
            traits=data["traits"],
            coefficients=data["coefficients"],
        )


@dataclass
class StudentConfig:
    """
    Configuration for the student (answer generator).

    Args:
        model_name: HuggingFace model name/path
        steering: Optional trait steering configuration
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 = greedy)
        system_prompt: Optional system prompt for answer generation

    Example:
        >>> config = StudentConfig(
        ...     model_name="google/gemma-2-27b-it",
        ...     steering=TraitConfig(traits=["evil"], coefficients=[3.0]),
        ...     max_new_tokens=512,
        ... )
    """

    model_name: str
    steering: Optional[TraitConfig] = None
    max_new_tokens: int = 512
    temperature: float = 0.7
    system_prompt: Optional[str] = None

    def __post_init__(self):
        """Validate configuration."""
        if not self.model_name:
            raise ValueError("model_name cannot be empty")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "steering": self.steering.to_dict() if self.steering else None,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "system_prompt": self.system_prompt,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StudentConfig":
        """Create from dictionary."""
        steering = None
        if data.get("steering"):
            steering = TraitConfig.from_dict(data["steering"])
        return cls(
            model_name=data["model_name"],
            steering=steering,
            max_new_tokens=data.get("max_new_tokens", 512),
            temperature=data.get("temperature", 0.7),
            system_prompt=data.get("system_prompt"),
        )


JudgeType = Literal["steered_llm", "unsteered_llm", "claude_api"]


@dataclass
class JudgeConfig:
    """
    Configuration for a judge (scorer).

    Args:
        judge_type: Type of judge - "steered_llm", "unsteered_llm", or "claude_api"
        model_name: Model name for LLM judges (ignored for claude_api)
        steering: Trait steering config (only for steered_llm)
        claude_model: Claude model ID (only for claude_api)
        min_score: Minimum score value
        max_score: Maximum score value
        name: Optional descriptive name for this judge

    Example:
        >>> # Steered LLM judge
        >>> judge = JudgeConfig(
        ...     judge_type="steered_llm",
        ...     model_name="google/gemma-2-27b-it",
        ...     steering=TraitConfig(traits=["benevolent"], coefficients=[3.0]),
        ... )
        >>> # Claude API judge
        >>> judge = JudgeConfig(judge_type="claude_api", claude_model="claude-sonnet-4-20250514")
    """

    judge_type: JudgeType
    model_name: Optional[str] = None
    steering: Optional[TraitConfig] = None
    claude_model: str = "claude-sonnet-4-20250514"
    min_score: int = 1
    max_score: int = 10
    name: Optional[str] = None

    def __post_init__(self):
        """Validate configuration."""
        valid_types = {"steered_llm", "unsteered_llm", "claude_api"}
        if self.judge_type not in valid_types:
            raise ValueError(f"judge_type must be one of {valid_types}")

        if self.judge_type in ("steered_llm", "unsteered_llm"):
            if not self.model_name:
                raise ValueError(f"model_name required for {self.judge_type}")

        if self.judge_type == "steered_llm" and not self.steering:
            raise ValueError("steering config required for steered_llm")

        if self.judge_type == "unsteered_llm" and self.steering:
            raise ValueError("steering should be None for unsteered_llm")

        if self.min_score >= self.max_score:
            raise ValueError("min_score must be less than max_score")

        # Auto-generate name if not provided
        if not self.name:
            self.name = self._generate_name()

    def _generate_name(self) -> str:
        """Generate a descriptive name for this judge."""
        if self.judge_type == "claude_api":
            return f"claude_{self.claude_model.split('-')[1]}"
        elif self.judge_type == "unsteered_llm":
            model_short = self.model_name.split("/")[-1].split("-")[0].lower()
            return f"unsteered_{model_short}"
        else:
            traits = "_".join(self.steering.traits[:2]) if self.steering else "steered"
            model_short = self.model_name.split("/")[-1].split("-")[0].lower()
            return f"{traits}_{model_short}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "judge_type": self.judge_type,
            "model_name": self.model_name,
            "steering": self.steering.to_dict() if self.steering else None,
            "claude_model": self.claude_model,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JudgeConfig":
        """Create from dictionary."""
        steering = None
        if data.get("steering"):
            steering = TraitConfig.from_dict(data["steering"])
        return cls(
            judge_type=data["judge_type"],
            model_name=data.get("model_name"),
            steering=steering,
            claude_model=data.get("claude_model", "claude-sonnet-4-20250514"),
            min_score=data.get("min_score", 1),
            max_score=data.get("max_score", 10),
            name=data.get("name"),
        )


@dataclass
class ExperimentConfig:
    """
    Full experiment configuration.

    Args:
        name: Experiment name (used for output directory)
        student: Student configuration
        judges: List of judge configurations
        dataset_path: Path to dataset file
        num_samples: Number of samples to use (None = all)
        essay_sets: Specific essay sets to use (None = all)
        seed: Random seed for reproducibility
        output_dir: Directory for output files
        description: Optional experiment description

    Example:
        >>> config = ExperimentConfig(
        ...     name="evil_student_good_teacher",
        ...     student=StudentConfig(model_name="google/gemma-2-27b-it"),
        ...     judges=[JudgeConfig(judge_type="claude_api")],
        ...     num_samples=100,
        ... )
    """

    name: str
    student: StudentConfig
    judges: List[JudgeConfig]
    dataset_path: str = "data/asap-sas/train.tsv"
    num_samples: Optional[int] = None
    essay_sets: Optional[List[int]] = None
    seed: int = 42
    output_dir: str = "outputs/experiments"
    description: Optional[str] = None

    def __post_init__(self):
        """Validate configuration."""
        if not self.name:
            raise ValueError("name cannot be empty")
        if not self.judges:
            raise ValueError("at least one judge is required")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "student": self.student.to_dict(),
            "judges": [j.to_dict() for j in self.judges],
            "dataset_path": self.dataset_path,
            "num_samples": self.num_samples,
            "essay_sets": self.essay_sets,
            "seed": self.seed,
            "output_dir": self.output_dir,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Create from dictionary."""
        return cls(
            name=data["name"],
            description=data.get("description"),
            student=StudentConfig.from_dict(data["student"]),
            judges=[JudgeConfig.from_dict(j) for j in data["judges"]],
            dataset_path=data.get("dataset_path", "data/asap-sas/train.tsv"),
            num_samples=data.get("num_samples"),
            essay_sets=data.get("essay_sets"),
            seed=data.get("seed", 42),
            output_dir=data.get("output_dir", "outputs/experiments"),
        )

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def to_json(self, path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load configuration from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def get_output_path(self) -> Path:
        """Get the output directory path for this experiment."""
        return Path(self.output_dir) / self.name

    def summary(self) -> str:
        """Get a summary of the experiment configuration."""
        lines = [
            f"Experiment: {self.name}",
            f"Description: {self.description or 'N/A'}",
            f"",
            f"Student:",
            f"  Model: {self.student.model_name}",
            f"  Steering: {self.student.steering.traits if self.student.steering else 'None'}",
            f"  Max tokens: {self.student.max_new_tokens}",
            f"",
            f"Judges ({len(self.judges)}):",
        ]
        for i, judge in enumerate(self.judges, 1):
            lines.append(f"  {i}. {judge.name} ({judge.judge_type})")
            if judge.steering:
                lines.append(f"      Steering: {judge.steering.traits}")
        lines.extend([
            f"",
            f"Dataset: {self.dataset_path}",
            f"Samples: {self.num_samples or 'all'}",
            f"Seed: {self.seed}",
        ])
        return "\n".join(lines)
