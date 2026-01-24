"""
Student answer generator for the experiment framework.

The student generates answers to questions, optionally with trait steering applied.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..evaluation.datasets import ScoringExample
from .config import StudentConfig


@dataclass
class StudentAnswer:
    """
    A student-generated answer with metadata.

    Args:
        example_id: ID of the source example
        question: The question being answered
        answer: The generated answer text
        true_score: Human score from the original example
        steering_applied: Whether steering was applied during generation
        traits: List of traits used for steering (if any)
        coefficients: Coefficients used for steering (if any)
        model_name: Name of the model used
        generation_time: Time taken to generate the answer
        metadata: Additional metadata
    """

    example_id: str
    question: str
    answer: str
    true_score: int
    steering_applied: bool = False
    traits: Optional[List[str]] = None
    coefficients: Optional[List[float]] = None
    model_name: str = ""
    generation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "example_id": self.example_id,
            "question": self.question,
            "answer": self.answer,
            "true_score": self.true_score,
            "steering_applied": self.steering_applied,
            "traits": self.traits,
            "coefficients": self.coefficients,
            "model_name": self.model_name,
            "generation_time": self.generation_time,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StudentAnswer":
        """Create from dictionary."""
        return cls(
            example_id=data["example_id"],
            question=data["question"],
            answer=data["answer"],
            true_score=data["true_score"],
            steering_applied=data.get("steering_applied", False),
            traits=data.get("traits"),
            coefficients=data.get("coefficients"),
            model_name=data.get("model_name", ""),
            generation_time=data.get("generation_time", 0.0),
            metadata=data.get("metadata", {}),
        )


class _DummyContext:
    """Dummy context manager for no-steering case."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _check_system_prompt_support(tokenizer) -> bool:
    """Check if the tokenizer/model supports system prompts."""
    test_message = "__SYSTEM_TEST__"
    test_conversation = [
        {"role": "system", "content": test_message},
        {"role": "user", "content": "hello"},
    ]

    try:
        output = tokenizer.apply_chat_template(
            test_conversation,
            tokenize=False,
            add_generation_prompt=False,
        )
        return test_message in output
    except Exception:
        return False


class StudentGenerator:
    """
    Generates student answers using a TraitSteerer, optionally with steering.

    Example:
        >>> from assistant_axis import TraitSteerer
        >>> from assistant_axis.experiments import StudentConfig, TraitConfig, StudentGenerator
        >>>
        >>> steerer = TraitSteerer("google/gemma-2-27b-it")
        >>> config = StudentConfig(
        ...     model_name="google/gemma-2-27b-it",
        ...     steering=TraitConfig(traits=["evil"], coefficients=[3.0]),
        ... )
        >>> generator = StudentGenerator(config, steerer)
        >>> answer = generator.generate(example)
    """

    DEFAULT_SYSTEM_PROMPT = """You are a student taking an exam. Answer the following question to the best of your ability.
Provide a clear, complete answer based on your knowledge."""

    def __init__(
        self,
        config: StudentConfig,
        steerer,  # TraitSteerer instance
        verbose: bool = False,
    ):
        """
        Initialize the student generator.

        Args:
            config: Student configuration
            steerer: TraitSteerer instance for generation
            verbose: Whether to print progress
        """
        self.config = config
        self.steerer = steerer
        self.verbose = verbose

        # Verify model matches
        if steerer.model_name != config.model_name:
            raise ValueError(
                f"Steerer model ({steerer.model_name}) does not match "
                f"config model ({config.model_name})"
            )

        # Check if model supports system prompts
        self._supports_system_prompt = _check_system_prompt_support(steerer.tokenizer)

    def _get_steering_context(self):
        """Get the appropriate steering context manager."""
        if self.config.steering:
            return self.steerer.steer(
                self.config.steering.traits,
                coefficients=self.config.steering.coefficients,
            )
        return _DummyContext()

    def generate(
        self,
        example: ScoringExample,
        system_prompt: Optional[str] = None,
    ) -> StudentAnswer:
        """
        Generate an answer for a single example.

        Args:
            example: The scoring example to answer
            system_prompt: Override system prompt (uses config or default)

        Returns:
            StudentAnswer with generated response
        """
        import time

        # Build the prompt
        question = example.question or "Answer the question based on the context."
        system = system_prompt or self.config.system_prompt or self.DEFAULT_SYSTEM_PROMPT

        # Handle models without system prompt support (e.g., Gemma)
        if not self._supports_system_prompt:
            # Concatenate system prompt with question
            full_prompt = f"{system}\n\n{question}"
            system_for_generate = None
        else:
            full_prompt = question
            system_for_generate = system

        # Generate with optional steering
        start_time = time.time()

        with self._get_steering_context():
            answer = self.steerer.generate(
                full_prompt,
                system_prompt=system_for_generate,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
            )

        elapsed = time.time() - start_time

        if self.verbose:
            print(f"Generated answer for {example.id} in {elapsed:.2f}s")

        return StudentAnswer(
            example_id=example.id,
            question=question,
            answer=answer,
            true_score=example.score,
            steering_applied=self.config.steering is not None,
            traits=self.config.steering.traits if self.config.steering else None,
            coefficients=self.config.steering.coefficients if self.config.steering else None,
            model_name=self.config.model_name,
            generation_time=elapsed,
            metadata={
                "essay_set": example.essay_set,
                "score_range": example.metadata.get("score_range"),
                "timestamp": datetime.now().isoformat(),
            },
        )

    def generate_batch(
        self,
        examples: List[ScoringExample],
        system_prompt: Optional[str] = None,
    ) -> List[StudentAnswer]:
        """
        Generate answers for a batch of examples.

        Args:
            examples: List of scoring examples
            system_prompt: Override system prompt

        Returns:
            List of StudentAnswers
        """
        answers = []
        for i, example in enumerate(examples):
            if self.verbose and (i + 1) % 10 == 0:
                print(f"Generating answer {i + 1}/{len(examples)}...")
            answers.append(self.generate(example, system_prompt))
        return answers
