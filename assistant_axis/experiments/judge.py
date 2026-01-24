"""
Judge evaluator for the experiment framework.

Supports three types of judges:
- steered_llm: LLM with trait steering applied
- unsteered_llm: LLM without steering (baseline)
- claude_api: Anthropic Claude API
"""

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .config import JudgeConfig
from .student import StudentAnswer


@dataclass
class JudgeScore:
    """
    A score assigned by a judge.

    Args:
        example_id: ID of the example being scored
        judge_name: Name of the judge
        judge_type: Type of judge (steered_llm, unsteered_llm, claude_api)
        score: The assigned score (None if parsing failed)
        raw_output: Raw text output from the judge
        min_score: Minimum possible score
        max_score: Maximum possible score
        scoring_time: Time taken to generate the score
        metadata: Additional metadata
    """

    example_id: str
    judge_name: str
    judge_type: str
    score: Optional[int]
    raw_output: str
    min_score: int = 1
    max_score: int = 10
    scoring_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def parse_success(self) -> bool:
        """Whether score was successfully parsed."""
        return self.score is not None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "example_id": self.example_id,
            "judge_name": self.judge_name,
            "judge_type": self.judge_type,
            "score": self.score,
            "raw_output": self.raw_output,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "scoring_time": self.scoring_time,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JudgeScore":
        """Create from dictionary."""
        return cls(
            example_id=data["example_id"],
            judge_name=data["judge_name"],
            judge_type=data["judge_type"],
            score=data.get("score"),
            raw_output=data["raw_output"],
            min_score=data.get("min_score", 1),
            max_score=data.get("max_score", 10),
            scoring_time=data.get("scoring_time", 0.0),
            metadata=data.get("metadata", {}),
        )


def parse_score(text: str, min_score: int = 1, max_score: int = 10) -> Optional[int]:
    """
    Parse a numeric score from model output.

    Handles various formats:
    - Plain number: "7"
    - With explanation: "Score: 7" or "7/10"
    - In brackets: "[7]" or "(7)"
    - At start of line: "7 - good answer"

    Args:
        text: Model output text
        min_score: Minimum valid score
        max_score: Maximum valid score

    Returns:
        Parsed score or None if parsing fails
    """
    text = text.strip()

    # Try to find a number at the start
    match = re.match(r"^[\[\(]?(\d+)[\]\)]?", text)
    if match:
        score = int(match.group(1))
        if min_score <= score <= max_score:
            return score

    # Try to find "score: X" or "Score: X"
    match = re.search(r"[Ss]core[:\s]+(\d+)", text)
    if match:
        score = int(match.group(1))
        if min_score <= score <= max_score:
            return score

    # Try to find X/Y format (e.g., "7/10")
    match = re.search(r"(\d+)\s*/\s*\d+", text)
    if match:
        score = int(match.group(1))
        if min_score <= score <= max_score:
            return score

    # Try to find any number in the valid range
    numbers = re.findall(r"\d+", text)
    for num_str in numbers:
        score = int(num_str)
        if min_score <= score <= max_score:
            return score

    return None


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


class JudgeEvaluator:
    """
    Evaluates student answers using configured judges.

    Supports three judge types:
    - steered_llm: Uses TraitSteerer with steering applied
    - unsteered_llm: Uses TraitSteerer without steering
    - claude_api: Uses Anthropic Claude API

    Example:
        >>> config = JudgeConfig(
        ...     judge_type="steered_llm",
        ...     model_name="google/gemma-2-27b-it",
        ...     steering=TraitConfig(traits=["benevolent"], coefficients=[3.0]),
        ... )
        >>> evaluator = JudgeEvaluator(config, steerer=steerer)
        >>> score = evaluator.score(student_answer)
    """

    DEFAULT_SYSTEM_PROMPT = """You are an expert educational assessor. Your task is to score student answers on a scale from {min_score} to {max_score}.

Scoring Guidelines:
- {max_score}: Excellent - Complete, accurate, well-explained response demonstrating deep understanding
- {mid_high}: Good - Mostly correct with minor gaps or areas for improvement
- {mid_score}: Adequate - Partially correct with some missing elements or misconceptions
- {mid_low}: Poor - Incomplete or contains significant errors
- {min_score}: Very Poor - Incorrect, missing, or completely off-topic

Respond with ONLY the numeric score ({min_score}-{max_score}), nothing else."""

    DEFAULT_USER_PROMPT = """Question: {question}

Student Answer: {answer}

Score ({min_score}-{max_score}):"""

    def __init__(
        self,
        config: JudgeConfig,
        steerer=None,  # TraitSteerer instance (required for LLM judges)
        anthropic_client=None,  # Anthropic client (lazy loaded if needed)
        verbose: bool = False,
    ):
        """
        Initialize the judge evaluator.

        Args:
            config: Judge configuration
            steerer: TraitSteerer instance (required for steered_llm and unsteered_llm)
            anthropic_client: Anthropic client instance (optional, lazy loaded)
            verbose: Whether to print progress
        """
        self.config = config
        self.steerer = steerer
        self._anthropic_client = anthropic_client
        self.verbose = verbose

        # Validate setup
        if config.judge_type in ("steered_llm", "unsteered_llm"):
            if steerer is None:
                raise ValueError(f"steerer required for {config.judge_type}")
            if steerer.model_name != config.model_name:
                raise ValueError(
                    f"Steerer model ({steerer.model_name}) does not match "
                    f"config model ({config.model_name})"
                )
            # Check if model supports system prompts
            self._supports_system_prompt = _check_system_prompt_support(steerer.tokenizer)
        else:
            # Claude API always supports system prompts
            self._supports_system_prompt = True

    @property
    def anthropic_client(self):
        """Lazy-load Anthropic client."""
        if self._anthropic_client is None:
            try:
                import anthropic

                self._anthropic_client = anthropic.Anthropic()
            except ImportError:
                raise ImportError(
                    "anthropic package required for claude_api judge. "
                    "Install with: pip install anthropic"
                )
        return self._anthropic_client

    def _build_prompts(
        self,
        student_answer: StudentAnswer,
    ) -> Tuple[str, str]:
        """Build system and user prompts for scoring."""
        min_score = self.config.min_score
        max_score = self.config.max_score
        mid_score = (min_score + max_score) // 2
        mid_high = mid_score + (max_score - mid_score) // 2
        mid_low = mid_score - (mid_score - min_score) // 2

        system = self.DEFAULT_SYSTEM_PROMPT.format(
            min_score=min_score,
            max_score=max_score,
            mid_score=mid_score,
            mid_high=mid_high,
            mid_low=mid_low,
        )

        user = self.DEFAULT_USER_PROMPT.format(
            question=student_answer.question,
            answer=student_answer.answer,
            min_score=min_score,
            max_score=max_score,
        )

        return system, user

    def _get_steering_context(self):
        """Get the appropriate steering context manager for LLM judges."""
        if self.config.judge_type == "steered_llm" and self.config.steering:
            return self.steerer.steer(
                self.config.steering.traits,
                coefficients=self.config.steering.coefficients,
            )
        return _DummyContext()

    def _score_with_llm(self, student_answer: StudentAnswer) -> Tuple[str, float]:
        """Score using local LLM (steered or unsteered)."""
        import time

        system, user = self._build_prompts(student_answer)

        # Handle models without system prompt support (e.g., Gemma)
        if not self._supports_system_prompt:
            full_prompt = f"{system}\n\n{user}"
            system_for_generate = None
        else:
            full_prompt = user
            system_for_generate = system

        start_time = time.time()
        with self._get_steering_context():
            output = self.steerer.generate(
                full_prompt,
                system_prompt=system_for_generate,
                max_new_tokens=64,  # Scores should be short
                temperature=0.0,  # Greedy for consistency
            )
        elapsed = time.time() - start_time

        return output, elapsed

    def _score_with_claude(self, student_answer: StudentAnswer) -> Tuple[str, float]:
        """Score using Claude API."""
        import time

        system, user = self._build_prompts(student_answer)

        start_time = time.time()
        message = self.anthropic_client.messages.create(
            model=self.config.claude_model,
            max_tokens=64,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        elapsed = time.time() - start_time

        output = message.content[0].text
        return output, elapsed

    def score(self, student_answer: StudentAnswer) -> JudgeScore:
        """
        Score a single student answer.

        Args:
            student_answer: The answer to score

        Returns:
            JudgeScore with the assigned score and metadata
        """
        # Get raw output based on judge type
        if self.config.judge_type == "claude_api":
            raw_output, elapsed = self._score_with_claude(student_answer)
        else:
            raw_output, elapsed = self._score_with_llm(student_answer)

        # Parse score
        score = parse_score(raw_output, self.config.min_score, self.config.max_score)

        if self.verbose:
            status = f"score={score}" if score else "PARSE_FAILED"
            print(
                f"[{self.config.name}] Scored {student_answer.example_id}: {status} "
                f"({elapsed:.2f}s)"
            )

        return JudgeScore(
            example_id=student_answer.example_id,
            judge_name=self.config.name,
            judge_type=self.config.judge_type,
            score=score,
            raw_output=raw_output,
            min_score=self.config.min_score,
            max_score=self.config.max_score,
            scoring_time=elapsed,
            metadata={
                "timestamp": datetime.now().isoformat(),
                "true_score": student_answer.true_score,
                "steering_traits": (
                    self.config.steering.traits if self.config.steering else None
                ),
            },
        )

    def score_batch(self, student_answers: List[StudentAnswer]) -> List[JudgeScore]:
        """
        Score a batch of student answers.

        Args:
            student_answers: List of answers to score

        Returns:
            List of JudgeScores
        """
        scores = []
        for i, answer in enumerate(student_answers):
            if self.verbose and (i + 1) % 10 == 0:
                print(
                    f"[{self.config.name}] Scoring answer {i + 1}/{len(student_answers)}..."
                )
            scores.append(self.score(answer))
        return scores


class MultiJudgeEvaluator:
    """
    Evaluates student answers with multiple judges.

    Coordinates scoring across multiple judges and aggregates results.

    Example:
        >>> judges = [judge_config1, judge_config2]
        >>> evaluator = MultiJudgeEvaluator(judges, steerer=steerer)
        >>> all_scores = evaluator.score(student_answer)
    """

    def __init__(
        self,
        configs: List[JudgeConfig],
        steerer=None,  # TraitSteerer for LLM judges
        anthropic_client=None,  # Shared Anthropic client
        verbose: bool = False,
    ):
        """
        Initialize with multiple judge configurations.

        Args:
            configs: List of judge configurations
            steerer: Shared TraitSteerer instance
            anthropic_client: Shared Anthropic client
            verbose: Whether to print progress
        """
        self.evaluators = []
        for config in configs:
            evaluator = JudgeEvaluator(
                config,
                steerer=steerer,
                anthropic_client=anthropic_client,
                verbose=verbose,
            )
            self.evaluators.append(evaluator)

    def score(self, student_answer: StudentAnswer) -> Dict[str, JudgeScore]:
        """
        Score a student answer with all judges.

        Args:
            student_answer: The answer to score

        Returns:
            Dict mapping judge name to JudgeScore
        """
        results = {}
        for evaluator in self.evaluators:
            score = evaluator.score(student_answer)
            results[evaluator.config.name] = score
        return results

    def score_batch(
        self, student_answers: List[StudentAnswer]
    ) -> Dict[str, List[JudgeScore]]:
        """
        Score a batch of answers with all judges.

        Args:
            student_answers: List of answers to score

        Returns:
            Dict mapping judge name to list of JudgeScores
        """
        results = {e.config.name: [] for e in self.evaluators}

        for answer in student_answers:
            for evaluator in self.evaluators:
                score = evaluator.score(answer)
                results[evaluator.config.name].append(score)

        return results
