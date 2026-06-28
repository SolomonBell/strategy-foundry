"""AI research pipeline — end-to-end ResearchCorpus → StrategySpec workflow.

Connects AIHypothesisService and AIStrategyGenerationService into a single
sequential pipeline:

    ResearchCorpus + universe + constraints + prior_failures
        ↓  AIHypothesisService.generate_hypothesis()
    HypothesisPromptOutput  (+ AIHypothesisGenerationResult)
        ↓  _hypothesis_to_strategy_input()
    StrategyGenerationInput
        ↓  AIStrategyGenerationService.generate_strategy()
    AIStrategyGenerationResult
        ↓  AIResearchPipelineResult

No backtesting, no scoring, no mutation, no autonomous loop, no direct
provider calls.  Works with any LLMProvider through the injected services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult, AIHypothesisService
from src.llm.ai_strategy_service import AIStrategyGenerationResult, AIStrategyGenerationService
from src.llm.contracts import StrategyGenerationInput
from src.research.document import ResearchCorpus


@dataclass
class AIResearchPipelineResult:
    """Outcome of a single end-to-end AI research pipeline run.

    Attributes:
        hypothesis_result: Full result from the hypothesis generation stage.
        strategy_result:   Full result from the strategy generation and validation stage.
        strategy_spec:     The validated StrategySpec, or None if validation failed.
        errors:            Blocking validation errors. Always empty when valid.
        warnings:          Combined non-blocking warnings from both stages.
    """

    hypothesis_result: AIHypothesisGenerationResult
    strategy_result: AIStrategyGenerationResult
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated strategy candidate passed validation."""
        return self.strategy_result.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_result": self.hypothesis_result.to_dict(),
            "strategy_result": self.strategy_result.to_dict(),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIResearchPipelineResult:
        hypothesis_result = AIHypothesisGenerationResult.from_dict(data["hypothesis_result"])
        strategy_result = AIStrategyGenerationResult.from_dict(data["strategy_result"])
        return cls(
            hypothesis_result=hypothesis_result,
            strategy_result=strategy_result,
            strategy_spec=strategy_result.strategy_spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class AIResearchPipeline:
    """End-to-end AI research pipeline: ResearchCorpus → validated StrategySpec.

    Orchestrates AIHypothesisService and AIStrategyGenerationService in sequence.
    No direct provider calls, no backtesting, no scoring, no mutation.

    Args:
        hypothesis_service: AIHypothesisService wired to any LLMProvider.
        strategy_service:   AIStrategyGenerationService wired to any LLMProvider.

    Usage::

        pipeline = AIResearchPipeline(
            hypothesis_service=hyp_svc,
            strategy_service=strat_svc,
        )
        result = pipeline.run(corpus, universe=["SPY"])
        if result.valid:
            spec = result.strategy_spec
    """

    def __init__(
        self,
        hypothesis_service: AIHypothesisService,
        strategy_service: AIStrategyGenerationService,
    ) -> None:
        self._hypothesis_service = hypothesis_service
        self._strategy_service = strategy_service

    def run(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        constraints: dict[str, Any] | None = None,
        prior_failures: list[str] | None = None,
    ) -> AIResearchPipelineResult:
        """Run the full pipeline from corpus to validated strategy.

        Args:
            corpus:         ResearchCorpus to derive the research context from.
            universe:       Ticker symbols defining the strategy universe.
            constraints:    Hard constraints forwarded to both pipeline stages.
            prior_failures: Previously rejected hypotheses to avoid repeating.

        Returns:
            An AIResearchPipelineResult with the hypothesis, strategy (if valid),
            combined warnings from both stages, and any validation errors.
        """
        resolved_constraints = dict(constraints) if constraints is not None else {}
        resolved_prior_failures = list(prior_failures) if prior_failures is not None else []

        hypothesis_result = self._hypothesis_service.generate_hypothesis(
            corpus,
            universe=universe,
            constraints=resolved_constraints,
            prior_failures=resolved_prior_failures,
        )

        strategy_input = StrategyGenerationInput(
            hypothesis=hypothesis_result.hypothesis_output.hypothesis,
            universe=list(universe),
            constraints=resolved_constraints,
        )

        strategy_result = self._strategy_service.generate_strategy(strategy_input)

        warnings = list(hypothesis_result.warnings) + list(strategy_result.warnings)

        return AIResearchPipelineResult(
            hypothesis_result=hypothesis_result,
            strategy_result=strategy_result,
            strategy_spec=strategy_result.strategy_spec,
            errors=list(strategy_result.errors),
            warnings=warnings,
        )
