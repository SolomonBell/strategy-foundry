"""Research pipeline orchestrator — Phase 13E.

Coordinates AIHypothesisService and AIResearchCandidateGenerationService into a
single sequential pipeline:

    StrategyGenerationInput
        ↓  _corpus_from_input()
    ResearchCorpus
        ↓  AIHypothesisService.generate_hypothesis()
    HypothesisPromptOutput
        ↓  StrategyGenerationInput (hypothesis text → candidate input)
    StrategyGenerationInput
        ↓  AIResearchCandidateGenerationService.generate_research_candidate()
    AIResearchCandidateGenerationResult
        ↓  ResearchPipelineResult

No backtesting. No autonomous loop. No direct LLM/provider calls.
Pipeline halts after the first failed stage and never raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
from src.research_candidate.model import ResearchCandidate


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ResearchPipelineResult:
    """Outcome of a single research pipeline run.

    Attributes:
        hypothesis:         Structured hypothesis from stage 1, or None if
                            stage 1 failed.
        research_candidate: Generated and validated ResearchCandidate, or None
                            if stage 2 did not produce one.
        strategy_spec:      Converted StrategySpec, or None if any stage failed.
        errors:             Blocking errors from any pipeline stage.
        warnings:           Non-blocking concerns aggregated from all stages.
    """

    hypothesis: HypothesisPromptOutput | None
    research_candidate: ResearchCandidate | None
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when no blocking errors occurred in any pipeline stage."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": (
                self.hypothesis.to_dict() if self.hypothesis is not None else None
            ),
            "research_candidate": (
                self.research_candidate.to_dict()
                if self.research_candidate is not None
                else None
            ),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchPipelineResult:
        hyp_data = data.get("hypothesis")
        hypothesis = (
            HypothesisPromptOutput.from_dict(hyp_data) if hyp_data is not None else None
        )
        rc_data = data.get("research_candidate")
        research_candidate = (
            ResearchCandidate.from_dict(rc_data) if rc_data is not None else None
        )
        spec_data = data.get("strategy_spec")
        strategy_spec = (
            StrategySpec.from_dict(spec_data) if spec_data is not None else None
        )
        return cls(
            hypothesis=hypothesis,
            research_candidate=research_candidate,
            strategy_spec=strategy_spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _corpus_from_input(inp: StrategyGenerationInput) -> ResearchCorpus:
    """Wrap the input hypothesis text in a minimal ResearchCorpus."""
    corpus = ResearchCorpus()
    corpus.add(
        ResearchDocument(
            title="Research Hypothesis Context",
            document_type=ResearchDocumentType.INTERNAL_NOTE,
            source="StrategyGenerationInput.hypothesis",
            content=inp.hypothesis,
            symbols=list(inp.universe),
        )
    )
    return corpus


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class ResearchPipelineService:
    """End-to-end research pipeline: StrategyGenerationInput → ResearchPipelineResult.

    Orchestrates AIHypothesisService and AIResearchCandidateGenerationService in
    sequence.  Halts at the first failed stage and returns a structured error
    result without raising ordinary generation failures.

    Args:
        hypothesis_service:         AIHypothesisService wired to any LLMProvider.
        research_candidate_service: AIResearchCandidateGenerationService wired to
                                    any LLMProvider.

    Usage::

        pipeline = ResearchPipelineService(
            hypothesis_service=hyp_svc,
            research_candidate_service=rc_svc,
        )
        result = pipeline.generate_strategy(inp)
        if result.valid:
            spec = result.strategy_spec
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def __init__(
        self,
        hypothesis_service: AIHypothesisService,
        research_candidate_service: AIResearchCandidateGenerationService,
    ) -> None:
        self._hypothesis_service = hypothesis_service
        self._research_candidate_service = research_candidate_service

    def generate_strategy(
        self, input: StrategyGenerationInput
    ) -> ResearchPipelineResult:
        """Run the full pipeline from input to validated ResearchCandidate and StrategySpec.

        Args:
            input: Research context, universe, and constraints.

        Returns:
            A ResearchPipelineResult.  When valid, hypothesis, research_candidate,
            and strategy_spec are all set and errors is empty.  Warnings from all
            stages are aggregated regardless of outcome.
        """
        # Stage 1: generate a structured hypothesis from the research context.
        corpus = _corpus_from_input(input)
        try:
            hypothesis_result = self._hypothesis_service.generate_hypothesis(
                corpus,
                universe=list(input.universe),
                constraints=dict(input.constraints),
            )
        except Exception as exc:  # noqa: BLE001
            return ResearchPipelineResult(
                hypothesis=None,
                research_candidate=None,
                strategy_spec=None,
                errors=[f"hypothesis stage failed: {exc}"],
                warnings=[],
            )

        # Stage 2: generate and validate a ResearchCandidate from the hypothesis.
        candidate_input = StrategyGenerationInput(
            hypothesis=hypothesis_result.hypothesis_output.hypothesis,
            universe=list(input.universe),
            constraints=dict(input.constraints),
        )
        candidate_result = self._research_candidate_service.generate_research_candidate(
            candidate_input
        )

        warnings = list(hypothesis_result.warnings) + list(candidate_result.warnings)

        # Propagate input universe into the generated candidate's portfolio model.
        # The LLM does not know the CLI universe, so we stamp it here before
        # re-converting to StrategySpec so both the candidate and spec are consistent.
        if candidate_result.candidate is not None and input.universe:
            candidate_result.candidate.portfolio_model.universe = list(input.universe)
            # Phase 23C: also stamp universe_model so the adapter's priority order
            # (universe_model > portfolio_model.universe) picks up the user's universe.
            if candidate_result.candidate.universe_model is not None:
                um = candidate_result.candidate.universe_model
                um.symbols = list(input.universe)
                if input.universe:
                    um.benchmark = input.universe[0]
                # If the LLM chose single_symbol but the pipeline overrides to
                # multiple symbols, promote the type so validation doesn't fire
                # before the DSL's own single-symbol check can produce its message.
                if len(input.universe) > 1 and um.universe_type == "single_symbol":
                    um.universe_type = "manual_list"

        if not candidate_result.valid:
            return ResearchPipelineResult(
                hypothesis=hypothesis_result.hypothesis_output,
                research_candidate=candidate_result.candidate,
                strategy_spec=None,
                errors=list(candidate_result.errors),
                warnings=warnings,
            )

        # Re-convert the candidate to StrategySpec now that universe is stamped.
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        try:
            updated_spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(
                candidate_result.candidate
            )
        except ValueError as exc:
            return ResearchPipelineResult(
                hypothesis=hypothesis_result.hypothesis_output,
                research_candidate=candidate_result.candidate,
                strategy_spec=None,
                errors=[str(exc)],
                warnings=warnings,
            )

        return ResearchPipelineResult(
            hypothesis=hypothesis_result.hypothesis_output,
            research_candidate=candidate_result.candidate,
            strategy_spec=updated_spec,
            errors=[],
            warnings=warnings,
        )
