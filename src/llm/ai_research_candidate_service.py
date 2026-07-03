"""AI ResearchCandidate generation service — Phase 13D.

Orchestrates LLM-based ResearchCandidate generation followed by structural
validation and full pipeline conversion to StrategySpec:

    StrategyGenerationInput
        ↓  LLMTaskService.generate_research_candidate()
    ResearchCandidate  (raw LLM candidate)
        ↓  ResearchCandidateRepairService.repair()
    ResearchCandidate  (constraints repaired)
        ↓  ResearchCandidateValidator.validate()
    [valid]
        ↓  ResearchCandidateToStrategySpecAdapter.to_strategy_spec()
    StrategySpec
        ↓  AIResearchCandidateGenerationResult

Raw LLM output never bypasses ResearchCandidateValidator.  No AI autonomy,
no backtesting, no LEAN wiring, no network calls in this module.  Works with
any LLMProvider.

Classes:
    AIResearchCandidateGenerationResult
    AIResearchCandidateGenerationService
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.contracts import StrategyGenerationInput
from src.llm.task_service import LLMTaskService
from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
from src.research_candidate.model import ResearchCandidate, ResearchCandidateValidator
from src.research_candidate.repair import ResearchCandidateRepairService


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class AIResearchCandidateGenerationResult:
    """Outcome of a single AI ResearchCandidate generation attempt.

    Attributes:
        candidate:     The parsed ResearchCandidate, or None if the LLM output
                       could not be parsed.  Set even when validation fails.
        strategy_spec: The converted StrategySpec, or None if any step failed.
        errors:        Blocking errors from parsing, validation, or the adapter.
                       Always empty when valid.
        warnings:      Non-blocking concerns from the validator.  May be present
                       even when valid.
    """

    candidate: ResearchCandidate | None
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated candidate passed all validation steps."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": (
                self.candidate.to_dict() if self.candidate is not None else None
            ),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIResearchCandidateGenerationResult:
        candidate_data = data.get("candidate")
        candidate = (
            ResearchCandidate.from_dict(candidate_data)
            if candidate_data is not None
            else None
        )
        return cls(
            candidate=candidate,
            strategy_spec=None,  # StrategySpec has no from_dict
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class AIResearchCandidateGenerationService:
    """AI ResearchCandidate generation via structured LLM output with mandatory validation.

    Generates a ResearchCandidate from an LLM, validates it with
    ResearchCandidateValidator, then converts it to a StrategySpec through the
    adapter pipeline.  Each step is a hard gate: parse failure returns
    immediately; validation failure returns with structured errors; adapter
    failure returns with structured errors.  Validator warnings are preserved
    in all outcomes.

    Args:
        task_service: LLMTaskService wired to any LLMProvider.
        adapter:      ResearchCandidateToStrategySpecAdapter; default instance
                      created if not supplied.
        validator:    ResearchCandidateValidator; default instance created if
                      not supplied.

    Usage::

        service = AIResearchCandidateGenerationService(task_service=task_service)
        result = service.generate_research_candidate(inp)
        if result.valid:
            spec = result.strategy_spec
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def __init__(
        self,
        task_service: LLMTaskService,
        adapter: ResearchCandidateToStrategySpecAdapter | None = None,
        validator: ResearchCandidateValidator | None = None,
        repair_service: ResearchCandidateRepairService | None = None,
    ) -> None:
        self._task_service = task_service
        self._adapter = (
            adapter
            if adapter is not None
            else ResearchCandidateToStrategySpecAdapter()
        )
        self._validator = (
            validator if validator is not None else ResearchCandidateValidator()
        )
        self._repair_service = (
            repair_service
            if repair_service is not None
            else ResearchCandidateRepairService()
        )

    def generate_research_candidate(
        self, input: StrategyGenerationInput
    ) -> AIResearchCandidateGenerationResult:
        """Generate, validate, and convert a ResearchCandidate from *input*.

        Args:
            input: Hypothesis and universe for the LLM research-candidate call.

        Returns:
            An AIResearchCandidateGenerationResult.  When valid, both candidate
            and strategy_spec are set and errors is empty.  When invalid,
            errors describes all blocking issues.  Warnings from the validator
            are included regardless of outcome.
        """
        # Step 1 — parse LLM output as ResearchCandidate (pre-parse repairs collected)
        pre_parse_warnings: list[str] = []
        try:
            candidate: ResearchCandidate = self._task_service.generate_research_candidate(
                input, warnings=pre_parse_warnings
            )
        except ValueError as exc:
            return AIResearchCandidateGenerationResult(
                candidate=None,
                strategy_spec=None,
                errors=[str(exc)],
                warnings=list(pre_parse_warnings),
            )

        # Step 2a — pre-repair: stamp portfolio_model.universe from the input
        # universe when the LLM omitted it.  This ensures _repair_selection_value()
        # always has universe-size information even when the LLM generates an
        # unknown catalog name or leaves the universe array empty.
        # The authoritative post-validation stamp still happens in
        # ResearchPipelineService.generate_strategy() after this call returns.
        if input.universe and not candidate.portfolio_model.universe:
            candidate.portfolio_model.universe = list(input.universe)
            pre_parse_warnings.append(
                f"pre-repair: stamped portfolio_model.universe from input "
                f"({list(input.universe)!r}) — LLM left it empty"
            )

        # Step 2b — deterministic repair before validation
        repair_result = self._repair_service.repair(candidate)
        candidate = repair_result.candidate
        repair_warnings: list[str] = list(pre_parse_warnings) + list(repair_result.warnings)

        # Step 3 — validate candidate structure across all layers
        validation = self._validator.validate(candidate)
        all_warnings = repair_warnings + list(validation.warnings)
        if not validation.valid:
            return AIResearchCandidateGenerationResult(
                candidate=candidate,
                strategy_spec=None,
                errors=list(validation.errors),
                warnings=all_warnings,
            )

        # Step 4 — convert to StrategySpec via the full adapter pipeline
        try:
            spec: StrategySpec = self._adapter.to_strategy_spec(candidate)
        except ValueError as exc:
            return AIResearchCandidateGenerationResult(
                candidate=candidate,
                strategy_spec=None,
                errors=[str(exc)],
                warnings=all_warnings,
            )

        return AIResearchCandidateGenerationResult(
            candidate=candidate,
            strategy_spec=spec,
            errors=[],
            warnings=all_warnings,
        )
