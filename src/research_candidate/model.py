"""Research Candidate Model v1 — the central composed research object.

A ResearchCandidate represents one complete quantitative research idea.  It
combines a hypothesis with the four model layers that turn it into an
executable strategy:

    ResearchHypothesis
    ├── AlphaModel        (what to trade)
    ├── PortfolioModel    (how to construct the portfolio)
    ├── RiskModel         (what constraints must be respected)
    └── ExecutionModel    (how to execute trades)

No LEAN integration.  No StrategySpec coupling.  No CLI wiring.  No Claude
prompts modified.  This module only defines the composed research object.

Classes:
    ResearchHypothesis                 Structured research hypothesis.
    CandidateStatus                    Lifecycle status of a candidate.
    ResearchCandidate                  Complete composed research candidate.
    ResearchCandidateValidationResult  Outcome of a validation run.
    ResearchCandidateValidator         Validates a ResearchCandidate end-to-end.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.alpha.model import AlphaModel, AlphaModelValidator
from src.execution.model import ExecutionModel, ExecutionModelValidator
from src.portfolio.model import PortfolioModel, PortfolioModelValidator
from src.risk.model import RiskModel, RiskModelValidator
from src.universe.model import UniverseModel


# ---------------------------------------------------------------------------
# ResearchHypothesis
# ---------------------------------------------------------------------------


@dataclass
class ResearchHypothesis:
    """Structured research hypothesis grounding a ResearchCandidate.

    Attributes:
        title:         Short, descriptive name for the hypothesis.
        statement:     The precise, testable research claim.
        rationale:     Evidence and reasoning supporting the claim.
        expected_edge: Description of the anticipated alpha source.
        risks:         Known risks or conditions that would invalidate the claim.
    """

    title: str
    statement: str
    rationale: str
    expected_edge: str
    risks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "statement": self.statement,
            "rationale": self.rationale,
            "expected_edge": self.expected_edge,
            "risks": list(self.risks),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchHypothesis:
        return cls(
            title=str(data["title"]),
            statement=str(data["statement"]),
            rationale=str(data.get("rationale", "")),
            expected_edge=str(data.get("expected_edge", "")),
            risks=list(data.get("risks", [])),
        )


# ---------------------------------------------------------------------------
# CandidateStatus
# ---------------------------------------------------------------------------


class CandidateStatus(str, Enum):
    """Lifecycle status of a ResearchCandidate.

    Values:
        DRAFT:      Newly created; not yet validated or reviewed.
        VALIDATED:  Passed all structural validators; ready for backtesting.
        BACKTESTED: Has at least one completed backtest result.
        REJECTED:   Discarded due to validation failure or poor backtest results.
        PROMOTED:   Accepted as a high-quality candidate for further development.
    """

    DRAFT = "draft"
    VALIDATED = "validated"
    BACKTESTED = "backtested"
    REJECTED = "rejected"
    PROMOTED = "promoted"


# ---------------------------------------------------------------------------
# ResearchCandidate
# ---------------------------------------------------------------------------


@dataclass
class ResearchCandidate:
    """One complete quantitative research idea.

    Combines a structured hypothesis with the four model layers required to
    translate it into a concrete, evaluable strategy.

    Attributes:
        name:            Human-readable identifier for the candidate.
        description:     One or two sentences summarising the research idea.
        hypothesis:      The structured research hypothesis.
        alpha_model:     Defines what signals and factors to use.
        portfolio_model: Defines how to construct the portfolio from scores.
        risk_model:      Defines the hard risk constraints.
        execution_model: Defines how to execute the resulting trades.
        status:          Lifecycle status; defaults to DRAFT.
        id:              Stable unique identifier; auto-generated if not supplied.
        tags:            Free-form labels for filtering and discovery.
        notes:           Human-readable notes on design decisions or observations.
    """

    name: str
    description: str
    hypothesis: ResearchHypothesis
    alpha_model: AlphaModel
    portfolio_model: PortfolioModel
    risk_model: RiskModel
    execution_model: ExecutionModel
    status: CandidateStatus = CandidateStatus.DRAFT
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    universe_model: UniverseModel | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "hypothesis": self.hypothesis.to_dict(),
            "alpha_model": self.alpha_model.to_dict(),
            "portfolio_model": self.portfolio_model.to_dict(),
            "risk_model": self.risk_model.to_dict(),
            "execution_model": self.execution_model.to_dict(),
            "status": self.status.value,
            "tags": list(self.tags),
            "notes": list(self.notes),
            "universe_model": (
                self.universe_model.to_dict()
                if self.universe_model is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchCandidate:
        um_data = data.get("universe_model")
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            hypothesis=ResearchHypothesis.from_dict(data["hypothesis"]),
            alpha_model=AlphaModel.from_dict(data["alpha_model"]),
            portfolio_model=PortfolioModel.from_dict(data["portfolio_model"]),
            risk_model=RiskModel.from_dict(data["risk_model"]),
            execution_model=ExecutionModel.from_dict(data["execution_model"]),
            status=CandidateStatus(data.get("status", "draft")),
            tags=list(data.get("tags", [])),
            notes=list(data.get("notes", [])),
            universe_model=UniverseModel.from_dict(um_data) if um_data is not None else None,
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class ResearchCandidateValidationResult:
    """Outcome of a ResearchCandidate end-to-end validation run.

    Attributes:
        valid:    True when no errors were found across all layers.
        errors:   Blocking issues from any layer.  Always empty when valid.
        warnings: Non-blocking concerns from any layer.  May be present when
                  valid.
    """

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchCandidateValidationResult:
        return cls(
            valid=bool(data["valid"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class ResearchCandidateValidator:
    """Validates a ResearchCandidate end-to-end.

    Runs structural checks on the candidate itself, validates required field
    content, then delegates to each layer's dedicated validator and aggregates
    all errors and warnings.  Error and warning messages from sub-validators
    are prefixed with their layer name for traceability.

    Usage::

        result = ResearchCandidateValidator().validate(candidate)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARN:  {warn}")
    """

    def validate(
        self, candidate: ResearchCandidate
    ) -> ResearchCandidateValidationResult:
        """Validate *candidate* across all layers.

        Returns:
            ResearchCandidateValidationResult with valid=True only when every
            structural and sub-validator check passes.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Top-level field checks
        if not candidate.name or not candidate.name.strip():
            errors.append("'name' is required and cannot be empty")

        if not candidate.description or not candidate.description.strip():
            errors.append("'description' is required and cannot be empty")

        # Hypothesis content checks
        if not candidate.hypothesis.title or not candidate.hypothesis.title.strip():
            errors.append("hypothesis.title is required and cannot be empty")

        if (
            not candidate.hypothesis.statement
            or not candidate.hypothesis.statement.strip()
        ):
            errors.append("hypothesis.statement is required and cannot be empty")

        # Sub-validator: Alpha Model
        alpha_result = AlphaModelValidator().validate(candidate.alpha_model)
        errors.extend(f"alpha model: {e}" for e in alpha_result.errors)
        warnings.extend(f"alpha model: {w}" for w in alpha_result.warnings)

        # Sub-validator: Portfolio Model
        portfolio_result = PortfolioModelValidator().validate(candidate.portfolio_model)
        errors.extend(f"portfolio model: {e}" for e in portfolio_result.errors)
        warnings.extend(f"portfolio model: {w}" for w in portfolio_result.warnings)

        # Sub-validator: Risk Model
        risk_result = RiskModelValidator().validate(candidate.risk_model)
        errors.extend(f"risk model: {e}" for e in risk_result.errors)
        warnings.extend(f"risk model: {w}" for w in risk_result.warnings)

        # Sub-validator: Execution Model
        execution_result = ExecutionModelValidator().validate(candidate.execution_model)
        errors.extend(f"execution model: {e}" for e in execution_result.errors)
        warnings.extend(f"execution model: {w}" for w in execution_result.warnings)

        # Sub-validator: Universe Model (optional field)
        if candidate.universe_model is not None:
            universe_errors = candidate.universe_model.validate()
            errors.extend(f"universe model: {e}" for e in universe_errors)
            universe_warnings = candidate.universe_model.validate_warnings()
            warnings.extend(f"universe model: {w}" for w in universe_warnings)

            # Catalog check: all symbols must be in the approved set.
            # Only run when symbols are non-empty (structural errors above cover empty).
            if candidate.universe_model.symbols:
                from src.universe.catalog import validate_symbols as _catalog_validate

                catalog_errors = _catalog_validate(candidate.universe_model.symbols)
                errors.extend(f"universe model: {e}" for e in catalog_errors)

        # Top-level warnings
        if not candidate.tags:
            warnings.append(
                "candidate has no tags; consider adding tags for discoverability"
            )

        if not candidate.notes:
            warnings.append(
                "candidate has no notes; consider documenting key design decisions"
            )

        if candidate.status == CandidateStatus.DRAFT:
            warnings.append(
                "candidate status is DRAFT; run full validation before promoting"
            )

        return ResearchCandidateValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Deterministic serialization helper
# ---------------------------------------------------------------------------


def research_candidate_to_json(candidate: ResearchCandidate) -> str:
    """Return a deterministic, sorted JSON string for *candidate*."""
    return json.dumps(candidate.to_dict(), sort_keys=True)
