"""ResearchCandidateMutationService — deterministic mutation of ResearchCandidates.

Produces a new candidate by adjusting AlphaModel factor lookback windows
based on execution statistics from a completed research run. Never generates
new strategies, calls LLMs, or executes backtests.

Mutation scope (v1): AlphaModel factor lookbacks only.
Eligible factor types: momentum, return_lookback, sma_distance.

Mutation direction rules:
  too_few_trades (< 10): decrease lookback → more signal crossings, more trades
  low_sharpe (< 0.50):   increase lookback → smoother momentum signal
  default:               increase lookback → stronger signal persistence

Step table (standard quantitative lookback periods in bars):
  [20, 30, 50, 63, 100, 126, 150, 200, 252]

A non-standard lookback snaps to the nearest table value, then steps
one position in the chosen direction.

Classes:
    ResearchCandidateMutationResult
    ResearchCandidateMutationService
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from src.alpha.model import AlphaFactorType
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchCandidateValidator,
)
from src.research_pipeline.research_execution_service import ResearchExecutionResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Standard lookback periods (bars).  One step up or down per mutation.
_LOOKBACK_STEPS: list[int] = [20, 30, 50, 63, 100, 126, 150, 200, 252]

# Factor types eligible for lookback mutation in v1.
_MUTABLE_FACTOR_TYPES: frozenset[AlphaFactorType] = frozenset({
    AlphaFactorType.MOMENTUM,
    AlphaFactorType.RETURN_LOOKBACK,
    AlphaFactorType.SMA_DISTANCE,
})

# Trades below this threshold signal that the lookback is too long.
_LOW_TRADES_THRESHOLD: int = 10

# Sharpe below this triggers a "smooth the signal" increase.
_LOW_SHARPE_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# ResearchCandidateMutationResult
# ---------------------------------------------------------------------------


@dataclass
class ResearchCandidateMutationResult:
    """Outcome of a single ResearchCandidateMutationService.mutate() call.

    Attributes:
        original_candidate: The candidate passed in; never modified.
        mutated_candidate:  The new candidate with adjusted parameters, or None
                            when mutation failed or validation rejected the result.
        mutation_reason:    Human-readable explanation of the mutation decision.
        warnings:           Non-blocking observations from mutation and validation.
        errors:             Blocking issues (validation failures, boundary hits).
    """

    original_candidate: ResearchCandidate
    mutated_candidate: ResearchCandidate | None
    mutation_reason: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when no blocking errors occurred."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_candidate": self.original_candidate.to_dict(),
            "mutated_candidate": (
                self.mutated_candidate.to_dict()
                if self.mutated_candidate is not None
                else None
            ),
            "mutation_reason": self.mutation_reason,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchCandidateMutationResult:
        mc_data = data.get("mutated_candidate")
        return cls(
            original_candidate=ResearchCandidate.from_dict(data["original_candidate"]),
            mutated_candidate=(
                ResearchCandidate.from_dict(mc_data) if mc_data is not None else None
            ),
            mutation_reason=str(data["mutation_reason"]),
            warnings=list(data.get("warnings", [])),
            errors=list(data.get("errors", [])),
        )


# ---------------------------------------------------------------------------
# ResearchCandidateMutationService
# ---------------------------------------------------------------------------


class ResearchCandidateMutationService:
    """Deterministically mutates a ResearchCandidate based on execution evidence.

    Adjusts AlphaModel factor lookback windows using execution statistics.
    Never calls an LLM, never executes a backtest, never generates new factors.

    Args:
        validator: Validates the mutated candidate before returning it.
                   Defaults to ResearchCandidateValidator().
    """

    def __init__(
        self,
        validator: object | None = None,
    ) -> None:
        self._validator = validator if validator is not None else ResearchCandidateValidator()

    def mutate(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> ResearchCandidateMutationResult:
        """Produce a mutated candidate from *candidate* informed by *execution_result*.

        Args:
            candidate:        The base candidate to mutate. Never modified.
            execution_result: Completed execution result supplying mutation signals.

        Returns:
            ResearchCandidateMutationResult. When valid, mutated_candidate is
            set and errors is empty. When invalid, mutated_candidate is None
            and errors describes the blocking issue.
        """
        warnings: list[str] = []

        # 1. Determine mutation direction from execution statistics.
        direction, mutation_reason = _determine_direction(execution_result)

        # 2. Scan all factors; step mutable types, leave others unchanged.
        original_factors = candidate.alpha_model.to_dict()["factors"]
        new_factors: list[dict[str, Any]] = []
        any_mutated = False

        for factor_data in original_factors:
            ft = AlphaFactorType(factor_data["factor_type"])
            if ft in _MUTABLE_FACTOR_TYPES:
                current = int(factor_data["lookback"])
                new_lookback, warn = _step_lookback(current, direction)
                if warn:
                    warnings.append(warn)
                    new_factors.append(dict(factor_data))
                else:
                    mutated_factor = dict(factor_data)
                    mutated_factor["lookback"] = new_lookback
                    new_factors.append(mutated_factor)
                    any_mutated = True
            else:
                new_factors.append(dict(factor_data))

        if not any_mutated:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=mutation_reason,
                errors=["no mutable factors found or all factors already at boundary"],
                warnings=warnings,
            )

        # 3. Build the mutated candidate via round-trip dict to preserve all fields.
        candidate_dict = candidate.to_dict()
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value

        alpha_dict = dict(candidate_dict["alpha_model"])
        alpha_dict["factors"] = new_factors
        candidate_dict["alpha_model"] = alpha_dict

        mutated = ResearchCandidate.from_dict(candidate_dict)

        # 4. Validate the mutated candidate.
        validation = self._validator.validate(mutated)
        warnings.extend(validation.warnings)

        if not validation.valid:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=mutation_reason,
                errors=list(validation.errors),
                warnings=warnings,
            )

        return ResearchCandidateMutationResult(
            original_candidate=candidate,
            mutated_candidate=mutated,
            mutation_reason=mutation_reason,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _determine_direction(
    execution_result: ResearchExecutionResult,
) -> tuple[str, str]:
    """Return (direction, mutation_reason) based on execution statistics.

    Direction is one of "increase" or "decrease".
    """
    bt = execution_result.execution_result
    if bt is None:
        return (
            "increase",
            "no_backtest_metrics: defaulting to increase lookback for stronger signal persistence",
        )

    metrics = bt.metrics
    total_trades = float(metrics.get("total_trades", 0))

    if total_trades < _LOW_TRADES_THRESHOLD:
        return (
            "decrease",
            (
                f"too_few_trades ({int(total_trades)} trades < {_LOW_TRADES_THRESHOLD}): "
                "decreasing lookback to generate more signal crossings"
            ),
        )

    sharpe = metrics.get("sharpe_ratio")
    if sharpe is not None and float(sharpe) < _LOW_SHARPE_THRESHOLD:
        return (
            "increase",
            (
                f"low_sharpe ({float(sharpe):.3f} < {_LOW_SHARPE_THRESHOLD:.2f}): "
                "increasing lookback to smooth momentum signal"
            ),
        )

    return (
        "increase",
        "increasing lookback for stronger momentum signal persistence",
    )


def _step_lookback(lookback: int, direction: str) -> tuple[int, str | None]:
    """Step *lookback* one position in *direction* within the standard table.

    Returns (new_lookback, None) on success, or (lookback, warning) when
    already at the boundary.
    """
    # Snap to the nearest standard value.
    idx = min(
        range(len(_LOOKBACK_STEPS)),
        key=lambda i: abs(_LOOKBACK_STEPS[i] - lookback),
    )

    if direction == "increase":
        if idx >= len(_LOOKBACK_STEPS) - 1:
            return lookback, (
                f"lookback {lookback} already at or above maximum "
                f"({_LOOKBACK_STEPS[-1]}); no mutation applied"
            )
        return _LOOKBACK_STEPS[idx + 1], None
    else:  # decrease
        if idx <= 0:
            return lookback, (
                f"lookback {lookback} already at or below minimum "
                f"({_LOOKBACK_STEPS[0]}); no mutation applied"
            )
        return _LOOKBACK_STEPS[idx - 1], None
