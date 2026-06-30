"""ResearchCandidateMutationService — deterministic mutation of ResearchCandidates.

Produces a new candidate by adjusting AlphaModel factor parameters based on
execution statistics from a completed research run.  Never generates new
strategies, calls LLMs, or executes backtests.

Mutation scope:
  mutate()                  AlphaModel factor lookbacks (v1 behavior, unchanged).
  mutate_weights()          Redistribute weights among factors.
  add_factor()              Append a new complementary factor with a starter weight.
  remove_low_weight_factor() Drop factors below a weight threshold; renormalize.

Mutation direction rules (mutate / mutate_weights):
  too_few_trades (< 10): decrease lookback / boost secondary signal
  low_sharpe (< 0.50):   increase lookback / strengthen primary signal
  default:               increase lookback / strengthen primary signal

Lookback step table (standard quantitative periods in bars):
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

from src.alpha.families import FACTOR_FAMILY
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

# Weight shift applied per mutate_weights() call.
_WEIGHT_SHIFT_DELTA: float = 0.1

# Minimum allowable factor weight after a shift (prevents zeroing out a factor).
_MIN_FACTOR_WEIGHT: float = 0.05

# Ordered list of factor types to consider when adding a new factor.
_ADD_FACTOR_PRIORITY: list[AlphaFactorType] = [
    AlphaFactorType.MOMENTUM,
    AlphaFactorType.SMA_DISTANCE,
    AlphaFactorType.RETURN_LOOKBACK,
]

# Default lookback for each newly added factor type.
_NEW_FACTOR_LOOKBACK: dict[AlphaFactorType, int] = {
    AlphaFactorType.MOMENTUM: 252,
    AlphaFactorType.SMA_DISTANCE: 50,
    AlphaFactorType.RETURN_LOOKBACK: 126,
}

# Weight assigned to a newly added factor; existing weights are scaled by
# (1 - _NEW_FACTOR_WEIGHT) so the total remains 1.0.
_NEW_FACTOR_WEIGHT: float = 0.25

# Deterministic progression chain for replace_with_family_neighbor().
# Each step moves one position forward (wrapping) in this ordered list.
_FACTOR_PROGRESSION: list[AlphaFactorType] = [
    AlphaFactorType.MOMENTUM,
    AlphaFactorType.SMA_DISTANCE,
    AlphaFactorType.RETURN_LOOKBACK,
    AlphaFactorType.RSI,
    AlphaFactorType.HISTORICAL_VOLATILITY,
    AlphaFactorType.ATR,
]

# Default lookback for each type when used as a replacement factor.
_REPLACE_FACTOR_LOOKBACK: dict[AlphaFactorType, int] = {
    AlphaFactorType.MOMENTUM: 252,
    AlphaFactorType.SMA_DISTANCE: 50,
    AlphaFactorType.RETURN_LOOKBACK: 126,
    AlphaFactorType.RSI: 14,
    AlphaFactorType.HISTORICAL_VOLATILITY: 20,
    AlphaFactorType.ATR: 14,
}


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

    def mutate_weights(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> ResearchCandidateMutationResult:
        """Redistribute weights among factors based on execution evidence.

        Transfers ``_WEIGHT_SHIFT_DELTA`` (0.1) weight between the
        lightest and heaviest factors (by absolute weight).  Direction is
        determined by the same rules as ``mutate()``.  After the shift,
        all weights are renormalized so their absolute values sum to 1.0.

        Args:
            candidate:        The base candidate to mutate.  Never modified.
            execution_result: Completed execution result supplying direction signals.

        Returns:
            ResearchCandidateMutationResult.  Errors are returned when the
            model has fewer than 2 factors or when the shift would reduce any
            factor weight below ``_MIN_FACTOR_WEIGHT``.
        """
        factors = candidate.alpha_model.factors
        if len(factors) < 2:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason="mutate_weights",
                errors=["cannot adjust weights: alpha model has fewer than 2 factors"],
            )

        direction, reason = _determine_direction(execution_result)

        sorted_indices = sorted(range(len(factors)), key=lambda i: abs(factors[i].weight))
        lightest_idx = sorted_indices[0]
        heaviest_idx = sorted_indices[-1]

        if direction == "increase":
            gain_idx, lose_idx = heaviest_idx, lightest_idx
        else:
            gain_idx, lose_idx = lightest_idx, heaviest_idx

        new_weights = [f.weight for f in factors]
        new_weights[gain_idx] += _WEIGHT_SHIFT_DELTA
        new_weights[lose_idx] -= _WEIGHT_SHIFT_DELTA

        if abs(new_weights[lose_idx]) < _MIN_FACTOR_WEIGHT:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=f"mutate_weights ({reason})",
                errors=[
                    f"weight shift would reduce '{factors[lose_idx].name}' "
                    f"below minimum {_MIN_FACTOR_WEIGHT}; cannot adjust weights"
                ],
            )

        factor_dicts = [dict(f.to_dict()) for f in factors]
        for i, w in enumerate(new_weights):
            factor_dicts[i]["weight"] = w
        factor_dicts = _normalize_weights(factor_dicts)

        candidate_dict = candidate.to_dict()
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value
        alpha_dict = dict(candidate_dict["alpha_model"])
        alpha_dict["factors"] = factor_dicts
        candidate_dict["alpha_model"] = alpha_dict

        mutated = ResearchCandidate.from_dict(candidate_dict)
        mutation_reason = f"mutate_weights (weight_shift_{direction}): {reason}"

        validation = self._validator.validate(mutated)
        warnings = list(validation.warnings)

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

    def add_factor(
        self,
        candidate: ResearchCandidate,
    ) -> ResearchCandidateMutationResult:
        """Add a new complementary factor to the candidate's alpha model.

        Selects the first factor type from ``_ADD_FACTOR_PRIORITY`` that is
        not already present in the model.  The new factor receives a weight of
        ``_NEW_FACTOR_WEIGHT`` (0.25); existing factor weights are scaled by
        ``1 - _NEW_FACTOR_WEIGHT`` (0.75) so the total remains 1.0.

        Args:
            candidate: The base candidate to extend.  Never modified.

        Returns:
            ResearchCandidateMutationResult.  An error is returned when no
            new factor type can be added (all priority types already present).
        """
        existing_types = {f.factor_type for f in candidate.alpha_model.factors}
        new_type = next(
            (ft for ft in _ADD_FACTOR_PRIORITY if ft not in existing_types),
            None,
        )
        if new_type is None:
            present = ", ".join(sorted(t.value for t in existing_types))
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason="add_factor",
                errors=[
                    f"no complementary factor type available to add; "
                    f"all priority types already present ({present})"
                ],
            )

        scale = 1.0 - _NEW_FACTOR_WEIGHT
        scaled_factors = [
            {**f.to_dict(), "weight": round(f.weight * scale, 6)}
            for f in candidate.alpha_model.factors
        ]
        new_factor: dict[str, Any] = {
            "name": f"{new_type.value}-{_NEW_FACTOR_LOOKBACK[new_type]}",
            "factor_type": new_type.value,
            "lookback": _NEW_FACTOR_LOOKBACK[new_type],
            "weight": _NEW_FACTOR_WEIGHT,
            "direction": "positive",
            "parameters": {},
        }
        all_factors = scaled_factors + [new_factor]

        candidate_dict = candidate.to_dict()
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value
        alpha_dict = dict(candidate_dict["alpha_model"])
        alpha_dict["factors"] = all_factors
        candidate_dict["alpha_model"] = alpha_dict

        mutated = ResearchCandidate.from_dict(candidate_dict)
        mutation_reason = (
            f"add_factor: added {new_type.value} "
            f"(lookback={_NEW_FACTOR_LOOKBACK[new_type]}, weight={_NEW_FACTOR_WEIGHT})"
        )

        validation = self._validator.validate(mutated)
        warnings = list(validation.warnings)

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

    def remove_low_weight_factor(
        self,
        candidate: ResearchCandidate,
        threshold: float = 0.15,
    ) -> ResearchCandidateMutationResult:
        """Remove factors whose absolute weight falls below *threshold*.

        After removal the remaining factor weights are renormalized so their
        absolute values sum to 1.0.

        Args:
            candidate:  The base candidate to prune.  Never modified.
            threshold:  Factors with ``|weight| < threshold`` are removed.
                        Defaults to 0.15.

        Returns:
            ResearchCandidateMutationResult.  Errors are returned when no
            factors qualify for removal or when removal would leave zero
            factors.
        """
        factors = candidate.alpha_model.factors
        remove_set = {i for i, f in enumerate(factors) if abs(f.weight) < threshold}

        if not remove_set:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=f"remove_low_weight_factor (threshold={threshold})",
                errors=[f"no factors with |weight| < {threshold}; nothing to remove"],
            )

        remaining = [f for i, f in enumerate(factors) if i not in remove_set]
        if not remaining:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=f"remove_low_weight_factor (threshold={threshold})",
                errors=["removing all low-weight factors would leave no factors; not applied"],
            )

        remaining_dicts = _normalize_weights([dict(f.to_dict()) for f in remaining])
        removed_names = [factors[i].name for i in sorted(remove_set)]

        candidate_dict = candidate.to_dict()
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value
        alpha_dict = dict(candidate_dict["alpha_model"])
        alpha_dict["factors"] = remaining_dicts
        candidate_dict["alpha_model"] = alpha_dict

        mutated = ResearchCandidate.from_dict(candidate_dict)
        mutation_reason = (
            f"remove_low_weight_factor: removed {removed_names} "
            f"(|weight| < {threshold})"
        )

        validation = self._validator.validate(mutated)
        warnings = list(validation.warnings)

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


    def replace_with_family_neighbor(
        self,
        candidate: ResearchCandidate,
        factor_name: str,
    ) -> ResearchCandidateMutationResult:
        """Replace a named factor with the next type in the progression chain.

        Traverses the deterministic ``_FACTOR_PROGRESSION`` chain
        (MOMENTUM → SMA_DISTANCE → RETURN_LOOKBACK → RSI →
        HISTORICAL_VOLATILITY → ATR → wrap back to MOMENTUM) and replaces
        the named factor with the next type, using the default lookback for
        that type.  The factor's weight and direction are preserved; the
        lookback is replaced with the new type's default.

        Args:
            candidate:   The base candidate to mutate.  Never modified.
            factor_name: The ``name`` attribute of the factor to replace.

        Returns:
            ResearchCandidateMutationResult.  Errors are returned when
            *factor_name* is not found in the candidate or the current type
            is not in the progression chain.
        """
        factors = candidate.alpha_model.factors
        target_idx = next(
            (i for i, f in enumerate(factors) if f.name == factor_name),
            None,
        )
        if target_idx is None:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason="replace_with_family_neighbor",
                errors=[
                    f"factor '{factor_name}' not found in candidate "
                    f"'{candidate.name}'"
                ],
            )

        current_type = factors[target_idx].factor_type
        try:
            prog_idx = _FACTOR_PROGRESSION.index(current_type)
        except ValueError:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason="replace_with_family_neighbor",
                errors=[
                    f"factor type '{current_type.value}' is not in the "
                    "progression chain; cannot determine neighbor"
                ],
            )

        next_type = _FACTOR_PROGRESSION[(prog_idx + 1) % len(_FACTOR_PROGRESSION)]
        next_lookback = _REPLACE_FACTOR_LOOKBACK[next_type]

        old_family = FACTOR_FAMILY.get(current_type)
        new_family = FACTOR_FAMILY.get(next_type)
        family_note = (
            f" (family: {old_family.value} → {new_family.value})"
            if old_family != new_family and old_family and new_family
            else ""
        )

        factor_dicts = [dict(f.to_dict()) for f in factors]
        factor_dicts[target_idx]["factor_type"] = next_type.value
        factor_dicts[target_idx]["lookback"] = next_lookback
        factor_dicts[target_idx]["name"] = (
            f"{next_type.value}-{next_lookback}"
        )

        candidate_dict = candidate.to_dict()
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value
        alpha_dict = dict(candidate_dict["alpha_model"])
        alpha_dict["factors"] = factor_dicts
        candidate_dict["alpha_model"] = alpha_dict

        mutated = ResearchCandidate.from_dict(candidate_dict)
        mutation_reason = (
            f"replace_with_family_neighbor: '{factor_name}' "
            f"({current_type.value} → {next_type.value}, "
            f"lookback={next_lookback}){family_note}"
        )

        validation = self._validator.validate(mutated)
        warnings = list(validation.warnings)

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


def _normalize_weights(factor_dicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return copies of *factor_dicts* with weights renormalized to abs-sum 1.0."""
    abs_sum = sum(abs(float(f["weight"])) for f in factor_dicts)
    if abs_sum == 0:
        return [dict(f) for f in factor_dicts]
    result = []
    for f in factor_dicts:
        d = dict(f)
        d["weight"] = round(float(d["weight"]) / abs_sum, 6)
        result.append(d)
    return result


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
