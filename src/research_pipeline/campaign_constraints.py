"""CampaignConstraints — hard constraints checked before LEAN backtesting.

Pure validation: no I/O, no LLM calls, no external side effects.
Injected into ResearchExecutionService so every generated candidate is
checked before a LEAN backtest run is started.

Public API:
    CampaignConstraints  — frozen dataclass of constraint thresholds.
    validate_candidate   — returns a list of violation strings (empty = OK).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.alpha.model import AlphaFactorType

if TYPE_CHECKING:
    from src.research_candidate.model import ResearchCandidate


# Factor types counted toward the "momentum factor" limit.
_MOMENTUM_FACTOR_TYPES: frozenset[AlphaFactorType] = frozenset({
    AlphaFactorType.MOMENTUM,
    AlphaFactorType.RETURN_LOOKBACK,
})


@dataclass(frozen=True)
class CampaignConstraints:
    """Hard constraints enforced on every generated ResearchCandidate
    before LEAN backtesting begins.

    All fields are optional; an unset field means no constraint on that
    dimension.  The defaults are fully permissive so existing code that
    does not pass constraints is unaffected.

    Attributes:
        max_position_pct:     Candidate's portfolio.constraints.max_position_pct
                              must not exceed this value.
        require_long_only:    When True, portfolio.constraints.long_only must
                              be True.
        require_no_shorting:  When True, risk_model.allow_shorting must be False.
        require_no_margin:    When True, risk_model.allow_margin must be False.
        max_momentum_factors: Maximum factors whose factor_type is MOMENTUM or
                              RETURN_LOOKBACK.  None = unconstrained; 1 enforces
                              "at most one momentum/return factor."
    """

    max_position_pct: float | None = None
    require_long_only: bool = False
    require_no_shorting: bool = False
    require_no_margin: bool = False
    max_momentum_factors: int | None = None


def validate_candidate(
    candidate: ResearchCandidate,
    constraints: CampaignConstraints,
) -> list[str]:
    """Return violation strings for *candidate* against *constraints*.

    An empty list means all constraints are satisfied.  Each entry in the
    returned list is a human-readable description of one violated constraint.
    """
    errors: list[str] = []

    pc = candidate.portfolio_model.constraints
    rm = candidate.risk_model

    if constraints.max_position_pct is not None:
        if pc.max_position_pct > constraints.max_position_pct:
            errors.append(
                f"candidate violates max_position_pct constraint: "
                f"{pc.max_position_pct} > {constraints.max_position_pct}"
            )

    if constraints.require_long_only and not pc.long_only:
        errors.append(
            "candidate violates long_only constraint: "
            "portfolio.constraints.long_only is False"
        )

    if constraints.require_no_shorting and rm.allow_shorting:
        errors.append(
            "candidate violates allow_shorting constraint: "
            "risk_model.allow_shorting is True"
        )

    if constraints.require_no_margin and rm.allow_margin:
        errors.append(
            "candidate violates allow_margin constraint: "
            "risk_model.allow_margin is True"
        )

    if constraints.max_momentum_factors is not None:
        momentum_factors = [
            f for f in candidate.alpha_model.factors
            if f.factor_type in _MOMENTUM_FACTOR_TYPES
        ]
        if len(momentum_factors) > constraints.max_momentum_factors:
            names = ", ".join(f.name for f in momentum_factors)
            errors.append(
                f"candidate violates momentum factor constraint: "
                f"found {len(momentum_factors)} momentum/return factors "
                f"({names}), max is {constraints.max_momentum_factors}"
            )

    return errors
