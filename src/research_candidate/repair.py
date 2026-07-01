"""ResearchCandidateRepairService — deterministic constraint repair before validation.

Repairs a small set of recoverable issues that the LLM commonly generates
and that the validator rejects as hard errors.  Runs after parsing and
before ResearchCandidateValidator so that repaired candidates pass validation
without weakening the validator.

Repairs performed (in order):
    1. portfolio_model.constraints.min_position_pct <= 0 → 0.01
    2. alpha_model factor weights with any negative values → take abs()
    3. alpha_model factor weights whose abs-sum differs from 1.0 by > 0.05 → normalize

Issues NOT repaired (left for the validator to flag as errors):
    - Unsupported factor types
    - Missing required models
    - Missing or invalid universe
    - Invalid date ranges
    - Impossible execution models
    - Factor weights that are exactly 0 (weight=0 is a hard validator error)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.research_candidate.model import ResearchCandidate


_MIN_POSITION_PCT_DEFAULT: float = 0.01
_WEIGHT_SUM_TOLERANCE: float = 0.05  # mirrors AlphaModelValidator._WEIGHT_SUM_TOLERANCE


@dataclass
class ResearchCandidateRepairResult:
    """Outcome of a single repair pass.

    Attributes:
        candidate: The (potentially modified) ResearchCandidate.  The same
                   object passed to repair() — fields may have been mutated.
        warnings:  Human-readable descriptions of every repair applied.
                   Empty when no repairs were needed.
    """

    candidate: ResearchCandidate
    warnings: list[str] = field(default_factory=list)

    @property
    def repaired(self) -> bool:
        return bool(self.warnings)


class ResearchCandidateRepairService:
    """Deterministic repair of a ResearchCandidate before structural validation.

    Mutates the candidate in place and records each repair as a warning.
    Calling repair() on an already-valid candidate is a no-op (no mutations,
    no warnings).

    Usage::

        result = ResearchCandidateRepairService().repair(candidate)
        if result.repaired:
            for w in result.warnings:
                print(f"  REPAIRED: {w}")
    """

    def repair(self, candidate: ResearchCandidate) -> ResearchCandidateRepairResult:
        """Apply all deterministic repairs to *candidate*.

        Args:
            candidate: A newly-parsed ResearchCandidate (modified in place).

        Returns:
            ResearchCandidateRepairResult with the (possibly modified) candidate
            and a list of repair warnings.
        """
        warnings: list[str] = []

        self._repair_min_position_pct(candidate, warnings)
        self._repair_factor_weights(candidate, warnings)

        return ResearchCandidateRepairResult(candidate=candidate, warnings=warnings)

    # ------------------------------------------------------------------
    # Repair 1: min_position_pct <= 0
    # ------------------------------------------------------------------

    def _repair_min_position_pct(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        c = candidate.portfolio_model.constraints
        if c.min_position_pct <= 0:
            original = c.min_position_pct
            c.min_position_pct = _MIN_POSITION_PCT_DEFAULT
            warnings.append(
                f"repaired portfolio_model.constraints.min_position_pct "
                f"from {original} to {_MIN_POSITION_PCT_DEFAULT}"
            )

    # ------------------------------------------------------------------
    # Repair 2+3: factor weights — negative → abs, then normalize to sum 1.0
    # ------------------------------------------------------------------

    def _repair_factor_weights(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        factors = candidate.alpha_model.factors
        if not factors:
            return

        # Repair 2: any negative weight → take absolute values.
        # Condition: all weights nonzero (weight=0 is a hard validator error;
        # leave it untouched so the validator can report it).
        has_negative = any(f.weight < 0 for f in factors)
        all_nonzero = all(f.weight != 0 for f in factors)
        if has_negative and all_nonzero:
            original_weights = [f.weight for f in factors]
            for f in factors:
                f.weight = abs(f.weight)
            warnings.append(
                f"repaired alpha_model: negative factor weights "
                f"{original_weights!r} → converted to absolute values"
            )

        # Repair 3: abs-sum not within tolerance of 1.0 → normalize.
        total_abs = sum(abs(f.weight) for f in factors)
        if total_abs > 0 and abs(total_abs - 1.0) > _WEIGHT_SUM_TOLERANCE:
            original_weights = [f.weight for f in factors]
            for f in factors:
                f.weight = abs(f.weight) / total_abs
            warnings.append(
                f"repaired alpha_model: factor weights {original_weights!r} "
                f"(abs sum {total_abs:.4f}) normalized to sum to 1.0"
            )
