"""ResearchCandidate adapters — Phases 13B and 13C.

Bridges the v2 research object model back into the existing executable
pipeline:

    ResearchCandidate
    → ResearchCandidateToQuantDSLAdapter  → QuantStrategyDSL   (Phase 13B)
    → ResearchCandidateToStrategySpecAdapter → StrategySpec     (Phase 13C)
    → LEAN compiler → Backtest

Phase 13B constraints:
  - Exactly one alpha factor.
  - Supported factor types: MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE.
  - ExecutionFrequency.DAILY only (QuantStrategyDSL v1 = "daily" rebalance).
  - Universe defaults to ["SPY"] — PortfolioModel v1 has no universe field.
  - Benchmark fixed to "SPY".

Phase 13C:
  - Pure composition of the two Phase 13B adapters.
  - Contains no mapping logic of its own.

Classes:
    ResearchCandidateToQuantDSLAdapter
    ResearchCandidateToStrategySpecAdapter
"""

from __future__ import annotations

from src.alpha.model import AlphaFactorType
from src.core.models import StrategySpec
from src.execution.model import ExecutionFrequency
from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantFactor, QuantFactorType, QuantStrategyDSL
from src.research_candidate.model import ResearchCandidate, ResearchCandidateValidator


# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------

_ALPHA_TO_QUANT_TYPE: dict[AlphaFactorType, QuantFactorType] = {
    AlphaFactorType.MOMENTUM: QuantFactorType.MOMENTUM,
    AlphaFactorType.RETURN_LOOKBACK: QuantFactorType.RETURN_LOOKBACK,
    AlphaFactorType.SMA_DISTANCE: QuantFactorType.SMA_DISTANCE,
}

_EXEC_FREQ_TO_REBALANCE: dict[ExecutionFrequency, str] = {
    ExecutionFrequency.DAILY: "daily",
}

# Factor types present in AlphaModel but not yet bridgeable to QuantStrategyDSL v1.
_UNSUPPORTED_ALPHA_TYPES: frozenset[AlphaFactorType] = frozenset(
    AlphaFactorType
) - frozenset(_ALPHA_TO_QUANT_TYPE)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class ResearchCandidateToQuantDSLAdapter:
    """Converts a validated ResearchCandidate to a QuantStrategyDSL.

    The output is guaranteed to pass QuantStrategyDSLValidator when the input
    candidate passes ResearchCandidateValidator and all v1 constraints are met.

    Raises:
        ValueError: If the candidate is invalid, if the alpha model has more
                    than one factor, if the factor type is not supported in v1,
                    or if the execution frequency is not daily.

    Usage::

        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
    """

    def to_quant_dsl(self, candidate: ResearchCandidate) -> QuantStrategyDSL:
        """Convert *candidate* to a QuantStrategyDSL.

        Args:
            candidate: The research candidate to convert.

        Returns:
            A QuantStrategyDSL instance ready for the downstream pipeline.

        Raises:
            ValueError: On any v1 constraint violation or invalid candidate.
        """
        # Step 1 — validate the candidate end-to-end.
        validation = ResearchCandidateValidator().validate(candidate)
        if not validation.valid:
            errors_str = "; ".join(validation.errors)
            raise ValueError(
                f"ResearchCandidate '{candidate.name}' is invalid: {errors_str}"
            )

        # Step 2 — v1 requires exactly one alpha factor.
        alpha = candidate.alpha_model
        if len(alpha.factors) != 1:
            raise ValueError(
                f"QuantStrategyDSL v1 supports exactly one alpha factor; "
                f"candidate '{candidate.name}' has {len(alpha.factors)} factor(s)"
            )

        # Step 3 — map AlphaFactorType → QuantFactorType.
        af = alpha.factors[0]
        if af.factor_type in _UNSUPPORTED_ALPHA_TYPES:
            supported = ", ".join(
                t.value for t in sorted(_ALPHA_TO_QUANT_TYPE, key=lambda t: t.value)
            )
            raise ValueError(
                f"AlphaFactorType '{af.factor_type.value}' is not supported by "
                f"QuantStrategyDSL v1; supported types: {supported}"
            )
        quant_type = _ALPHA_TO_QUANT_TYPE[af.factor_type]

        # Step 4 — map ExecutionFrequency → rebalance_frequency string.
        freq = candidate.execution_model.frequency
        if freq not in _EXEC_FREQ_TO_REBALANCE:
            raise ValueError(
                f"ExecutionFrequency '{freq.value}' is not supported by "
                f"QuantStrategyDSL v1; only 'daily' rebalance frequency is supported"
            )
        rebalance_frequency = _EXEC_FREQ_TO_REBALANCE[freq]

        # Step 5 — build QuantFactor from the single alpha factor.
        quant_factor = QuantFactor(
            name=af.name,
            factor_type=quant_type,
            lookback=af.lookback,
            weight=af.weight,
            direction=af.direction,
        )

        # Step 6 — build QuantStrategyDSL.
        # TODO: universe should be promoted to ResearchCandidate or PortfolioModel
        #       in a future phase.  PortfolioModel v1 has no universe field, so
        #       we default to ["SPY"] here.
        return QuantStrategyDSL(
            name=candidate.name,
            description=candidate.description,
            universe=["SPY"],
            factors=[quant_factor],
            entry_threshold=alpha.entry_threshold,
            exit_threshold=alpha.exit_threshold,
            max_position_pct=candidate.portfolio_model.constraints.max_position_pct,
            rebalance_frequency=rebalance_frequency,
            holding_period_days=candidate.execution_model.minimum_holding_days,
            benchmark="SPY",
        )


# ---------------------------------------------------------------------------
# Phase 13C — ResearchCandidate → StrategySpec (full pipeline bridge)
# ---------------------------------------------------------------------------


class ResearchCandidateToStrategySpecAdapter:
    """Converts a ResearchCandidate directly to an executable StrategySpec.

    Composes ResearchCandidateToQuantDSLAdapter (Phase 13B) and
    QuantDSLToStrategySpecAdapter without duplicating any mapping logic.

    Constructor arguments allow injecting custom adapter instances, which is
    useful for testing without requiring real upstream pipeline state.

    Raises:
        ValueError: Propagated transparently from either underlying adapter.
                    The caller sees the same error messages as when calling
                    each adapter individually.

    Usage::

        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
    """

    def __init__(
        self,
        candidate_to_quant_adapter: ResearchCandidateToQuantDSLAdapter | None = None,
        quant_to_spec_adapter: QuantDSLToStrategySpecAdapter | None = None,
    ) -> None:
        self._candidate_to_quant: ResearchCandidateToQuantDSLAdapter = (
            candidate_to_quant_adapter or ResearchCandidateToQuantDSLAdapter()
        )
        self._quant_to_spec: QuantDSLToStrategySpecAdapter = (
            quant_to_spec_adapter or QuantDSLToStrategySpecAdapter()
        )

    def to_strategy_spec(self, candidate: ResearchCandidate) -> StrategySpec:
        """Convert *candidate* to a StrategySpec.

        Delegates entirely to the composed adapters.  No mapping rules here.

        Args:
            candidate: The research candidate to convert.

        Returns:
            A StrategySpec that passes StrategySpecValidator and
            StrategyExecutabilityValidator for all v1-supported factor types.

        Raises:
            ValueError: On any constraint violation in either adapter.
        """
        dsl = self._candidate_to_quant.to_quant_dsl(candidate)
        return self._quant_to_spec.to_strategy_spec(dsl)
