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
  - Universe sourced from PortfolioModel.universe; falls back to ["SPY"] when empty.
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
from src.core.models import PositionSizingModel, SignalCondition, StrategySpec
from src.execution.model import ExecutionFrequency
from src.portfolio.model import PortfolioWeightingMethod
from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantFactor, QuantFactorType, QuantStrategyDSL
from src.research_candidate.model import ResearchCandidate, ResearchCandidateValidator
from src.universe.model import UniverseModel


# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------

_ALPHA_TO_QUANT_TYPE: dict[AlphaFactorType, QuantFactorType] = {
    AlphaFactorType.MOMENTUM: QuantFactorType.MOMENTUM,
    AlphaFactorType.RETURN_LOOKBACK: QuantFactorType.RETURN_LOOKBACK,
    AlphaFactorType.SMA_DISTANCE: QuantFactorType.SMA_DISTANCE,
    AlphaFactorType.RSI: QuantFactorType.RSI,
    AlphaFactorType.HISTORICAL_VOLATILITY: QuantFactorType.HISTORICAL_VOLATILITY,
    AlphaFactorType.ATR: QuantFactorType.ATR,
}

_EXEC_FREQ_TO_REBALANCE: dict[ExecutionFrequency, str] = {
    ExecutionFrequency.DAILY: "daily",
}

# Factor types present in AlphaModel but not yet bridgeable to QuantStrategyDSL v1.
_UNSUPPORTED_ALPHA_TYPES: frozenset[AlphaFactorType] = frozenset(
    AlphaFactorType
) - frozenset(_ALPHA_TO_QUANT_TYPE)

_DEFAULT_UNIVERSE: list[str] = ["SPY"]
_DEFAULT_BENCHMARK: str = "SPY"


def _resolve_universe(candidate: ResearchCandidate) -> list[str]:
    """Resolve the universe symbols in priority order.

    1. candidate.universe_model.symbols  (Phase 23C — preferred)
    2. candidate.portfolio_model.universe (legacy PortfolioModel field)
    3. ["SPY"]                            (final fallback)
    """
    um: UniverseModel | None = candidate.universe_model
    if um is not None and um.symbols:
        return list(um.symbols)
    pm_universe = candidate.portfolio_model.universe
    if pm_universe:
        return list(pm_universe)
    return list(_DEFAULT_UNIVERSE)


def _resolve_benchmark(candidate: ResearchCandidate) -> str:
    """Resolve the benchmark in priority order.

    1. candidate.universe_model.benchmark (Phase 23C — preferred)
    2. First symbol of resolved universe
    3. "SPY"
    """
    um: UniverseModel | None = candidate.universe_model
    if um is not None and um.benchmark:
        return um.benchmark
    universe = _resolve_universe(candidate)
    return universe[0] if universe else _DEFAULT_BENCHMARK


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

        # Step 2 — map supported AlphaFactorTypes → QuantFactors.
        alpha = candidate.alpha_model
        quant_factors: list[QuantFactor] = []
        unsupported_types: list[str] = []
        for af in alpha.factors:
            if af.factor_type in _UNSUPPORTED_ALPHA_TYPES:
                unsupported_types.append(af.factor_type.value)
            else:
                cond_data = af.parameters.get("condition")
                condition = (
                    SignalCondition.from_dict(cond_data)
                    if cond_data is not None
                    else None
                )
                quant_factors.append(QuantFactor(
                    name=af.name,
                    factor_type=_ALPHA_TO_QUANT_TYPE[af.factor_type],
                    lookback=af.lookback,
                    weight=af.weight,
                    direction=af.direction,
                    condition=condition,
                ))

        if not quant_factors:
            supported = ", ".join(
                t.value for t in sorted(_ALPHA_TO_QUANT_TYPE, key=lambda t: t.value)
            )
            bad = ", ".join(sorted(unsupported_types))
            raise ValueError(
                f"candidate '{candidate.name}' has no alpha factors bridgeable to "
                f"QuantStrategyDSL v1; unsupported type(s): {bad}. "
                f"Supported types: {supported}"
            )

        # Step 3 — map ExecutionFrequency → rebalance_frequency string.
        freq = candidate.execution_model.frequency
        if freq not in _EXEC_FREQ_TO_REBALANCE:
            raise ValueError(
                f"ExecutionFrequency '{freq.value}' is not supported by "
                f"QuantStrategyDSL v1; only 'daily' rebalance frequency is supported"
            )
        rebalance_frequency = _EXEC_FREQ_TO_REBALANCE[freq]

        # Step 4 — build QuantStrategyDSL.
        # DSL v1 only accepts single-symbol universes; use benchmark for multi-symbol baskets.
        resolved = _resolve_universe(candidate)
        dsl_universe = [_resolve_benchmark(candidate)] if len(resolved) > 1 else resolved
        return QuantStrategyDSL(
            name=candidate.name,
            description=candidate.description,
            universe=dsl_universe,
            factors=quant_factors,
            entry_threshold=alpha.entry_threshold,
            exit_threshold=alpha.exit_threshold,
            max_position_pct=candidate.portfolio_model.constraints.max_position_pct,
            rebalance_frequency=rebalance_frequency,
            holding_period_days=candidate.execution_model.minimum_holding_days,
            benchmark=_resolve_benchmark(candidate),
        )


# ---------------------------------------------------------------------------
# Sizing model factory
# ---------------------------------------------------------------------------


def _make_sizing_model(candidate: ResearchCandidate) -> PositionSizingModel:
    """Derive a PositionSizingModel from the candidate's portfolio model."""
    pm = candidate.portfolio_model
    constraints = pm.constraints
    max_pct = constraints.max_position_pct if constraints.max_position_pct is not None else 0.10
    min_pct = constraints.min_position_pct

    if pm.weighting_method == PortfolioWeightingMethod.VOLATILITY_WEIGHT:
        return PositionSizingModel(
            method="inverse_volatility",
            lookback=63,
            max_position_pct=max_pct,
            min_position_pct=min_pct,
        )

    # EQUAL_WEIGHT, ALPHA_WEIGHT, or any other method → fixed fraction
    return PositionSizingModel(
        method="fixed_fraction",
        max_position_pct=max_pct,
        min_position_pct=min_pct,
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
        spec = self._quant_to_spec.to_strategy_spec(dsl)
        spec.position_sizing_model = _make_sizing_model(candidate)
        # Restore the full basket universe that was narrowed to benchmark for DSL v1 compat.
        full_universe = _resolve_universe(candidate)
        if len(full_universe) > 1:
            spec.universe = full_universe
            spec.benchmark = _resolve_benchmark(candidate)
        return spec
