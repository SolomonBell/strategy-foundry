"""Phase 20B Fix 1 — Universe propagation through the research pipeline.

Tests that --universe flags flow from CLI args → StrategyGenerationInput →
ResearchCandidate.portfolio_model.universe → QuantStrategyDSL.universe.

Old candidates without a universe field default to ["SPY"] (backward compat).
"""

from __future__ import annotations

from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_portfolio_model(**overrides) -> PortfolioModel:
    defaults = dict(
        name="test-model",
        description="test",
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=5.0,
        weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
        constraints=PortfolioConstraints(
            max_positions=5,
            max_position_pct=0.20,
            min_position_pct=0.05,
            allow_cash=True,
            long_only=True,
        ),
        rebalance_frequency="monthly",
    )
    defaults.update(overrides)
    return PortfolioModel(**defaults)


# ---------------------------------------------------------------------------
# Section A: PortfolioModel universe field
# ---------------------------------------------------------------------------


class TestPortfolioModelUniverseField:
    def test_portfolio_model_has_universe_field(self):
        m = _make_portfolio_model()
        assert hasattr(m, "universe")

    def test_universe_defaults_to_empty_list(self):
        m = _make_portfolio_model()
        assert m.universe == []

    def test_universe_can_be_set(self):
        m = _make_portfolio_model(universe=["SPY", "QQQ"])
        assert m.universe == ["SPY", "QQQ"]

    def test_to_dict_includes_universe(self):
        m = _make_portfolio_model(universe=["SPY", "QQQ"])
        d = m.to_dict()
        assert "universe" in d
        assert d["universe"] == ["SPY", "QQQ"]

    def test_to_dict_universe_empty_list_when_unset(self):
        m = _make_portfolio_model()
        d = m.to_dict()
        assert d["universe"] == []

    def test_from_dict_with_universe(self):
        m = _make_portfolio_model(universe=["SPY", "QQQ"])
        loaded = PortfolioModel.from_dict(m.to_dict())
        assert loaded.universe == ["SPY", "QQQ"]

    def test_from_dict_without_universe_defaults_to_empty(self):
        m = _make_portfolio_model()
        d = m.to_dict()
        del d["universe"]  # simulate old serialized format
        loaded = PortfolioModel.from_dict(d)
        assert loaded.universe == []

    def test_round_trip_preserves_universe(self):
        m = _make_portfolio_model(universe=["AAPL", "MSFT", "SPY"])
        loaded = PortfolioModel.from_dict(m.to_dict())
        assert loaded.universe == ["AAPL", "MSFT", "SPY"]


# ---------------------------------------------------------------------------
# Section B: Adapter uses portfolio_model.universe
# ---------------------------------------------------------------------------


def _make_research_candidate(universe: list[str]):
    """Build a minimal valid ResearchCandidate with the given portfolio universe."""
    from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
    from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionFrequency, ExecutionModel, ExecutionStyle
    from src.research_candidate.model import CandidateStatus, ResearchCandidate, ResearchHypothesis
    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    hypothesis = ResearchHypothesis(
        title="Test",
        statement="Test hypothesis",
        rationale="Test rationale",
        expected_edge="Test edge",
        risks=["risk1"],
    )
    alpha = AlphaModel(
        name="test-alpha",
        description="test",
        factors=[
            AlphaFactor(
                name="mom",
                factor_type=AlphaFactorType.MOMENTUM,
                lookback=252,
                weight=1.0,
                direction="positive",
            )
        ],
        score_method="weighted_sum",
        entry_threshold=0.5,
        exit_threshold=0.0,
    )
    portfolio = _make_portfolio_model(universe=universe)
    risk = RiskModel(
        name="risk",
        description="test",
        constraints=[
            RiskConstraint(
                constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                value=0.20,
                enabled=True,
            )
        ],
        allow_margin=False,
        allow_shorting=False,
    )
    execution = ExecutionModel(
        name="exec",
        description="test",
        style=ExecutionStyle.MARKET_CLOSE,
        frequency=ExecutionFrequency.DAILY,
        cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        allow_partial_fills=True,
        minimum_holding_days=1,
    )
    return ResearchCandidate(
        id="test-rc-001",
        name="test-rc",
        description="test candidate",
        status=CandidateStatus.DRAFT,
        tags=[],
        notes=[],
        hypothesis=hypothesis,
        alpha_model=alpha,
        portfolio_model=portfolio,
        risk_model=risk,
        execution_model=execution,
    )


class TestAdapterUsesPortfolioUniverse:
    def test_adapter_uses_portfolio_model_universe(self):
        # Phase 23E: DSL v1 only accepts a single symbol; multi-symbol baskets
        # are narrowed to the benchmark so the DSL validator passes.
        # The full basket is restored later in ResearchCandidateToStrategySpecAdapter.
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        candidate = _make_research_candidate(universe=["SPY", "QQQ"])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.universe == ["SPY"]

    def test_adapter_defaults_to_spy_when_universe_empty(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        candidate = _make_research_candidate(universe=[])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.universe == ["SPY"]

    def test_adapter_three_symbol_universe(self):
        # Phase 23E: multi-symbol basket reduced to benchmark in DSL.
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        candidate = _make_research_candidate(universe=["SPY", "QQQ", "IWM"])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.universe == ["SPY"]

    def test_old_candidate_without_universe_falls_back_to_spy(self):
        """Simulate backward compat: a deserialized candidate whose portfolio_model
        has no universe key in the JSON (old format) defaults to empty list → ["SPY"]."""
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        from src.research_candidate.model import ResearchCandidate

        candidate = _make_research_candidate(universe=[])
        d = candidate.to_dict()
        # Remove universe key as if it were an old record
        del d["portfolio_model"]["universe"]
        old_candidate = ResearchCandidate.from_dict(d)
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(old_candidate)
        assert dsl.universe == ["SPY"]


# ---------------------------------------------------------------------------
# Section C: ResearchPipelineService propagates input universe
# ---------------------------------------------------------------------------


def _make_pipeline_service():
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
    from src.llm.mock_provider import MockLLMProvider
    from src.llm.task_service import LLMTaskService
    from src.research_pipeline.research_pipeline_service import ResearchPipelineService

    provider = MockLLMProvider()
    task_service = LLMTaskService(provider=provider)
    return ResearchPipelineService(
        hypothesis_service=AIHypothesisService(task_service=task_service),
        research_candidate_service=AIResearchCandidateGenerationService(
            task_service=task_service
        ),
    )


class TestResearchPipelineServiceUniversePropagation:
    def test_generate_strategy_propagates_single_universe_to_candidate(self):
        """Universe from StrategyGenerationInput reaches research_candidate.portfolio_model."""
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["QQQ"])
        result = service.generate_strategy(inp)

        assert result.valid, f"pipeline failed: {result.errors}"
        candidate = result.research_candidate
        assert candidate is not None
        assert candidate.portfolio_model.universe == ["QQQ"]

    def test_generate_strategy_spec_carries_propagated_universe(self):
        """The StrategySpec produced by the pipeline uses the input universe."""
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["QQQ"])
        result = service.generate_strategy(inp)

        assert result.valid, f"pipeline failed: {result.errors}"
        assert result.strategy_spec is not None
        assert result.strategy_spec.universe == ["QQQ"]

    def test_generate_strategy_propagates_multi_universe_to_candidate(self):
        """Multi-symbol universe flows through the pipeline end-to-end (Phase 23E).

        Phase 23E: the adapter narrows the DSL to a single benchmark symbol so
        DSL v1 validation passes, then restores the full basket in StrategySpec.
        The pipeline now succeeds for approved multi-symbol baskets.
        """
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY", "QQQ"])
        result = service.generate_strategy(inp)

        # Pipeline succeeds — DSL v1 no longer blocks multi-symbol baskets.
        assert result.valid, f"pipeline failed: {result.errors}"
        # The candidate carries the full input universe.
        assert result.research_candidate is not None
        assert result.research_candidate.portfolio_model.universe == ["SPY", "QQQ"]
        # StrategySpec also has the full basket (restored after DSL step).
        assert set(result.strategy_spec.universe) == {"SPY", "QQQ"}

    def test_generate_strategy_default_spy_universe(self):
        """When input universe is ["SPY"], the mock pipeline succeeds end-to-end."""
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
        result = service.generate_strategy(inp)

        assert result.valid, f"pipeline failed: {result.errors}"
        assert result.research_candidate.portfolio_model.universe == ["SPY"]
        assert result.strategy_spec.universe == ["SPY"]


# ---------------------------------------------------------------------------
# Section D: MockLLMProvider canned response includes universe
# ---------------------------------------------------------------------------


class TestMockLLMProviderCandidate:
    def test_mock_portfolio_model_has_universe_key(self):
        """The mock canned response includes 'universe' in portfolio_model."""
        from src.llm.mock_provider import _CANNED

        portfolio = _CANNED["research_candidate_generation"]["portfolio_model"]
        assert "universe" in portfolio

    def test_mock_portfolio_model_universe_is_spy(self):
        """Canned response defaults to SPY."""
        from src.llm.mock_provider import _CANNED

        portfolio = _CANNED["research_candidate_generation"]["portfolio_model"]
        assert portfolio["universe"] == ["SPY"]
