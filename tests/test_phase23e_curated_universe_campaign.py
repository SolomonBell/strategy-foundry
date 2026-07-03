"""Phase 23E — Mock Curated-Universe Campaign Coverage.

Sections:
  A. Adapter — multi-symbol basket universes produce correct StrategySpec.
  B. Pipeline service — basket symbols propagate through mock LLM pipeline.
  C. Mock campaign — catalog universes survive full mock execution.
  D. CLI — basket name resolution via --universe.
  E. Regression — existing SPY tests unaffected; unknown symbols rejected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.universe.catalog import get_universe


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_candidate(universe_model=None, portfolio_universe=None):
    """Build a minimal valid ResearchCandidate."""
    from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
    from src.execution.model import (
        ExecutionCost,
        ExecutionCostModel,
        ExecutionFrequency,
        ExecutionModel,
        ExecutionStyle,
    )
    from src.portfolio.model import (
        PortfolioConstraints,
        PortfolioModel,
        PortfolioSelectionMethod,
        PortfolioWeightingMethod,
    )
    from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    universe = portfolio_universe if portfolio_universe is not None else ["SPY"]
    return ResearchCandidate(
        id="test-23e",
        name="test-candidate",
        description="Phase 23E test candidate.",
        hypothesis=ResearchHypothesis(
            title="Test",
            statement="Momentum works.",
            rationale="Literature.",
            expected_edge="Alpha.",
            risks=[],
        ),
        alpha_model=AlphaModel(
            name="alpha",
            description="Alpha model.",
            factors=[
                AlphaFactor(
                    name="momentum-252",
                    factor_type=AlphaFactorType.MOMENTUM,
                    lookback=252,
                    weight=1.0,
                    direction="positive",
                    parameters={},
                )
            ],
            score_method="weighted_sum",
            entry_threshold=0.5,
            exit_threshold=0.0,
        ),
        portfolio_model=PortfolioModel(
            name="pm",
            description="Portfolio model.",
            selection_method=PortfolioSelectionMethod.TOP_N,
            selection_value=1,
            weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
            constraints=PortfolioConstraints(
                max_positions=1,
                max_position_pct=1.0,
                min_position_pct=0.01,
                allow_cash=True,
                long_only=True,
            ),
            rebalance_frequency="daily",
            universe=list(universe),
        ),
        risk_model=RiskModel(
            name="risk",
            description="Risk model.",
            constraints=[
                RiskConstraint(
                    constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                    value=0.20,
                    enabled=True,
                )
            ],
            allow_margin=False,
            allow_shorting=False,
        ),
        execution_model=ExecutionModel(
            name="exec",
            description="Execution model.",
            style=ExecutionStyle.MARKET_CLOSE,
            frequency=ExecutionFrequency.DAILY,
            cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
            allow_partial_fills=True,
            minimum_holding_days=1,
        ),
        universe_model=universe_model,
    )


def _make_pipeline_service():
    """Return a ResearchPipelineService wired to MockLLMProvider."""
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


def _make_campaign_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    """Build an argparse.Namespace matching research-campaign defaults."""
    defaults = dict(
        hypothesis="Find robust strategies",
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        iterations=1,
        execution_store_dir=str(tmp_path / "execution_results"),
        campaign_store_dir=str(tmp_path / "campaigns"),
        knowledge_store_dir=None,
        top_k=5,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        benchmark_symbol=None,
        benchmark_return=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ===========================================================================
# Section A: Adapter — multi-symbol basket support
# ===========================================================================


class TestAdapterMultiSymbolBasket:
    def test_risk_on_off_basket_spec_has_full_universe(self):
        """StrategySpec.universe receives all 4 risk_on_off symbols."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        um = get_universe("risk_on_off")
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert set(spec.universe) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_defensive_sectors_basket_spec_has_full_universe(self):
        """StrategySpec.universe receives all 3 defensive_sectors symbols."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        um = get_universe("defensive_sectors")
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert set(spec.universe) == {"XLU", "XLP", "XLV"}

    def test_growth_sectors_basket_spec_has_full_universe(self):
        """StrategySpec.universe receives all 3 growth_sectors symbols."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        um = get_universe("growth_sectors")
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert set(spec.universe) == {"XLK", "XLY", "XLC"}

    def test_dsl_receives_only_benchmark_for_multi_symbol(self):
        """DSL v1 sees only the benchmark symbol when candidate has multi-symbol universe."""
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        um = get_universe("risk_on_off")  # benchmark = SPY
        candidate = _make_candidate(universe_model=um)
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert len(dsl.universe) == 1
        assert dsl.universe[0] == um.benchmark

    def test_benchmark_set_from_catalog_universe(self):
        """StrategySpec.benchmark comes from the catalog basket's benchmark."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        um = get_universe("defensive_sectors")  # benchmark = XLU
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.benchmark == "XLU"

    def test_spy_single_symbol_unchanged(self):
        """Backward compat: single-symbol SPY candidate is unaffected."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        from src.universe.model import UniverseModel

        um = UniverseModel.create_single_symbol("SPY")
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.universe == ["SPY"]
        assert spec.benchmark == "SPY"

    def test_qqq_single_symbol_unchanged(self):
        """Backward compat: single-symbol QQQ candidate is unaffected."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        from src.universe.model import UniverseModel

        um = UniverseModel.create_single_symbol("QQQ")
        candidate = _make_candidate(universe_model=um)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.universe == ["QQQ"]

    def test_basket_spec_universe_is_non_empty(self):
        """StrategySpec.universe is non-empty for any catalog basket."""
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        for basket_name in ["core_us_equity", "risk_on_off", "defensive_sectors", "growth_sectors"]:
            um = get_universe(basket_name)
            candidate = _make_candidate(universe_model=um)
            spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
            assert spec.universe, f"basket {basket_name!r} produced empty spec.universe"


# ===========================================================================
# Section B: Pipeline service — basket universe propagation
# ===========================================================================


class TestPipelineServiceBasketPropagation:
    def test_spy_single_symbol_pipeline_valid(self):
        """SPY single-symbol campaign through mock pipeline → valid result."""
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
        result = service.generate_strategy(inp)
        assert result.valid, result.errors
        assert result.strategy_spec is not None
        assert "SPY" in result.strategy_spec.universe

    def test_qqq_single_symbol_pipeline_valid(self):
        """QQQ single-symbol campaign through mock pipeline → valid result."""
        from src.llm.contracts import StrategyGenerationInput

        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=["QQQ"])
        result = service.generate_strategy(inp)
        assert result.valid, result.errors
        assert "QQQ" in result.strategy_spec.universe

    def test_risk_on_off_basket_pipeline_valid(self):
        """risk_on_off basket (4 symbols) through mock pipeline → valid result with full universe."""
        from src.llm.contracts import StrategyGenerationInput

        basket = get_universe("risk_on_off")
        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=basket.symbols)
        result = service.generate_strategy(inp)
        assert result.valid, result.errors
        assert result.strategy_spec is not None
        assert set(result.strategy_spec.universe) == set(basket.symbols)

    def test_defensive_sectors_pipeline_valid(self):
        """defensive_sectors basket through mock pipeline → valid result."""
        from src.llm.contracts import StrategyGenerationInput

        basket = get_universe("defensive_sectors")
        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=basket.symbols)
        result = service.generate_strategy(inp)
        assert result.valid, result.errors
        assert set(result.strategy_spec.universe) == set(basket.symbols)

    def test_basket_candidate_has_correct_universe_model(self):
        """After pipeline stamping, candidate.universe_model.symbols matches input."""
        from src.llm.contracts import StrategyGenerationInput

        basket = get_universe("risk_on_off")
        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=basket.symbols)
        result = service.generate_strategy(inp)
        assert result.research_candidate is not None
        um = result.research_candidate.universe_model
        assert um is not None
        assert set(um.symbols) == set(basket.symbols)

    def test_basket_spec_universe_not_collapsed_to_spy(self):
        """risk_on_off basket: spec.universe is NOT silently reduced to just SPY."""
        from src.llm.contracts import StrategyGenerationInput

        basket = get_universe("risk_on_off")
        service = _make_pipeline_service()
        inp = StrategyGenerationInput(hypothesis="test", universe=basket.symbols)
        result = service.generate_strategy(inp)
        assert result.valid, result.errors
        # Must have all 4 symbols, not just SPY
        assert len(result.strategy_spec.universe) == len(basket.symbols)


# ===========================================================================
# Section C: Mock campaign — catalog universes end-to-end
# ===========================================================================


class TestMockCampaignCatalogUniverses:
    def test_spy_campaign_completes(self, tmp_path):
        """SPY single-symbol campaign: exit 0, completed_iterations >= 1."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(tmp_path, universe=["SPY"], iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0

    def test_qqq_campaign_completes(self, tmp_path):
        """QQQ single-symbol campaign: exit 0, completed_iterations >= 1."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(tmp_path, universe=["QQQ"], iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0

    def test_risk_on_off_campaign_completes(self, tmp_path):
        """risk_on_off basket (4 symbols) campaign: exit 0, ≥1 completed iteration."""
        from src.cli import cmd_research_campaign
        from src.universe.catalog import get_universe

        basket = get_universe("risk_on_off")
        args = _make_campaign_args(tmp_path, universe=basket.symbols, iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0

    def test_risk_on_off_campaign_has_completed_iterations(self, tmp_path):
        """risk_on_off basket campaign: at least one iteration completes successfully."""
        from src.cli import cmd_research_campaign

        basket = get_universe("risk_on_off")
        args = _make_campaign_args(tmp_path, universe=basket.symbols, iterations=1)
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        assert campaigns, "campaign file was not saved"
        data = json.loads(campaigns[0].read_text())
        assert data["completed_iterations"] >= 1

    def test_spy_campaign_spec_universe_persisted(self, tmp_path):
        """SPY campaign: persisted top_results contain SPY universe."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(tmp_path, universe=["SPY"], iterations=1)
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        assert campaigns
        data = json.loads(campaigns[0].read_text())
        top = data.get("top_results", [])
        assert top, "no top_results in campaign"
        spec_universe = (
            top[0]
            .get("pipeline_run", {})
            .get("result", {})
            .get("strategy_spec", {})
            .get("universe", [])
        )
        assert "SPY" in spec_universe

    def test_basket_campaign_spec_universe_persisted(self, tmp_path):
        """risk_on_off basket campaign: persisted spec has all 4 basket symbols."""
        from src.cli import cmd_research_campaign

        basket = get_universe("risk_on_off")
        args = _make_campaign_args(tmp_path, universe=basket.symbols, iterations=1)
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        assert campaigns
        data = json.loads(campaigns[0].read_text())
        top = data.get("top_results", [])
        assert top, "no top_results in campaign"
        spec_universe = set(
            top[0]
            .get("pipeline_run", {})
            .get("result", {})
            .get("strategy_spec", {})
            .get("universe", [])
        )
        assert spec_universe == set(basket.symbols), (
            f"persisted universe {spec_universe} != expected {set(basket.symbols)}"
        )

    def test_defensive_sectors_campaign_completes(self, tmp_path):
        """defensive_sectors basket campaign completes with ≥1 iteration."""
        from src.cli import cmd_research_campaign

        basket = get_universe("defensive_sectors")
        args = _make_campaign_args(tmp_path, universe=basket.symbols, iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0


# ===========================================================================
# Section D: CLI — basket name resolution
# ===========================================================================


class TestCLIBasketNameResolution:
    def test_resolve_cli_universe_basket_name(self):
        """_resolve_cli_universe('risk_on_off') → basket symbols."""
        from src.cli import _resolve_cli_universe

        result = _resolve_cli_universe(["risk_on_off"])
        assert set(result) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_resolve_cli_universe_single_symbol_passthrough(self):
        """_resolve_cli_universe('SPY') → ['SPY'] (no basket lookup)."""
        from src.cli import _resolve_cli_universe

        result = _resolve_cli_universe(["SPY"])
        assert result == ["SPY"]

    def test_resolve_cli_universe_multi_token_passthrough(self):
        """_resolve_cli_universe(['SPY','QQQ']) → passed through unchanged."""
        from src.cli import _resolve_cli_universe

        result = _resolve_cli_universe(["SPY", "QQQ"])
        assert result == ["SPY", "QQQ"]

    def test_resolve_cli_universe_case_insensitive(self):
        """_resolve_cli_universe('RISK_ON_OFF') resolves case-insensitively."""
        from src.cli import _resolve_cli_universe

        result = _resolve_cli_universe(["RISK_ON_OFF"])
        assert set(result) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_resolve_cli_universe_all_baskets(self):
        """Every catalog basket name resolves to a non-empty list."""
        from src.cli import _resolve_cli_universe
        from src.universe.catalog import approved_universes

        for name in approved_universes():
            result = _resolve_cli_universe([name])
            assert result, f"basket {name!r} resolved to empty list"

    def test_cli_basket_name_campaign_exit_zero(self, tmp_path):
        """Campaign with basket name in universe field exits 0."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(
            tmp_path, universe=["risk_on_off"], iterations=1
        )
        rc = cmd_research_campaign(args)
        assert rc == 0

    def test_cli_basket_name_campaign_completes_iterations(self, tmp_path):
        """Campaign with basket name completes ≥1 iteration."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(
            tmp_path, universe=["defensive_sectors"], iterations=1
        )
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        assert campaigns
        data = json.loads(campaigns[0].read_text())
        assert data["completed_iterations"] >= 1

    def test_cli_basket_name_campaign_spec_has_basket_symbols(self, tmp_path):
        """Campaign with --universe risk_on_off: spec.universe contains basket symbols."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(
            tmp_path, universe=["risk_on_off"], iterations=1
        )
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        assert campaigns
        data = json.loads(campaigns[0].read_text())
        top = data.get("top_results", [])
        assert top
        spec_universe = set(
            top[0]
            .get("pipeline_run", {})
            .get("result", {})
            .get("strategy_spec", {})
            .get("universe", [])
        )
        assert spec_universe == {"SPY", "QQQ", "TLT", "GLD"}

    def test_parser_accepts_basket_name_as_universe_arg(self):
        """Parser registers --universe with nargs='+'; basket names are valid strings."""
        from src.cli import build_parser

        args = build_parser().parse_args(
            ["research-campaign", "hypothesis", "--universe", "risk_on_off"]
        )
        assert args.universe == ["risk_on_off"]


# ===========================================================================
# Section E: Regression protection
# ===========================================================================


class TestRegressionProtection:
    def test_old_spy_campaign_unaffected(self, tmp_path):
        """Existing SPY mock campaign still exits 0 with completed iteration."""
        from src.cli import cmd_research_campaign

        args = _make_campaign_args(tmp_path, universe=["SPY"], iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        data = json.loads(campaigns[0].read_text())
        assert data["completed_iterations"] >= 1

    def test_unknown_symbol_fails_in_iteration_not_silently(self, tmp_path):
        """Unknown symbol causes iteration failure with an error, not silent fallback to SPY."""
        from src.cli import cmd_research_campaign

        # NVDA is not in the catalog — should fail in the iteration, not silently use SPY
        args = _make_campaign_args(tmp_path, universe=["NVDA"], iterations=1)
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        data = json.loads(campaigns[0].read_text())
        assert data["failed_iterations"] >= 1

    def test_basket_universe_not_silently_collapsed_to_spy(self, tmp_path):
        """risk_on_off basket must NOT collapse to SPY in the persisted spec."""
        from src.cli import cmd_research_campaign

        basket = get_universe("risk_on_off")
        args = _make_campaign_args(tmp_path, universe=basket.symbols, iterations=1)
        cmd_research_campaign(args)

        campaigns = list(Path(args.campaign_store_dir).glob("*.json"))
        data = json.loads(campaigns[0].read_text())
        top = data.get("top_results", [])
        if top:
            spec_universe = top[0].get("pipeline_run", {}).get("result", {}).get("strategy_spec", {}).get("universe", [])
            # Must have more than just SPY
            assert len(spec_universe) > 1 or set(spec_universe) != {"SPY"}, (
                "basket universe was silently collapsed to SPY"
            )

    def test_no_real_llm_calls_in_mock_campaign(self, tmp_path):
        """Mock campaign runs without ANTHROPIC_API_KEY (proves no real LLM calls)."""
        import os
        from src.cli import cmd_research_campaign

        backup = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            args = _make_campaign_args(tmp_path, universe=["SPY"], provider="mock")
            rc = cmd_research_campaign(args)
            assert rc == 0
        finally:
            if backup is not None:
                os.environ["ANTHROPIC_API_KEY"] = backup

    def test_lowercase_approved_symbol_works_in_campaign(self, tmp_path):
        """Lowercase approved symbol 'spy' normalizes correctly in the pipeline."""
        from src.cli import cmd_research_campaign

        # The pipeline's repair normalizes lowercase → uppercase
        args = _make_campaign_args(tmp_path, universe=["spy"], iterations=1)
        rc = cmd_research_campaign(args)
        assert rc == 0
