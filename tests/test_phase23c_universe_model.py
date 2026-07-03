"""Phase 23C — UniverseModel and AI-Selectable Universes.

Sections:
  A. UniverseModel creation and validation.
  B. UniverseModel serialization round-trip.
  C. Factory classmethods (create_single_symbol, create_etf_basket).
  D. ResearchCandidate integration (universe_model field).
  E. Adapter universe/benchmark resolution order.
  F. RepairService universe normalization.
"""

from __future__ import annotations

import uuid

import pytest

from src.universe.model import UniverseModel


# ---------------------------------------------------------------------------
# Shared candidate builder (avoids circular imports at top level)
# ---------------------------------------------------------------------------


def _make_candidate(universe_model=None, portfolio_universe=None):
    """Build a minimal valid ResearchCandidate."""
    from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
    from src.execution.model import (
        ExecutionCost, ExecutionCostModel, ExecutionFrequency,
        ExecutionModel, ExecutionStyle,
    )
    from src.portfolio.model import (
        PortfolioConstraints, PortfolioModel,
        PortfolioSelectionMethod, PortfolioWeightingMethod,
    )
    from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    factor = AlphaFactor(
        name="momentum-252", factor_type=AlphaFactorType.MOMENTUM,
        lookback=252, weight=1.0, direction="positive",
    )
    alpha = AlphaModel(
        name="alpha", description="Test alpha.",
        factors=[factor], score_method="weighted_sum",
        entry_threshold=0.5, exit_threshold=0.0,
    )
    constraints = PortfolioConstraints(
        max_positions=1, max_position_pct=0.10, min_position_pct=0.02,
        allow_cash=True, long_only=True,
    )
    portfolio = PortfolioModel(
        name="portfolio", description="Test portfolio.",
        selection_method=PortfolioSelectionMethod.TOP_N, selection_value=1,
        weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
        constraints=constraints, rebalance_frequency="daily",
        universe=portfolio_universe or [],
    )
    risk = RiskModel(
        name="risk", description="Risk.",
        constraints=[RiskConstraint(constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                                    value=0.20, enabled=True)],
        allow_margin=False, allow_shorting=False,
    )
    execution = ExecutionModel(
        name="exec", description="Exec.",
        style=ExecutionStyle.MARKET_CLOSE, frequency=ExecutionFrequency.DAILY,
        cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        allow_partial_fills=True, minimum_holding_days=1,
    )
    hyp = ResearchHypothesis(
        title="Test", statement="Momentum works.",
        rationale="Literature", expected_edge="Alpha",
    )
    return ResearchCandidate(
        id=str(uuid.uuid4()),
        name="test-candidate", description="Test candidate.",
        hypothesis=hyp, alpha_model=alpha,
        portfolio_model=portfolio, risk_model=risk,
        execution_model=execution, tags=["test"], notes=["test"],
        universe_model=universe_model,
    )


# ---------------------------------------------------------------------------
# Section A: UniverseModel creation and validation
# ---------------------------------------------------------------------------


class TestUniverseModelCreation:
    def test_create_single_symbol_valid(self):
        m = UniverseModel(
            name="spy-universe", description="SPY only.",
            universe_type="single_symbol", symbols=["SPY"],
        )
        assert m.symbols == ["SPY"]
        assert m.universe_type == "single_symbol"

    def test_benchmark_defaults_to_first_symbol(self):
        m = UniverseModel(
            name="spy-universe", description="SPY only.",
            universe_type="single_symbol", symbols=["SPY"],
        )
        assert m.benchmark == "SPY"

    def test_explicit_benchmark_respected(self):
        m = UniverseModel(
            name="etf-basket", description="ETF basket.",
            universe_type="etf_basket", symbols=["QQQ", "SPY"],
            benchmark="SPY",
        )
        assert m.benchmark == "SPY"

    def test_etf_basket_valid_multi_symbol(self):
        m = UniverseModel(
            name="etf-basket", description="Multi ETF.",
            universe_type="etf_basket", symbols=["SPY", "QQQ", "TLT"],
        )
        assert len(m.symbols) == 3
        assert m.valid

    def test_sector_etf_valid(self):
        m = UniverseModel(
            name="sector-etfs", description="Sector ETFs.",
            universe_type="sector_etf", symbols=["XLK", "XLF", "XLE"],
        )
        assert m.valid

    def test_manual_list_valid(self):
        m = UniverseModel(
            name="custom", description="Custom list.",
            universe_type="manual_list", symbols=["AAPL", "MSFT"],
        )
        assert m.valid

    def test_invalid_universe_type(self):
        m = UniverseModel(
            name="bad", description="Bad type.",
            universe_type="unknown_type", symbols=["SPY"],
        )
        assert not m.valid
        errors = m.validate()
        assert any("universe_type" in e for e in errors)

    def test_empty_symbols_invalid(self):
        m = UniverseModel(
            name="empty", description="Empty symbols.",
            universe_type="etf_basket", symbols=[],
        )
        assert not m.valid
        errors = m.validate()
        assert any("symbols" in e or "empty" in e for e in errors)

    def test_single_symbol_with_multiple_symbols_invalid(self):
        m = UniverseModel(
            name="bad-single", description="Single type with 2 symbols.",
            universe_type="single_symbol", symbols=["SPY", "QQQ"],
        )
        assert not m.valid
        errors = m.validate()
        assert any("single_symbol" in e or "exactly one" in e for e in errors)

    def test_duplicate_symbols_invalid(self):
        m = UniverseModel(
            name="dupes", description="Duplicates.",
            universe_type="etf_basket", symbols=["SPY", "SPY", "QQQ"],
        )
        assert not m.valid
        errors = m.validate()
        assert any("duplicate" in e.lower() or "unique" in e.lower() for e in errors)

    def test_lowercase_symbols_invalid(self):
        m = UniverseModel(
            name="lowercase", description="Lowercase symbols.",
            universe_type="single_symbol", symbols=["spy"],
        )
        assert not m.valid
        errors = m.validate()
        assert any("uppercase" in e.lower() or "spy" in e for e in errors)

    def test_benchmark_not_in_symbols_warning(self):
        m = UniverseModel(
            name="etf-basket", description="ETF basket.",
            universe_type="etf_basket", symbols=["QQQ", "TLT"],
            benchmark="SPY",  # not in symbols
        )
        # Should still be valid (benchmark outside universe is a warning, not error)
        assert m.valid
        warnings = m.validate_warnings()
        assert any("benchmark" in w.lower() for w in warnings)

    def test_valid_property_true_when_no_errors(self):
        m = UniverseModel(
            name="spy", description="SPY.", universe_type="single_symbol",
            symbols=["SPY"],
        )
        assert m.valid is True

    def test_valid_property_false_when_errors(self):
        m = UniverseModel(
            name="x", description="x.", universe_type="bad_type", symbols=[],
        )
        assert m.valid is False


# ---------------------------------------------------------------------------
# Section B: Serialization round-trip
# ---------------------------------------------------------------------------


class TestUniverseModelSerialization:
    def test_to_dict_contains_all_fields(self):
        m = UniverseModel(
            name="spy-uni", description="SPY universe.",
            universe_type="single_symbol", symbols=["SPY"],
            benchmark="SPY", selection_rules={"allow_otc": False},
            tags=["large-cap"],
        )
        d = m.to_dict()
        assert d["name"] == "spy-uni"
        assert d["description"] == "SPY universe."
        assert d["universe_type"] == "single_symbol"
        assert d["symbols"] == ["SPY"]
        assert d["benchmark"] == "SPY"
        assert d["selection_rules"] == {"allow_otc": False}
        assert d["tags"] == ["large-cap"]

    def test_round_trip_single_symbol(self):
        original = UniverseModel(
            name="spy", description="SPY.", universe_type="single_symbol",
            symbols=["SPY"], benchmark="SPY",
        )
        restored = UniverseModel.from_dict(original.to_dict())
        assert restored.name == original.name
        assert restored.symbols == original.symbols
        assert restored.benchmark == original.benchmark
        assert restored.universe_type == original.universe_type

    def test_round_trip_etf_basket(self):
        original = UniverseModel(
            name="etf-basket", description="ETF basket.",
            universe_type="etf_basket", symbols=["SPY", "QQQ", "TLT"],
            benchmark="SPY", tags=["etf", "core"],
        )
        restored = UniverseModel.from_dict(original.to_dict())
        assert restored.symbols == original.symbols
        assert restored.tags == original.tags

    def test_from_dict_without_benchmark_defaults_to_first_symbol(self):
        d = {
            "name": "test", "description": "test.",
            "universe_type": "single_symbol", "symbols": ["GLD"],
        }
        m = UniverseModel.from_dict(d)
        assert m.benchmark == "GLD"

    def test_from_dict_without_selection_rules_defaults_to_empty(self):
        d = {
            "name": "test", "description": "test.",
            "universe_type": "single_symbol", "symbols": ["SPY"],
        }
        m = UniverseModel.from_dict(d)
        assert m.selection_rules == {}

    def test_from_dict_without_tags_defaults_to_empty(self):
        d = {
            "name": "test", "description": "test.",
            "universe_type": "single_symbol", "symbols": ["SPY"],
        }
        m = UniverseModel.from_dict(d)
        assert m.tags == []


# ---------------------------------------------------------------------------
# Section C: Factory classmethods
# ---------------------------------------------------------------------------


class TestUniverseModelFactories:
    def test_create_single_symbol_basic(self):
        m = UniverseModel.create_single_symbol("SPY")
        assert m.symbols == ["SPY"]
        assert m.universe_type == "single_symbol"
        assert m.benchmark == "SPY"
        assert m.valid

    def test_create_single_symbol_normalizes_case(self):
        m = UniverseModel.create_single_symbol("spy")
        assert m.symbols == ["SPY"]
        assert m.valid

    def test_create_single_symbol_strips_whitespace(self):
        m = UniverseModel.create_single_symbol("  QQQ  ")
        assert m.symbols == ["QQQ"]

    def test_create_etf_basket_basic(self):
        m = UniverseModel.create_etf_basket(["SPY", "QQQ", "TLT"])
        assert m.universe_type == "etf_basket"
        assert "SPY" in m.symbols
        assert "QQQ" in m.symbols
        assert m.valid

    def test_create_etf_basket_normalizes_case(self):
        m = UniverseModel.create_etf_basket(["spy", "qqq", "tlt"])
        assert m.symbols == ["SPY", "QQQ", "TLT"]
        assert m.valid

    def test_create_etf_basket_custom_name(self):
        m = UniverseModel.create_etf_basket(["SPY", "QQQ"], name="my-basket")
        assert m.name == "my-basket"

    def test_create_etf_basket_default_benchmark_is_first(self):
        m = UniverseModel.create_etf_basket(["QQQ", "TLT", "GLD"])
        assert m.benchmark == "QQQ"

    def test_create_etf_basket_deduplicates(self):
        m = UniverseModel.create_etf_basket(["SPY", "SPY", "QQQ"])
        assert len(m.symbols) == 2
        assert m.valid

    def test_create_single_symbol_empty_raises(self):
        with pytest.raises((ValueError, AssertionError)):
            UniverseModel.create_single_symbol("")


# ---------------------------------------------------------------------------
# Section D: ResearchCandidate integration
# ---------------------------------------------------------------------------


class TestResearchCandidateUniverseModel:
    def test_candidate_defaults_universe_model_to_none(self):
        c = _make_candidate()
        assert c.universe_model is None

    def test_candidate_accepts_universe_model(self):
        m = UniverseModel.create_single_symbol("QQQ")
        c = _make_candidate(universe_model=m)
        assert c.universe_model is m

    def test_to_dict_includes_universe_model_when_set(self):
        m = UniverseModel.create_single_symbol("QQQ")
        c = _make_candidate(universe_model=m)
        d = c.to_dict()
        assert "universe_model" in d
        assert d["universe_model"]["symbols"] == ["QQQ"]

    def test_to_dict_universe_model_is_none_when_not_set(self):
        c = _make_candidate()
        d = c.to_dict()
        assert d.get("universe_model") is None

    def test_from_dict_restores_universe_model(self):
        from src.research_candidate.model import ResearchCandidate
        m = UniverseModel.create_single_symbol("TLT")
        c = _make_candidate(universe_model=m)
        d = c.to_dict()
        restored = ResearchCandidate.from_dict(d)
        assert restored.universe_model is not None
        assert restored.universe_model.symbols == ["TLT"]

    def test_from_dict_without_universe_model_gives_none(self):
        from src.research_candidate.model import ResearchCandidate
        c = _make_candidate()
        d = c.to_dict()
        d.pop("universe_model", None)
        restored = ResearchCandidate.from_dict(d)
        assert restored.universe_model is None

    def test_old_candidate_dict_without_universe_model_loads(self):
        """Backward compatibility: JSON from before Phase 23C must still load."""
        from src.research_candidate.model import ResearchCandidate
        # Build a dict that has no 'universe_model' key at all
        c = _make_candidate()
        d = c.to_dict()
        # Explicitly remove the key to simulate old JSON
        d.pop("universe_model", None)
        restored = ResearchCandidate.from_dict(d)
        assert restored.universe_model is None

    def test_validator_validates_universe_model_when_present(self):
        from src.research_candidate.model import ResearchCandidateValidator
        # Invalid universe_model (empty symbols) should surface a warning or error
        bad_universe = UniverseModel(
            name="bad", description="bad.", universe_type="single_symbol",
            symbols=[],  # invalid
        )
        c = _make_candidate(universe_model=bad_universe)
        result = ResearchCandidateValidator().validate(c)
        # Either an error or warning about the universe
        all_messages = result.errors + result.warnings
        assert any("universe" in msg.lower() for msg in all_messages)


# ---------------------------------------------------------------------------
# Section E: Adapter universe/benchmark resolution order
# ---------------------------------------------------------------------------


class TestAdapterUniverseResolution:
    def test_universe_model_symbols_used_when_present(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        m = UniverseModel.create_single_symbol("QQQ")
        c = _make_candidate(universe_model=m, portfolio_universe=["SPY"])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.universe == ["QQQ"]

    def test_portfolio_universe_used_when_no_universe_model(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        c = _make_candidate(portfolio_universe=["SPY"])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.universe == ["SPY"]

    def test_defaults_to_spy_when_both_missing(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        c = _make_candidate(portfolio_universe=[])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.universe == ["SPY"]

    def test_benchmark_comes_from_universe_model(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        m = UniverseModel.create_single_symbol("GLD")
        c = _make_candidate(universe_model=m)
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.benchmark == "GLD"

    def test_benchmark_defaults_to_spy_without_universe_model(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        c = _make_candidate(portfolio_universe=["SPY"])
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.benchmark == "SPY"

    def test_strategy_spec_universe_from_universe_model(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        m = UniverseModel.create_single_symbol("TLT")
        c = _make_candidate(universe_model=m)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(c)
        assert spec.universe == ["TLT"]

    def test_strategy_spec_benchmark_from_universe_model(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        m = UniverseModel.create_single_symbol("GLD")
        c = _make_candidate(universe_model=m)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(c)
        assert spec.benchmark == "GLD"

    def test_existing_spy_default_still_works(self):
        """Backward compat: candidates without universe_model still produce SPY."""
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        c = _make_candidate()
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(c)
        assert dsl.universe == ["SPY"]


# ---------------------------------------------------------------------------
# Section F: RepairService universe normalization
# ---------------------------------------------------------------------------


class TestRepairServiceUniverseNormalization:
    def test_repair_normalizes_lowercase_symbols(self):
        from src.research_candidate.repair import ResearchCandidateRepairService
        m = UniverseModel(
            name="test", description="test.", universe_type="single_symbol",
            symbols=["spy"],  # lowercase — needs repair
        )
        c = _make_candidate(universe_model=m)
        result = ResearchCandidateRepairService().repair(c)
        assert result.candidate.universe_model.symbols == ["SPY"]
        assert result.repaired

    def test_repair_removes_duplicate_symbols(self):
        from src.research_candidate.repair import ResearchCandidateRepairService
        m = UniverseModel(
            name="test", description="test.", universe_type="etf_basket",
            symbols=["SPY", "SPY", "QQQ"],
        )
        c = _make_candidate(universe_model=m)
        result = ResearchCandidateRepairService().repair(c)
        assert len(result.candidate.universe_model.symbols) == 2
        assert result.repaired

    def test_repair_defaults_missing_benchmark(self):
        from src.research_candidate.repair import ResearchCandidateRepairService
        # Create a universe model with benchmark explicitly None (edge case)
        m = UniverseModel(
            name="test", description="test.", universe_type="etf_basket",
            symbols=["QQQ", "TLT"], benchmark=None,  # no benchmark set
        )
        # Force benchmark to None bypassing the __post_init__ default
        m.benchmark = None
        c = _make_candidate(universe_model=m)
        result = ResearchCandidateRepairService().repair(c)
        assert result.candidate.universe_model.benchmark == "QQQ"
        assert result.repaired

    def test_repair_no_changes_when_universe_model_is_none(self):
        from src.research_candidate.repair import ResearchCandidateRepairService
        c = _make_candidate()  # no universe_model
        # Count warnings before
        result = ResearchCandidateRepairService().repair(c)
        # No universe-related repairs should be in warnings
        universe_warnings = [w for w in result.warnings if "universe" in w.lower()]
        assert universe_warnings == []

    def test_repair_valid_universe_model_no_changes(self):
        from src.research_candidate.repair import ResearchCandidateRepairService
        m = UniverseModel.create_single_symbol("GLD")
        c = _make_candidate(universe_model=m)
        result = ResearchCandidateRepairService().repair(c)
        # Universe already valid — no universe repairs should be recorded
        universe_repairs = [w for w in result.warnings if "universe" in w.lower()]
        assert universe_repairs == []
