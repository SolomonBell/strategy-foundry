"""Phase 23D — Curated Universe Selection.

Sections:
  A. UniverseCatalog — approved symbols and named baskets.
  B. Prompt Builder — universe constraints in system prompt.
  C. Repair and validation — catalog-aware symbol handling.
  D. Adapter integration — catalog universe reaches pipeline.
"""

from __future__ import annotations

import pytest

from src.universe.catalog import (
    approved_symbols,
    approved_universes,
    get_universe,
    resolve_universe_choice,
    validate_symbols,
)
from src.universe.model import UniverseModel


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
        id="test-23d",
        name="test-candidate",
        description="Phase 23D test candidate.",
        hypothesis=ResearchHypothesis(
            title="Test",
            statement="Momentum works.",
            rationale="Literature support.",
            expected_edge="Alpha capture.",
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


# ===========================================================================
# Section A: Approved symbols and named baskets
# ===========================================================================


_EXPECTED_SINGLE = frozenset({"SPY", "QQQ", "IWM", "DIA", "TLT", "GLD"})
_EXPECTED_SECTORS = frozenset(
    {"XLK", "XLF", "XLE", "XLV", "XLU", "XLP", "XLY", "XLI", "XLB", "XLC", "XLRE"}
)
_EXPECTED_BASKETS = frozenset(
    {"core_us_equity", "risk_on_off", "sector_rotation", "defensive_sectors", "growth_sectors"}
)


class TestApprovedSymbols:
    def test_contains_all_single_symbol_etfs(self):
        assert _EXPECTED_SINGLE.issubset(approved_symbols())

    def test_contains_all_sector_etfs(self):
        assert _EXPECTED_SECTORS.issubset(approved_symbols())

    def test_all_symbols_are_uppercase(self):
        for s in approved_symbols():
            assert s == s.upper(), f"symbol {s!r} is not uppercase"

    def test_minimum_symbol_count(self):
        assert len(approved_symbols()) >= 17  # 6 single + 11 sector

    def test_returns_independent_set(self):
        s1 = approved_symbols()
        s1.add("FAKE")
        assert "FAKE" not in approved_symbols()


class TestApprovedUniverses:
    def test_contains_all_expected_baskets(self):
        assert _EXPECTED_BASKETS.issubset(set(approved_universes()))

    def test_values_are_universe_models(self):
        for name, um in approved_universes().items():
            assert isinstance(um, UniverseModel), f"{name!r} value is not a UniverseModel"

    def test_all_basket_symbols_are_approved(self):
        syms = approved_symbols()
        for name, um in approved_universes().items():
            for s in um.symbols:
                assert s in syms, f"basket {name!r} contains unapproved symbol {s!r}"

    def test_returns_independent_copies(self):
        u1 = approved_universes()
        u1["risk_on_off"].symbols.append("FAKE")
        u2 = approved_universes()
        assert "FAKE" not in u2["risk_on_off"].symbols

    def test_basket_symbols_non_empty(self):
        for name, um in approved_universes().items():
            assert um.symbols, f"basket {name!r} has no symbols"

    def test_risk_on_off_symbols(self):
        um = approved_universes()["risk_on_off"]
        assert set(um.symbols) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_core_us_equity_symbols(self):
        um = approved_universes()["core_us_equity"]
        assert set(um.symbols) == {"SPY", "QQQ", "IWM", "DIA"}

    def test_sector_rotation_covers_all_sectors(self):
        um = approved_universes()["sector_rotation"]
        assert _EXPECTED_SECTORS.issubset(set(um.symbols))

    def test_defensive_sectors_symbols(self):
        um = approved_universes()["defensive_sectors"]
        assert set(um.symbols) == {"XLU", "XLP", "XLV"}

    def test_growth_sectors_symbols(self):
        um = approved_universes()["growth_sectors"]
        assert set(um.symbols) == {"XLK", "XLY", "XLC"}


class TestGetUniverse:
    def test_returns_universe_model(self):
        assert isinstance(get_universe("risk_on_off"), UniverseModel)

    def test_returns_copy_not_same_object(self):
        assert get_universe("risk_on_off") is not get_universe("risk_on_off")

    def test_mutation_does_not_affect_catalog(self):
        um = get_universe("core_us_equity")
        um.symbols.append("FAKE")
        um2 = get_universe("core_us_equity")
        assert "FAKE" not in um2.symbols

    def test_unknown_name_raises_key_error(self):
        with pytest.raises(KeyError, match="not found in catalog"):
            get_universe("nonexistent_basket")

    def test_all_basket_names_retrievable(self):
        for name in _EXPECTED_BASKETS:
            um = get_universe(name)
            assert um.symbols


class TestValidateSymbols:
    def test_approved_symbols_return_no_errors(self):
        assert validate_symbols(["SPY", "QQQ", "TLT"]) == []

    def test_unknown_symbol_returns_error(self):
        errors = validate_symbols(["NVDA"])
        assert len(errors) == 1
        assert "NVDA" in errors[0]

    def test_case_insensitive_approval(self):
        # lowercase "spy" normalizes to "SPY" which is approved
        assert validate_symbols(["spy"]) == []

    def test_mixed_valid_and_invalid(self):
        errors = validate_symbols(["SPY", "NVDA", "QQQ", "TSLA"])
        assert len(errors) == 2
        combined = " ".join(errors)
        assert "NVDA" in combined and "TSLA" in combined

    def test_empty_list_returns_no_errors(self):
        assert validate_symbols([]) == []

    def test_sector_etfs_are_valid(self):
        assert validate_symbols(["XLK", "XLF", "XLE", "XLV"]) == []

    def test_all_approved_symbols_pass(self):
        assert validate_symbols(sorted(approved_symbols())) == []


class TestResolveUniverseChoice:
    def test_resolve_single_symbol_string(self):
        um = resolve_universe_choice("SPY")
        assert um.symbols == ["SPY"]
        assert um.universe_type == "single_symbol"

    def test_resolve_basket_name(self):
        um = resolve_universe_choice("risk_on_off")
        assert set(um.symbols) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_resolve_list_multiple(self):
        um = resolve_universe_choice(["SPY", "QQQ", "TLT"])
        assert set(um.symbols) == {"SPY", "QQQ", "TLT"}

    def test_resolve_list_single_creates_single_symbol(self):
        um = resolve_universe_choice(["GLD"])
        assert um.symbols == ["GLD"]
        assert um.universe_type == "single_symbol"

    def test_case_insensitive_symbol(self):
        um = resolve_universe_choice("spy")
        assert um.symbols == ["SPY"]

    def test_case_insensitive_basket_name(self):
        um = resolve_universe_choice("RISK_ON_OFF")
        assert set(um.symbols) == {"SPY", "QQQ", "TLT", "GLD"}

    def test_unknown_string_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown universe choice"):
            resolve_universe_choice("NVDA")

    def test_list_with_unknown_symbol_raises(self):
        with pytest.raises(ValueError):
            resolve_universe_choice(["SPY", "NVDA"])

    def test_basket_returns_copy(self):
        u1 = resolve_universe_choice("risk_on_off")
        u2 = resolve_universe_choice("risk_on_off")
        assert u1 is not u2

    def test_no_shared_mutable_state_across_calls(self):
        u1 = resolve_universe_choice("core_us_equity")
        u1.symbols.append("FAKE")
        u2 = resolve_universe_choice("core_us_equity")
        assert "FAKE" not in u2.symbols

    def test_resolve_all_basket_names(self):
        for name in _EXPECTED_BASKETS:
            um = resolve_universe_choice(name)
            assert um.symbols

    def test_resolve_all_approved_single_symbols(self):
        for sym in _EXPECTED_SINGLE:
            um = resolve_universe_choice(sym)
            assert um.symbols == [sym]


# ===========================================================================
# Section B: Prompt Builder — universe constraints
# ===========================================================================


def _get_rc_system_prompt() -> str:
    from src.llm.contracts import StrategyGenerationInput
    from src.llm.prompt_builder import LLMPromptBuilder

    builder = LLMPromptBuilder()
    inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
    request = builder.build_research_candidate_generation_request(inp)
    return next(m.content for m in request.messages if m.role == "system")


class TestPromptBuilderUniverseConstraints:
    def test_prompt_includes_approved_single_symbols(self):
        system = _get_rc_system_prompt()
        for sym in _EXPECTED_SINGLE:
            assert sym in system, f"approved symbol {sym!r} missing from prompt"

    def test_prompt_includes_sector_etfs(self):
        system = _get_rc_system_prompt()
        for sym in _EXPECTED_SECTORS:
            assert sym in system, f"sector ETF {sym!r} missing from prompt"

    def test_prompt_includes_basket_names(self):
        system = _get_rc_system_prompt()
        for name in _EXPECTED_BASKETS:
            assert name in system, f"basket name {name!r} missing from prompt"

    def test_prompt_warns_against_inventing_tickers(self):
        system = _get_rc_system_prompt()
        lower = system.lower()
        assert any(
            kw in lower for kw in ["do not invent", "unapproved", "approved"]
        ), "prompt must warn against inventing tickers"

    def test_other_prompt_types_unaffected(self):
        """hypothesis and strategy generation prompts must not be modified."""
        from src.llm.contracts import HypothesisPromptInput
        from src.llm.prompt_builder import LLMPromptBuilder

        builder = LLMPromptBuilder()
        hyp_req = builder.build_hypothesis_request(
            HypothesisPromptInput(research_context="test", universe=["SPY"])
        )
        hyp_system = next(m.content for m in hyp_req.messages if m.role == "system")
        # hypothesis prompt should not have basket names (only RC prompt is updated)
        assert "risk_on_off" not in hyp_system


# ===========================================================================
# Section C: Repair and catalog-aware validation
# ===========================================================================


class TestCatalogAwareRepair:
    def test_lowercase_symbols_normalized(self):
        """Existing repair: lowercase → uppercase (pre-Phase-23D behaviour)."""
        um = UniverseModel(
            name="test",
            description="test.",
            universe_type="single_symbol",
            symbols=["spy"],
        )
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.repair import ResearchCandidateRepairService

        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.universe_model.symbols == ["SPY"]
        assert result.repaired

    def test_catalog_name_fills_empty_symbols(self):
        """If universe_model.name is a catalog basket and symbols is empty, fill from catalog."""
        um = UniverseModel(
            name="risk_on_off",
            description="Risk on/off.",
            universe_type="etf_basket",
            symbols=[],
            benchmark=None,
        )
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.repair import ResearchCandidateRepairService

        result = ResearchCandidateRepairService().repair(candidate)
        assert set(result.candidate.universe_model.symbols) == {"SPY", "QQQ", "TLT", "GLD"}
        assert result.repaired

    def test_catalog_fill_sets_benchmark(self):
        """Filling from catalog also sets a benchmark when it was missing."""
        um = UniverseModel(
            name="defensive_sectors",
            description="Defensive.",
            universe_type="sector_etf",
            symbols=[],
            benchmark=None,
        )
        # Force benchmark to None (post-init may have set it from symbols=[])
        um.benchmark = None
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.repair import ResearchCandidateRepairService

        result = ResearchCandidateRepairService().repair(candidate)
        um_out = result.candidate.universe_model
        assert um_out.benchmark is not None
        assert um_out.benchmark in um_out.symbols

    def test_catalog_fill_does_not_overwrite_existing_symbols(self):
        """If symbols are non-empty, catalog fill must not overwrite them."""
        um = UniverseModel(
            name="risk_on_off",
            description="Partial.",
            universe_type="etf_basket",
            symbols=["SPY", "QQQ"],
        )
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.repair import ResearchCandidateRepairService

        result = ResearchCandidateRepairService().repair(candidate)
        assert set(result.candidate.universe_model.symbols) == {"SPY", "QQQ"}

    def test_unknown_symbols_not_silently_replaced(self):
        """Unknown symbols must NOT be auto-replaced with SPY."""
        um = UniverseModel(
            name="custom",
            description="Custom.",
            universe_type="manual_list",
            symbols=["NVDA"],
        )
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.repair import ResearchCandidateRepairService

        result = ResearchCandidateRepairService().repair(candidate)
        assert "NVDA" in result.candidate.universe_model.symbols

    def test_unknown_symbols_produce_validation_error(self):
        """Unknown symbols in universe_model → hard validation error."""
        um = UniverseModel(
            name="custom",
            description="Custom.",
            universe_type="manual_list",
            symbols=["NVDA"],
        )
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.model import ResearchCandidateValidator

        validation = ResearchCandidateValidator().validate(candidate)
        assert not validation.valid
        assert any("NVDA" in e for e in validation.errors)

    def test_spy_only_still_valid(self):
        """SPY-only candidate must remain valid — no catalog regressions."""
        um = UniverseModel.create_single_symbol("SPY")
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.model import ResearchCandidateValidator

        validation = ResearchCandidateValidator().validate(candidate)
        assert validation.valid, validation.errors

    def test_all_catalog_symbols_pass_validation(self):
        """Every approved single symbol passes candidate validation."""
        from src.research_candidate.model import ResearchCandidateValidator

        validator = ResearchCandidateValidator()
        for sym in sorted(_EXPECTED_SINGLE):
            um = UniverseModel.create_single_symbol(sym)
            candidate = _make_candidate(universe_model=um)
            result = validator.validate(candidate)
            assert result.valid, f"catalog symbol {sym!r} failed: {result.errors}"

    def test_no_universe_model_still_valid(self):
        """Candidates without universe_model must pass catalog validation unchanged."""
        candidate = _make_candidate(universe_model=None)
        from src.research_candidate.model import ResearchCandidateValidator

        validation = ResearchCandidateValidator().validate(candidate)
        assert validation.valid, validation.errors


# ===========================================================================
# Section D: Adapter integration
# ===========================================================================


class TestCatalogAdapterIntegration:
    def test_single_symbol_catalog_universe_reaches_dsl(self):
        """A catalog single-symbol universe flows through to QuantStrategyDSL."""
        um = UniverseModel.create_single_symbol("TLT")
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.universe == ["TLT"]

    def test_strategy_spec_receives_catalog_symbol(self):
        """StrategySpec.universe reflects the catalog universe model."""
        um = UniverseModel.create_single_symbol("GLD")
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert "GLD" in spec.universe

    def test_benchmark_resolves_from_catalog_universe(self):
        """Benchmark comes from catalog universe_model.benchmark."""
        um = UniverseModel.create_single_symbol("IWM")
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter

        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.benchmark == "IWM"

    def test_resolve_universe_choice_integration(self):
        """resolve_universe_choice result is a valid UniverseModel for a candidate."""
        um = resolve_universe_choice("QQQ")
        candidate = _make_candidate(universe_model=um)
        from src.research_candidate.model import ResearchCandidateValidator

        validation = ResearchCandidateValidator().validate(candidate)
        assert validation.valid, validation.errors
