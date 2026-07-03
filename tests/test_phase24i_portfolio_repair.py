"""Phase 24I — Portfolio model selection_value repair.

Tests that ResearchCandidateRepairService correctly repairs
portfolio_model.selection_value <= 0 for TOP_N selection:

  A. Repair using universe_model.symbols as the size source.
  B. Repair using portfolio_model.universe as the fallback source.
  C. No-repair cases (valid values, other methods, no universe).
  D. Warning content and format.
  E. Integration with AIResearchCandidateGenerationService.
"""

from __future__ import annotations

import uuid

import pytest

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionModel, ExecutionStyle
from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)
from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
from src.research_candidate.repair import ResearchCandidateRepairService
from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel
from src.universe.model import UniverseModel


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _make_portfolio_model(
    selection_method: PortfolioSelectionMethod = PortfolioSelectionMethod.TOP_N,
    selection_value: float = 1.0,
    universe: list[str] | None = None,
) -> PortfolioModel:
    return PortfolioModel(
        name="test-portfolio",
        description="Test portfolio.",
        selection_method=selection_method,
        selection_value=selection_value,
        weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
        constraints=PortfolioConstraints(
            max_positions=10,
            max_position_pct=1.0,
            min_position_pct=0.01,
            allow_cash=True,
            long_only=True,
        ),
        rebalance_frequency="monthly",
        universe=list(universe) if universe is not None else [],
    )


def _make_candidate(
    *,
    selection_method: PortfolioSelectionMethod = PortfolioSelectionMethod.TOP_N,
    selection_value: float = 1.0,
    portfolio_universe: list[str] | None = None,
    universe_model: UniverseModel | None = None,
) -> ResearchCandidate:
    return ResearchCandidate(
        id=str(uuid.uuid4()),
        name="portfolio-repair-test",
        description="Portfolio repair test candidate.",
        hypothesis=ResearchHypothesis(
            title="Momentum",
            statement="Momentum persists.",
            rationale="Evidence.",
            expected_edge="Trend premium.",
            risks=[],
        ),
        alpha_model=AlphaModel(
            name="test-alpha",
            description="Single factor.",
            factors=[
                AlphaFactor(
                    name="252d-momentum",
                    factor_type=AlphaFactorType.MOMENTUM,
                    lookback=252,
                    weight=1.0,
                    direction="positive",
                )
            ],
            score_method="weighted_sum",
            entry_threshold=0.5,
            exit_threshold=0.0,
        ),
        portfolio_model=_make_portfolio_model(
            selection_method=selection_method,
            selection_value=selection_value,
            universe=portfolio_universe,
        ),
        risk_model=RiskModel(
            name="basic-risk",
            description="Basic risk.",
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
            name="daily-close",
            description="Daily close.",
            style=ExecutionStyle.MARKET_CLOSE,
            frequency="daily",
            cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
            allow_partial_fills=True,
            minimum_holding_days=1,
        ),
        universe_model=universe_model,
    )


# ---------------------------------------------------------------------------
# Section A: Repair using universe_model.symbols as the size source
# ---------------------------------------------------------------------------


class TestRepairViaUniverseModel:
    def test_zero_value_multi_symbol_repaired_to_2(self):
        um = UniverseModel(
            name="etf-basket",
            description="ETF basket.",
            universe_type="etf_basket",
            symbols=["SPY", "QQQ", "TLT", "GLD"],
        )
        candidate = _make_candidate(selection_value=0.0, universe_model=um)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_zero_value_single_symbol_repaired_to_1(self):
        um = UniverseModel(
            name="spy-universe",
            description="Single symbol.",
            universe_type="single_symbol",
            symbols=["SPY"],
        )
        candidate = _make_candidate(selection_value=0.0, universe_model=um)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(1.0)

    def test_two_symbols_repaired_to_2(self):
        um = UniverseModel(
            name="two-etf",
            description="Two ETFs.",
            universe_type="etf_basket",
            symbols=["SPY", "TLT"],
        )
        candidate = _make_candidate(selection_value=0.0, universe_model=um)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_universe_model_takes_priority_over_portfolio_universe(self):
        um = UniverseModel(
            name="multi-etf",
            description="Multi.",
            universe_type="etf_basket",
            symbols=["SPY", "QQQ"],
        )
        # portfolio_model.universe has only 1 symbol — universe_model should win
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY"],
            universe_model=um,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Section B: Repair using portfolio_model.universe as fallback
# ---------------------------------------------------------------------------


class TestRepairViaPortfolioUniverse:
    def test_zero_value_multi_symbol_portfolio_universe_repaired_to_2(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ", "TLT"],
            universe_model=None,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_zero_value_single_symbol_portfolio_universe_repaired_to_1(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY"],
            universe_model=None,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(1.0)

    def test_empty_universe_model_uses_portfolio_universe(self):
        # universe_model present but symbols is empty → fall through to portfolio_model.universe
        um = UniverseModel(
            name="empty-um",
            description="No symbols yet.",
            universe_type="etf_basket",
            symbols=[],
        )
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
            universe_model=um,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Section C: No-repair cases
# ---------------------------------------------------------------------------


class TestNoRepair:
    def test_valid_positive_selection_value_unchanged(self):
        candidate = _make_candidate(
            selection_value=5.0,
            portfolio_universe=["SPY", "QQQ", "TLT"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(5.0)

    def test_top_percent_zero_repaired_to_20(self):
        # Phase 25C: TOP_PERCENT sv=0 is now repaired to 20.0 (top 20%)
        candidate = _make_candidate(
            selection_method=PortfolioSelectionMethod.TOP_PERCENT,
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(20.0)
        assert any("selection_value" in w and "top_percent" in w.lower() for w in result.warnings)

    def test_threshold_zero_repaired_to_05(self):
        # Phase 25C: THRESHOLD sv=0 is now repaired to 0.5 (midpoint of (0,1])
        candidate = _make_candidate(
            selection_method=PortfolioSelectionMethod.THRESHOLD,
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.5)
        assert any("selection_value" in w and "threshold" in w.lower() for w in result.warnings)

    def test_top_n_zero_without_universe_not_repaired(self):
        # Cannot infer: no universe_model, no portfolio_model.universe
        candidate = _make_candidate(
            selection_method=PortfolioSelectionMethod.TOP_N,
            selection_value=0.0,
            portfolio_universe=None,
            universe_model=None,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        # Value unchanged — validator will raise the hard error
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.0)
        assert not any("selection_value" in w for w in result.warnings)

    def test_top_n_positive_value_not_modified(self):
        candidate = _make_candidate(
            selection_value=3.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(3.0)
        assert not any("selection_value" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Section D: Warning content and format
# ---------------------------------------------------------------------------


class TestWarning:
    def test_warning_emitted_on_repair(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert any("selection_value" in w for w in result.warnings)

    def test_warning_mentions_repaired_text(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        sel_warnings = [w for w in result.warnings if "selection_value" in w]
        assert len(sel_warnings) == 1
        assert "repaired portfolio_model.selection_value" in sel_warnings[0]
        assert "top_n" in sel_warnings[0]

    def test_warning_mentions_original_and_repaired_value(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ", "TLT"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        sel_warning = next(w for w in result.warnings if "selection_value" in w)
        assert "0" in sel_warning   # original value mentioned
        assert "2" in sel_warning   # repaired value mentioned

    def test_no_warning_when_no_repair_needed(self):
        candidate = _make_candidate(
            selection_value=5.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("selection_value" in w for w in result.warnings)

    def test_repaired_flag_set(self):
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.repaired is True

    def test_repaired_flag_false_when_no_repair(self):
        candidate = _make_candidate(
            selection_value=5.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        # may have other warnings; check no selection_value warning
        assert not any("selection_value" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Section E: Integration — repaired candidate passes validation
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_repaired_candidate_passes_portfolio_validator(self):
        from src.portfolio.model import PortfolioModelValidator

        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ", "TLT"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        val = PortfolioModelValidator().validate(result.candidate.portfolio_model)
        assert val.valid, f"Unexpected errors: {val.errors}"

    def test_non_inferable_invalid_value_still_fails_validation(self):
        from src.portfolio.model import PortfolioModelValidator

        candidate = _make_candidate(
            selection_method=PortfolioSelectionMethod.TOP_N,
            selection_value=0.0,
            portfolio_universe=None,
            universe_model=None,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        val = PortfolioModelValidator().validate(result.candidate.portfolio_model)
        assert not val.valid
        assert any("selection_value" in e for e in val.errors)

    def test_top_percent_zero_passes_validation_after_repair(self):
        # Phase 25C: TOP_PERCENT sv=0 is now repaired to 20.0, so validation passes.
        from src.portfolio.model import PortfolioModelValidator

        candidate = _make_candidate(
            selection_method=PortfolioSelectionMethod.TOP_PERCENT,
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        val = PortfolioModelValidator().validate(result.candidate.portfolio_model)
        assert val.valid

    def test_ai_service_repair_warning_in_result(self):
        """AIResearchCandidateGenerationService propagates selection_value repair warning."""
        import json

        from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
        from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
        from src.llm.task_service import LLMTaskService

        # Build a mock provider that returns a valid RC but with selection_value=0
        _MOCK_RC = {
            "id": "test-rc-sv-repair",
            "name": "sv-repair-test",
            "description": "selection_value repair test.",
            "status": "draft",
            "tags": ["test"],
            "notes": [],
            "hypothesis": {
                "title": "Momentum",
                "statement": "Momentum persists.",
                "rationale": "Evidence.",
                "expected_edge": "Trend.",
                "risks": [],
            },
            "alpha_model": {
                "name": "momentum-alpha",
                "description": "Momentum.",
                "factors": [
                    {
                        "name": "252d-momentum",
                        "factor_type": "momentum",
                        "lookback": 252,
                        "weight": 1.0,
                        "direction": "positive",
                        "parameters": {},
                    }
                ],
                "score_method": "weighted_sum",
                "entry_threshold": 0.5,
                "exit_threshold": 0.0,
            },
            "portfolio_model": {
                "name": "top-n-portfolio",
                "description": "Top N.",
                "selection_method": "top_n",
                "selection_value": 0.0,      # ← bad value we're repairing
                "weighting_method": "equal_weight",
                "constraints": {
                    "max_positions": 4,
                    "max_position_pct": 0.30,
                    "min_position_pct": 0.01,
                    "allow_cash": True,
                    "long_only": True,
                },
                "rebalance_frequency": "monthly",
                "universe": ["SPY", "QQQ", "TLT", "GLD"],
            },
            "risk_model": {
                "name": "conservative-risk",
                "description": "No margin.",
                "constraints": [
                    {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
                ],
                "allow_margin": False,
                "allow_shorting": False,
            },
            "execution_model": {
                "name": "daily-close",
                "description": "Daily close.",
                "style": "market_close",
                "frequency": "daily",
                "cost": {"model": "fixed_bps", "value": 5.0},
                "allow_partial_fills": True,
                "minimum_holding_days": 1,
            },
            "universe_model": {
                "name": "risk_on_off",
                "description": "Risk on/off basket.",
                "universe_type": "etf_basket",
                "symbols": ["SPY", "QQQ", "TLT", "GLD"],
                "benchmark": "SPY",
                "selection_rules": {},
                "tags": [],
            },
        }

        class _FixedProvider(LLMProvider):
            def complete(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(content=json.dumps(_MOCK_RC), model="fixed")

        from src.llm.contracts import StrategyGenerationInput

        svc = AIResearchCandidateGenerationService(
            task_service=LLMTaskService(provider=_FixedProvider())
        )
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )
        sv_warnings = [w for w in result.warnings if "selection_value" in w]
        assert len(sv_warnings) == 1
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)
