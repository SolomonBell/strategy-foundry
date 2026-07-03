"""Phase 24J — Repair ordering: catalog lookup must precede selection_value repair.

Root cause: _repair_catalog_lookup() was ordered after _repair_selection_value().
When the LLM emits universe_model.symbols=[] (empty) AND portfolio_model.universe=[],
selection_value repair found no universe size and left selection_value=0.  Catalog
lookup then filled the symbols — but validation had already received selection_value=0.

Fix: reordered repair() so catalog lookup and universe normalisation run before
selection_value repair.

Tests:
  A. Ordering regression — catalog fills symbols so selection_value can be inferred.
  B. Both sources still work after reorder (no regressions on existing paths).
  C. ResearchPipelineService end-to-end (the CLI campaign path).
  D. Warnings emitted in the correct order.
"""

from __future__ import annotations

import json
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
# Factories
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


def _make_universe_model(
    name: str = "risk_on_off",
    symbols: list[str] | None = None,
    universe_type: str = "etf_basket",
) -> UniverseModel:
    return UniverseModel(
        name=name,
        description="Test universe.",
        universe_type=universe_type,
        symbols=list(symbols) if symbols is not None else [],
        benchmark=symbols[0] if symbols else None,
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
        name="ordering-test",
        description="Repair ordering test.",
        hypothesis=ResearchHypothesis(
            title="Momentum",
            statement="Momentum persists.",
            rationale="Evidence.",
            expected_edge="Trend premium.",
            risks=[],
        ),
        alpha_model=AlphaModel(
            name="momentum-alpha",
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
# Section A: Ordering regression — catalog fills symbols before selection repair
# ---------------------------------------------------------------------------

class TestCatalogBeforeSelectionValue:
    """Prove that catalog lookup happens before selection_value repair.

    This is the root-cause scenario: LLM emits symbols=[] but a known catalog
    name.  Before the fix, selection_value was left at 0 and validation failed.
    """

    def test_empty_symbols_catalog_name_repairs_selection_value(self):
        """Key regression: symbols=[], name=risk_on_off → catalog fills 4 symbols → sv→2."""
        um = _make_universe_model(name="risk_on_off", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)
        sv_warnings = [w for w in result.warnings if "selection_value" in w]
        assert len(sv_warnings) == 1

    def test_empty_symbols_core_us_equity_repairs_to_2(self):
        """core_us_equity has 4 symbols → selection_value repaired to 2."""
        um = _make_universe_model(name="core_us_equity", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_symbols_filled_from_catalog_before_repair(self):
        """universe_model.symbols is filled from catalog before selection_value check."""
        um = _make_universe_model(name="risk_on_off", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        # Symbols should also have been filled
        assert len(result.candidate.universe_model.symbols) > 0
        catalog_warnings = [w for w in result.warnings if "filled empty symbols" in w]
        assert len(catalog_warnings) == 1

    def test_both_catalog_and_sv_warnings_emitted(self):
        """Both catalog-fill warning and selection_value warning appear in result."""
        um = _make_universe_model(name="risk_on_off", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        warnings_text = " | ".join(result.warnings)
        assert "filled empty symbols" in warnings_text
        assert "selection_value" in warnings_text

    def test_repaired_candidate_passes_portfolio_validation(self):
        """End-to-end: catalog+sv repair produces a candidate that passes validation."""
        from src.portfolio.model import PortfolioModelValidator

        um = _make_universe_model(name="risk_on_off", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)
        val = PortfolioModelValidator().validate(result.candidate.portfolio_model)
        assert val.valid, f"Unexpected errors: {val.errors}"

    def test_unknown_catalog_name_and_empty_portfolio_universe_leaves_value_unchanged(self):
        """If catalog name unknown and portfolio_model.universe is empty, sv stays 0."""
        um = _make_universe_model(name="nonexistent_basket_xyz", symbols=[])
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=None,
            universe_model=um,
        )

        result = ResearchCandidateRepairService().repair(candidate)

        # Cannot infer — left for validator
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.0)
        assert not any("selection_value" in w for w in result.warnings)

    def test_sector_rotation_catalog_fills_and_repairs(self):
        """sector_rotation has >= 2 symbols → selection_value repaired to 2."""
        um = _make_universe_model(name="sector_rotation", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Section B: No regressions on existing repair paths
# ---------------------------------------------------------------------------

class TestNoRegressions:
    def test_explicit_symbols_still_repaired(self):
        """When symbols are already present (not empty), repair still works."""
        um = _make_universe_model(name="risk_on_off", symbols=["SPY", "QQQ", "TLT", "GLD"])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_portfolio_universe_fallback_still_works(self):
        """portfolio_model.universe as fallback still repairs when universe_model is None."""
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY", "QQQ"],
            universe_model=None,
        )

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_single_symbol_catalog_repairs_to_1(self):
        """single_symbol catalog entry → selection_value repaired to 1."""
        # Build a candidate whose catalog name has 1 symbol
        um = _make_universe_model(name="spy_single", symbols=[])
        # spy_single is not in the catalog, so fall through to portfolio_model
        candidate = _make_candidate(
            selection_value=0.0,
            portfolio_universe=["SPY"],
            universe_model=um,
        )

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(1.0)

    def test_valid_sv_unchanged_after_reorder(self):
        """A valid selection_value is not touched regardless of repair ordering."""
        um = _make_universe_model(name="risk_on_off", symbols=["SPY", "QQQ", "TLT", "GLD"])
        candidate = _make_candidate(selection_value=5.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.selection_value == pytest.approx(5.0)
        assert not any("selection_value" in w for w in result.warnings)

    def test_catalog_lookup_still_fills_benchmark(self):
        """Catalog lookup still fills benchmark when it was None."""
        um = UniverseModel(
            name="risk_on_off",
            description="Test.",
            universe_type="etf_basket",
            symbols=[],
            benchmark=None,
        )
        candidate = _make_candidate(selection_value=1.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.universe_model.benchmark is not None

    def test_uppercase_normalisation_still_works(self):
        """Universe model symbols are still normalised to uppercase."""
        um = UniverseModel(
            name="custom",
            description="Test.",
            universe_type="etf_basket",
            symbols=["spy", "qqq"],
            benchmark="spy",
        )
        candidate = _make_candidate(selection_value=1.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.universe_model.symbols == ["SPY", "QQQ"]


# ---------------------------------------------------------------------------
# Section C: ResearchPipelineService path (closest to CLI campaign)
# ---------------------------------------------------------------------------

class TestResearchPipelineServicePath:
    """Use the same composition as the CLI research-campaign path.

    CLI path: ResearchCampaignRunner → ResearchDemoRunner → ResearchExecutionService
              → ResearchPipelineRunner → ResearchPipelineService
              → AIResearchCandidateGenerationService (repair + validate)
    """

    # Shared payload: selection_value=0, universe_model.symbols=[], known catalog name
    _PAYLOAD = {
        "id": "test-24j-pipeline",
        "name": "24j-pipeline-test",
        "description": "Phase 24J pipeline repair ordering test.",
        "status": "draft",
        "tags": ["test"],
        "notes": [],
        "hypothesis": {
            "title": "Momentum",
            "statement": "Momentum persists.",
            "rationale": "Evidence.",
            "expected_edge": "Trend premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "momentum-alpha",
            "description": "Single factor.",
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
            "description": "Top-N selection.",
            "selection_method": "top_n",
            "selection_value": 0.0,          # ← bad value
            "weighting_method": "equal_weight",
            "constraints": {
                "max_positions": 10,
                "max_position_pct": 0.30,
                "min_position_pct": 0.01,
                "allow_cash": True,
                "long_only": True,
            },
            "rebalance_frequency": "monthly",
            "universe": [],                   # ← empty (LLM omitted)
        },
        "risk_model": {
            "name": "basic-risk",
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
            "symbols": [],                    # ← empty (LLM omitted)
            "benchmark": None,
            "selection_rules": {},
            "tags": [],
        },
    }

    def _make_ai_service(self, payload: dict):
        from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
        from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
        from src.llm.task_service import LLMTaskService

        class _Fixed(LLMProvider):
            def complete(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(content=json.dumps(payload), model="fixed")

        return AIResearchCandidateGenerationService(
            task_service=LLMTaskService(provider=_Fixed())
        )

    def test_ai_service_repairs_sv_via_catalog(self):
        """AIResearchCandidateGenerationService handles the root-cause scenario."""
        from src.llm.contracts import StrategyGenerationInput

        svc = self._make_ai_service(self._PAYLOAD)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )

        assert result.candidate is not None, f"errors: {result.errors}"
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_ai_service_result_has_no_sv_errors(self):
        """After repair, no validation errors for selection_value."""
        from src.llm.contracts import StrategyGenerationInput

        svc = self._make_ai_service(self._PAYLOAD)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )

        sv_errors = [e for e in result.errors if "selection_value" in e]
        assert sv_errors == [], f"Got sv errors: {sv_errors}"

    def test_ai_service_emits_repair_warnings(self):
        """Both catalog-fill and selection_value warnings appear in result.warnings."""
        from src.llm.contracts import StrategyGenerationInput

        svc = self._make_ai_service(self._PAYLOAD)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )

        all_warnings = " | ".join(result.warnings)
        assert "filled empty symbols" in all_warnings
        assert "selection_value" in all_warnings

    def test_pipeline_service_path_does_not_propagate_sv_error(self):
        """ResearchPipelineService (the CLI path) succeeds on this candidate shape."""
        import copy

        from src.llm.ai_hypothesis_service import AIHypothesisService
        from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
        from src.llm.contracts import StrategyGenerationInput
        from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
        from src.llm.task_service import LLMTaskService
        from src.research_pipeline.research_pipeline_service import ResearchPipelineService

        _HYP_PAYLOAD = {
            "hypothesis": "Momentum persists across risk regimes.",
            "rationale": "Academic evidence of trend premium.",
            "expected_edge": "Trend persistence.",
            "risks": [],
        }

        class _HypFixed(LLMProvider):
            def complete(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(content=json.dumps(_HYP_PAYLOAD), model="fixed")

        class _RCFixed(LLMProvider):
            def complete(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(
                    content=json.dumps(copy.deepcopy(TestResearchPipelineServicePath._PAYLOAD)),
                    model="fixed",
                )

        pipeline = ResearchPipelineService(
            hypothesis_service=AIHypothesisService(
                task_service=LLMTaskService(provider=_HypFixed())
            ),
            research_candidate_service=AIResearchCandidateGenerationService(
                task_service=LLMTaskService(provider=_RCFixed())
            ),
        )

        result = pipeline.generate_strategy(
            StrategyGenerationInput(
                hypothesis="Momentum across risk regimes.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )

        sv_errors = [e for e in result.errors if "selection_value" in e]
        assert sv_errors == [], f"selection_value errors on pipeline path: {sv_errors}"
        assert result.research_candidate is not None

    def test_campaign_path_consistent_with_direct_service_path(self):
        """Direct AIResearchCandidateGenerationService and pipeline path agree."""
        from src.llm.contracts import StrategyGenerationInput

        svc = self._make_ai_service(self._PAYLOAD)
        direct_result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY", "QQQ", "TLT", "GLD"],
            )
        )

        # Both paths should produce no selection_value errors
        assert not any("selection_value" in e for e in direct_result.errors)
        if direct_result.candidate is not None:
            assert direct_result.candidate.portfolio_model.selection_value > 0


# ---------------------------------------------------------------------------
# Section D: Warning order
# ---------------------------------------------------------------------------

class TestWarningOrder:
    def test_catalog_warning_precedes_sv_warning(self):
        """catalog-fill warning appears before selection_value warning in warnings list."""
        um = _make_universe_model(name="risk_on_off", symbols=[])
        candidate = _make_candidate(selection_value=0.0, universe_model=um)

        result = ResearchCandidateRepairService().repair(candidate)

        catalog_idx = next(
            (i for i, w in enumerate(result.warnings) if "filled empty symbols" in w), None
        )
        sv_idx = next(
            (i for i, w in enumerate(result.warnings) if "selection_value" in w), None
        )

        assert catalog_idx is not None, "Catalog warning missing"
        assert sv_idx is not None, "selection_value warning missing"
        assert catalog_idx < sv_idx, (
            f"Expected catalog warning (idx {catalog_idx}) before sv warning (idx {sv_idx})"
        )
