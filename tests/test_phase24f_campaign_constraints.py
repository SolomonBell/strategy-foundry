"""Phase 24F — CampaignConstraints: pre-backtest hard validation.

Tests are written before implementation (TDD).  They must fail first,
then pass after the implementation is complete.

Sections:
  A. validate_candidate — pure function unit tests
  B. ResearchExecutionService integration — backtest not called on violation
  C. CLI wiring — campaign constraints injected by default
"""
from __future__ import annotations

from datetime import date
import pytest

# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionFrequency, ExecutionModel, ExecutionStyle
from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)
from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel


def _make_candidate(
    max_position_pct: float = 0.10,
    long_only: bool = True,
    allow_shorting: bool = False,
    allow_margin: bool = False,
    factors: list[AlphaFactor] | None = None,
) -> ResearchCandidate:
    """Build a minimal valid ResearchCandidate for constraint testing."""
    if factors is None:
        factors = [
            AlphaFactor(
                name="momentum-12m",
                factor_type=AlphaFactorType.RETURN_LOOKBACK,
                lookback=252,
                weight=1.0,
                direction="positive",
            )
        ]
    return ResearchCandidate(
        name="test-candidate",
        description="Test candidate for constraint validation",
        hypothesis=ResearchHypothesis(
            title="Test",
            statement="Momentum persists",
            rationale="JT 1993",
            expected_edge="momentum premium",
        ),
        alpha_model=AlphaModel(
            name="test-alpha",
            description="test",
            factors=factors,
            score_method="weighted_sum",
            entry_threshold=0.0,
            exit_threshold=0.0,
        ),
        portfolio_model=PortfolioModel(
            name="test-portfolio",
            description="test",
            selection_method=PortfolioSelectionMethod.TOP_N,
            selection_value=1.0,
            weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
            constraints=PortfolioConstraints(
                max_positions=1,
                max_position_pct=max_position_pct,
                min_position_pct=max_position_pct,
                allow_cash=True,
                long_only=long_only,
            ),
            rebalance_frequency="daily",
            universe=["SPY"],
        ),
        risk_model=RiskModel(
            name="test-risk",
            description="test",
            constraints=[
                RiskConstraint(
                    constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                    value=0.20,
                    enabled=True,
                    description="max drawdown",
                )
            ],
            allow_margin=allow_margin,
            allow_shorting=allow_shorting,
        ),
        execution_model=ExecutionModel(
            name="test-exec",
            description="test",
            style=ExecutionStyle.MARKET_CLOSE,
            frequency=ExecutionFrequency.DAILY,
            cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
            allow_partial_fills=True,
            minimum_holding_days=1,
        ),
    )


def _dual_momentum_candidate() -> ResearchCandidate:
    """Candidate with two RETURN_LOOKBACK factors — violates max_momentum_factors=1."""
    return _make_candidate(
        factors=[
            AlphaFactor(
                name="return-252",
                factor_type=AlphaFactorType.RETURN_LOOKBACK,
                lookback=252,
                weight=0.5,
                direction="positive",
            ),
            AlphaFactor(
                name="return-126",
                factor_type=AlphaFactorType.RETURN_LOOKBACK,
                lookback=126,
                weight=0.5,
                direction="positive",
            ),
        ]
    )


def _momentum_plus_hvol_candidate() -> ResearchCandidate:
    """Candidate with one RETURN_LOOKBACK + one HVOL — should NOT violate max_momentum_factors=1."""
    return _make_candidate(
        factors=[
            AlphaFactor(
                name="return-126",
                factor_type=AlphaFactorType.RETURN_LOOKBACK,
                lookback=126,
                weight=0.6,
                direction="positive",
            ),
            AlphaFactor(
                name="hvol-63",
                factor_type=AlphaFactorType.HISTORICAL_VOLATILITY,
                lookback=63,
                weight=0.4,
                direction="negative",
            ),
        ]
    )


# ===========================================================================
# Section A: validate_candidate — pure function
# ===========================================================================


class TestValidateCandidatePure:
    """Pure function tests — no I/O, no LLM, no backtest."""

    def _validate(self, candidate, **kw):
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )
        return validate_candidate(candidate, CampaignConstraints(**kw))

    def test_valid_candidate_no_errors_with_empty_constraints(self):
        c = _make_candidate()
        errs = self._validate(c)
        assert errs == []

    def test_valid_candidate_passes_all_constraints(self):
        c = _make_candidate(max_position_pct=0.10)
        errs = self._validate(
            c,
            max_position_pct=0.20,
            require_long_only=True,
            require_no_shorting=True,
            require_no_margin=True,
            max_momentum_factors=1,
        )
        assert errs == []

    # --- max_position_pct ---

    def test_max_position_pct_violation_returns_error(self):
        c = _make_candidate(max_position_pct=0.60)
        errs = self._validate(c, max_position_pct=0.20)
        assert len(errs) == 1
        assert "max_position_pct" in errs[0]
        assert "0.6" in errs[0] or "0.60" in errs[0]
        assert "0.2" in errs[0] or "0.20" in errs[0]

    def test_max_position_pct_exactly_at_limit_passes(self):
        c = _make_candidate(max_position_pct=0.20)
        errs = self._validate(c, max_position_pct=0.20)
        assert errs == []

    def test_max_position_pct_none_is_unconstrained(self):
        c = _make_candidate(max_position_pct=1.0)
        errs = self._validate(c, max_position_pct=None)
        assert errs == []

    # --- long_only ---

    def test_long_only_violation_when_not_long_only(self):
        c = _make_candidate(long_only=False)
        errs = self._validate(c, require_long_only=True)
        assert len(errs) == 1
        assert "long_only" in errs[0]

    def test_long_only_passes_when_candidate_is_long_only(self):
        c = _make_candidate(long_only=True)
        errs = self._validate(c, require_long_only=True)
        assert errs == []

    def test_require_long_only_false_does_not_constrain(self):
        c = _make_candidate(long_only=False)
        errs = self._validate(c, require_long_only=False)
        assert errs == []

    # --- allow_shorting ---

    def test_allow_shorting_violation(self):
        c = _make_candidate(allow_shorting=True)
        errs = self._validate(c, require_no_shorting=True)
        assert len(errs) == 1
        assert "allow_shorting" in errs[0] or "shorting" in errs[0]

    def test_allow_shorting_false_passes(self):
        c = _make_candidate(allow_shorting=False)
        errs = self._validate(c, require_no_shorting=True)
        assert errs == []

    def test_require_no_shorting_false_ignores_shorting(self):
        c = _make_candidate(allow_shorting=True)
        errs = self._validate(c, require_no_shorting=False)
        assert errs == []

    # --- allow_margin ---

    def test_allow_margin_violation(self):
        c = _make_candidate(allow_margin=True)
        errs = self._validate(c, require_no_margin=True)
        assert len(errs) == 1
        assert "allow_margin" in errs[0] or "margin" in errs[0]

    def test_allow_margin_false_passes(self):
        c = _make_candidate(allow_margin=False)
        errs = self._validate(c, require_no_margin=True)
        assert errs == []

    # --- momentum factor count ---

    def test_dual_momentum_factors_violates_max_1(self):
        c = _dual_momentum_candidate()
        errs = self._validate(c, max_momentum_factors=1)
        assert len(errs) == 1
        assert "momentum" in errs[0].lower() or "return" in errs[0].lower()
        # Error should name the offending factors
        assert "return-252" in errs[0] or "return-126" in errs[0]

    def test_single_momentum_factor_passes_max_1(self):
        c = _make_candidate()
        errs = self._validate(c, max_momentum_factors=1)
        assert errs == []

    def test_hvol_factor_does_not_count_toward_momentum_limit(self):
        c = _momentum_plus_hvol_candidate()
        errs = self._validate(c, max_momentum_factors=1)
        assert errs == []

    def test_max_momentum_factors_none_is_unconstrained(self):
        c = _dual_momentum_candidate()
        errs = self._validate(c, max_momentum_factors=None)
        assert errs == []

    def test_momentum_type_also_counts(self):
        """AlphaFactorType.MOMENTUM counts toward the limit, not just RETURN_LOOKBACK."""
        c = _make_candidate(
            factors=[
                AlphaFactor(
                    name="mom-252",
                    factor_type=AlphaFactorType.MOMENTUM,
                    lookback=252,
                    weight=0.5,
                    direction="positive",
                ),
                AlphaFactor(
                    name="return-126",
                    factor_type=AlphaFactorType.RETURN_LOOKBACK,
                    lookback=126,
                    weight=0.5,
                    direction="positive",
                ),
            ]
        )
        errs = self._validate(c, max_momentum_factors=1)
        assert len(errs) == 1

    # --- multiple violations ---

    def test_multiple_violations_accumulate(self):
        c = _make_candidate(
            max_position_pct=0.60,
            allow_shorting=True,
            allow_margin=True,
        )
        errs = self._validate(
            c,
            max_position_pct=0.20,
            require_no_shorting=True,
            require_no_margin=True,
        )
        assert len(errs) == 3

    def test_error_messages_are_descriptive(self):
        c = _make_candidate(max_position_pct=0.60)
        errs = self._validate(c, max_position_pct=0.20)
        assert "candidate violates" in errs[0].lower() or "violates" in errs[0].lower()


# ===========================================================================
# Section B: ResearchExecutionService integration
# ===========================================================================


class _RecordingBacktestRunner:
    """Records whether run() was called."""

    def __init__(self):
        self.call_count = 0

    def run(self, spec):
        from src.backtesting.results import BacktestExecutionResult, BacktestStatus
        self.call_count += 1
        return BacktestExecutionResult(
            engine_name="fake",
            strategy_name="fake",
            status=BacktestStatus.COMPLETED,
            metrics={"sharpe_ratio": 1.2, "net_profit_pct": 10.0, "max_drawdown_pct": 5.0},
        )


class _FixedPipelineRunner:
    """Returns a pre-built ResearchPipelineRun containing a ResearchCandidate."""

    def __init__(self, candidate: ResearchCandidate):
        self._candidate = candidate

    def run(self, inp, metadata=None):
        from src.core.models import StrategySpec
        from src.llm.contracts import HypothesisPromptOutput
        from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
        from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

        spec = StrategySpec(
            hypothesis_id="test-hyp",
            name="test-spec",
            description="test",
            universe=["SPY"],
            in_sample_start=date(2015, 1, 1),
            in_sample_end=date(2020, 12, 31),
            out_of_sample_start=date(2021, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy when mom > 0",
            exit_rules="sell when mom < 0",
            position_sizing="equal",
            max_position_pct=0.10,
        )
        result = ResearchPipelineResult(
            hypothesis=HypothesisPromptOutput(
                hypothesis="test", rationale="", expected_edge="", risks=[]
            ),
            research_candidate=self._candidate,
            strategy_spec=spec,
        )
        return ResearchPipelineRun.create(input=inp, result=result, metadata=metadata)


class _NullScoreProvider:
    def score(self, execution_result, **_kwargs):
        from src.scoring.score_engine import ScoringResult
        return ScoringResult(
            score=50.0,
            passed=True,
            failure_reasons=[],
            warnings=[],
        )


class _NullAnalysisProvider:
    def analyze(self, spec, execution_result, score_result):
        from src.analysis.analysis_report import AnalysisReport
        return AnalysisReport(
            strategy_name="test",
            executive_summary="ok",
            overall_assessment="ok",
            strengths=[],
            weaknesses=[],
            risk_assessment="ok",
            benchmark_assessment="ok",
            suggested_improvements=[],
            warnings=[],
            confidence_score=0.5,
            supporting_metrics={},
        )


def _make_service(candidate: ResearchCandidate, constraints=None):
    from src.research_pipeline.research_execution_service import ResearchExecutionService

    backtest_runner = _RecordingBacktestRunner()
    service = ResearchExecutionService(
        pipeline_runner=_FixedPipelineRunner(candidate),
        backtest_runner=backtest_runner,
        score_provider=_NullScoreProvider(),
        analysis_provider=_NullAnalysisProvider(),
        campaign_constraints=constraints,
    )
    return service, backtest_runner


class TestExecutionServiceIntegration:
    def _run(self, candidate, constraints=None):
        from src.llm.contracts import StrategyGenerationInput
        service, backtest_runner = _make_service(candidate, constraints)
        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
        result = service.execute(inp)
        return result, backtest_runner

    def test_valid_candidate_with_no_constraints_reaches_backtest(self):
        c = _make_candidate()
        result, bt = self._run(c, constraints=None)
        assert bt.call_count == 1

    def test_valid_candidate_passes_constraints_reaches_backtest(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.10)
        constraints = CampaignConstraints(max_position_pct=0.20, max_momentum_factors=1)
        result, bt = self._run(c, constraints=constraints)
        # Backtest was invoked — the constraint gate was passed
        assert bt.call_count == 1

    def test_max_position_pct_violation_blocks_backtest(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.60)
        constraints = CampaignConstraints(max_position_pct=0.20)
        result, bt = self._run(c, constraints=constraints)
        assert bt.call_count == 0

    def test_max_position_pct_violation_makes_result_invalid(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.60)
        constraints = CampaignConstraints(max_position_pct=0.20)
        result, _ = self._run(c, constraints=constraints)
        assert not result.valid

    def test_max_position_pct_violation_records_clear_reason(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.60)
        constraints = CampaignConstraints(max_position_pct=0.20)
        result, _ = self._run(c, constraints=constraints)
        assert any("max_position_pct" in e for e in result.errors)

    def test_dual_momentum_violation_blocks_backtest(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _dual_momentum_candidate()
        constraints = CampaignConstraints(max_momentum_factors=1)
        result, bt = self._run(c, constraints=constraints)
        assert bt.call_count == 0
        assert not result.valid

    def test_dual_momentum_violation_records_factor_names(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _dual_momentum_candidate()
        constraints = CampaignConstraints(max_momentum_factors=1)
        result, _ = self._run(c, constraints=constraints)
        combined = " ".join(result.errors)
        assert "return-252" in combined or "return-126" in combined

    def test_shorting_violation_blocks_backtest(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(allow_shorting=True)
        constraints = CampaignConstraints(require_no_shorting=True)
        result, bt = self._run(c, constraints=constraints)
        assert bt.call_count == 0
        assert not result.valid

    def test_valid_candidate_with_all_constraints_passes(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.10)
        constraints = CampaignConstraints(
            max_position_pct=0.20,
            require_long_only=True,
            require_no_shorting=True,
            require_no_margin=True,
            max_momentum_factors=1,
        )
        _, bt = self._run(c, constraints=constraints)
        # Constraint gate passed — backtest was called
        assert bt.call_count == 1

    def test_violation_result_has_no_execution_result(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        c = _make_candidate(max_position_pct=0.60)
        constraints = CampaignConstraints(max_position_pct=0.20)
        result, _ = self._run(c, constraints=constraints)
        assert result.execution_result is None

    def test_no_constraints_does_not_call_validate(self):
        """When campaign_constraints is None, no constraint check occurs."""
        c = _make_candidate(max_position_pct=1.0, allow_shorting=True, allow_margin=True)
        result, bt = self._run(c, constraints=None)
        # Backtest is called — no constraint gate
        assert bt.call_count == 1


# ===========================================================================
# Section C: CampaignConstraints dataclass
# ===========================================================================


class TestCampaignConstraintsDataclass:
    def test_defaults_are_permissive(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        cc = CampaignConstraints()
        assert cc.max_position_pct is None
        assert cc.require_long_only is False
        assert cc.require_no_shorting is False
        assert cc.require_no_margin is False
        assert cc.max_momentum_factors is None

    def test_campaign_constraints_is_frozen(self):
        from src.research_pipeline.campaign_constraints import CampaignConstraints
        cc = CampaignConstraints(max_position_pct=0.20)
        with pytest.raises((AttributeError, TypeError)):
            cc.max_position_pct = 0.50  # type: ignore[misc]

    def test_exported_from_research_pipeline_package(self):
        from src.research_pipeline import CampaignConstraints, validate_candidate
        assert CampaignConstraints is not None
        assert validate_candidate is not None

    def test_module_level_validate_candidate_importable(self):
        from src.research_pipeline.campaign_constraints import validate_candidate
        assert callable(validate_candidate)
