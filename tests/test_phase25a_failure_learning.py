"""Phase 25A — Closed-loop failure learning in research campaigns.

Tests that:
  A. extract_iteration_lesson() correctly pulls metrics, failure reasons,
     weaknesses, and suggestions from a ResearchExecutionResult.
  B. Special cases: no-trade result, pipeline-only failure, clean result.
  C. build_failure_lessons_section() formats lessons correctly.
  D. build_iteration_prompt_with_lessons() injects lessons into the prompt.
  E. First iteration has no prior lessons.
  F. ResearchCampaignRunner accumulates lessons across iterations.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.research_pipeline.campaign_prompt_angles import (
    IterationLesson,
    build_failure_lessons_section,
    build_iteration_prompt_with_lessons,
    build_iteration_prompt_with_knowledge,
    extract_iteration_lesson,
)
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_STANDARD_METRICS = {
    "sharpe_ratio": -0.204,
    "cagr_pct": 1.2,
    "total_trades": 15,
    "max_drawdown_pct": 18.5,
}

_NO_TRADE_METRICS = {
    "sharpe_ratio": 0.0,
    "cagr_pct": 0.0,
    "total_trades": 0,
    "max_drawdown_pct": 0.0,
}


def _make_analysis_report(
    weaknesses: list[str] | None = None,
    suggestions: list[str] | None = None,
    assessment: str = "weak",
) -> AnalysisReport:
    return AnalysisReport(
        strategy_name="test-strategy",
        executive_summary="Test strategy.",
        overall_assessment=assessment,
        strengths=[],
        weaknesses=weaknesses or [],
        risk_assessment="Low risk.",
        benchmark_assessment="Underperformed.",
        suggested_improvements=suggestions or [],
        warnings=[],
        confidence_score=0.5,
        supporting_metrics={},
    )


def _make_scoring_result(
    failure_reasons: list[str] | None = None,
    passed: bool = False,
    score: float = 10.0,
) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=failure_reasons or [],
        warnings=[],
        metric_scores={},
        strategy_return_pct=None,
        benchmark_symbol=None,
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )


def _make_backtest_result(metrics: dict[str, float]) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy",
        status=BacktestStatus.COMPLETED,
        metrics=metrics,
    )


def _make_pipeline_run(
    candidate_name: str | None = "test-strategy-v1",
    errors: list[str] | None = None,
) -> ResearchPipelineRun:
    from src.llm.contracts import StrategyGenerationInput

    if candidate_name is not None:
        from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
        from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionModel, ExecutionStyle
        from src.portfolio.model import (
            PortfolioConstraints,
            PortfolioModel,
            PortfolioSelectionMethod,
            PortfolioWeightingMethod,
        )
        from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
        from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

        candidate = ResearchCandidate(
            id=str(uuid.uuid4()),
            name=candidate_name,
            description="Test candidate.",
            hypothesis=ResearchHypothesis(
                title="Test",
                statement="Momentum works.",
                rationale="Evidence.",
                expected_edge="Trend premium.",
                risks=[],
            ),
            alpha_model=AlphaModel(
                name="alpha",
                description="Test.",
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
            portfolio_model=PortfolioModel(
                name="equal-weight",
                description="Test.",
                selection_method=PortfolioSelectionMethod.TOP_N,
                selection_value=1.0,
                weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
                constraints=PortfolioConstraints(
                    max_positions=1,
                    max_position_pct=0.20,
                    min_position_pct=0.01,
                    allow_cash=True,
                    long_only=True,
                ),
                rebalance_frequency="monthly",
            ),
            risk_model=RiskModel(
                name="basic-risk",
                description="Test.",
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
                description="Test.",
                style=ExecutionStyle.MARKET_CLOSE,
                frequency="daily",
                cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
                allow_partial_fills=True,
                minimum_holding_days=1,
            ),
            universe_model=None,
        )
        pipeline_result = ResearchPipelineResult(
            hypothesis=None,
            research_candidate=candidate,
            strategy_spec=None,
            errors=list(errors or []),
        )
    else:
        pipeline_result = ResearchPipelineResult(
            hypothesis=None,
            research_candidate=None,
            strategy_spec=None,
            errors=list(errors or []),
        )

    inp = StrategyGenerationInput(hypothesis="test hypothesis", universe=["SPY"])
    return ResearchPipelineRun.create(input=inp, result=pipeline_result)


def _make_result(
    metrics: dict[str, float] | None = None,
    failure_reasons: list[str] | None = None,
    weaknesses: list[str] | None = None,
    suggestions: list[str] | None = None,
    assessment: str = "weak",
    errors: list[str] | None = None,
    candidate_name: str | None = "test-strategy-v1",
    score_passed: bool = False,
) -> ResearchExecutionResult:
    """Build a complete ResearchExecutionResult for testing."""
    pipeline_run = _make_pipeline_run(candidate_name=candidate_name, errors=errors)
    bt_result = _make_backtest_result(metrics) if metrics is not None else None
    score_result = (
        _make_scoring_result(failure_reasons=failure_reasons, passed=score_passed)
        if metrics is not None
        else None
    )
    analysis = (
        _make_analysis_report(
            weaknesses=weaknesses, suggestions=suggestions, assessment=assessment
        )
        if metrics is not None
        else None
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt_result,
        score_result=score_result,
        analysis_report=analysis,
        errors=list(errors or []),
    )


# ---------------------------------------------------------------------------
# Section A: extract_iteration_lesson — standard failure
# ---------------------------------------------------------------------------

class TestExtractIterationLesson:
    def test_returns_lesson_for_completed_backtest(self):
        result = _make_result(
            metrics=_STANDARD_METRICS,
            failure_reasons=["Sharpe ratio below threshold (0.50): -0.204"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None

    def test_iteration_number_is_1_based(self):
        result = _make_result(metrics=_STANDARD_METRICS)
        assert extract_iteration_lesson(result, 0).iteration == 1
        assert extract_iteration_lesson(result, 4).iteration == 5

    def test_extracts_sharpe(self):
        result = _make_result(metrics=_STANDARD_METRICS)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.sharpe == pytest.approx(-0.204)

    def test_extracts_cagr(self):
        result = _make_result(metrics=_STANDARD_METRICS)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.cagr_pct == pytest.approx(1.2)

    def test_extracts_trade_count(self):
        result = _make_result(metrics=_STANDARD_METRICS)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.trade_count == 15

    def test_extracts_drawdown(self):
        result = _make_result(metrics=_STANDARD_METRICS)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.max_drawdown_pct == pytest.approx(18.5)

    def test_extracts_failure_reasons_from_score_result(self):
        reason = "Sharpe ratio below threshold (0.50): -0.204"
        result = _make_result(
            metrics=_STANDARD_METRICS,
            failure_reasons=[reason],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert reason in lesson.failure_reasons

    def test_extracts_weaknesses(self):
        result = _make_result(
            metrics=_STANDARD_METRICS,
            weaknesses=["Low CAGR for a momentum strategy"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert "Low CAGR for a momentum strategy" in lesson.weaknesses

    def test_extracts_suggestions(self):
        result = _make_result(
            metrics=_STANDARD_METRICS,
            suggestions=["Try a shorter lookback period"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert "Try a shorter lookback period" in lesson.suggested_improvements

    def test_extracts_overall_assessment(self):
        result = _make_result(metrics=_STANDARD_METRICS, assessment="weak")
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.overall_assessment == "weak"

    def test_extracts_strategy_name_from_candidate(self):
        result = _make_result(metrics=_STANDARD_METRICS, candidate_name="my-momentum-v2")
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.strategy_name == "my-momentum-v2"

    def test_strategy_name_unknown_when_no_candidate(self):
        result = _make_result(
            metrics=None,
            errors=["pipeline failed"],
            candidate_name=None,
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert lesson.strategy_name == "unknown"


# ---------------------------------------------------------------------------
# Section B: Special cases
# ---------------------------------------------------------------------------

class TestExtractSpecialCases:
    def test_no_trade_result_has_trade_count_zero(self):
        result = _make_result(
            metrics=_NO_TRADE_METRICS,
            failure_reasons=["Zero trades executed"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert lesson.trade_count == 0

    def test_no_trade_result_preserves_failure_reason(self):
        result = _make_result(
            metrics=_NO_TRADE_METRICS,
            failure_reasons=["Zero trades executed"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert "Zero trades executed" in lesson.failure_reasons

    def test_pipeline_failure_uses_errors_as_failure_reasons(self):
        result = _make_result(
            metrics=None,
            errors=["portfolio model: selection_value must be > 0, got 0.0"],
            candidate_name=None,
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert any("selection_value" in r for r in lesson.failure_reasons)

    def test_pipeline_failure_has_no_metrics(self):
        result = _make_result(
            metrics=None,
            errors=["pipeline failed"],
            candidate_name=None,
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson.sharpe is None
        assert lesson.cagr_pct is None
        assert lesson.trade_count is None

    def test_returns_none_for_empty_sentinel(self):
        # Sentinel with no errors and no metrics → nothing actionable.
        result = _make_result(
            metrics=None,
            errors=[],
            candidate_name=None,
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is None

    def test_valid_passing_result_still_extracts_lesson(self):
        result = _make_result(
            metrics={"sharpe_ratio": 1.2, "cagr_pct": 8.0, "total_trades": 25, "max_drawdown_pct": 10.0},
            failure_reasons=[],
            assessment="strong",
            score_passed=True,
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert lesson.sharpe == pytest.approx(1.2)

    def test_errors_capped_at_three_for_pipeline_failures(self):
        errors = [f"error {i}" for i in range(10)]
        result = _make_result(metrics=None, errors=errors, candidate_name=None)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert len(lesson.failure_reasons) <= 3


# ---------------------------------------------------------------------------
# Section C: build_failure_lessons_section
# ---------------------------------------------------------------------------

class TestBuildFailureLessonsSection:
    def _make_lesson(
        self,
        iteration: int = 1,
        name: str = "momentum-v1",
        sharpe: float = -0.2,
        cagr_pct: float = 1.0,
        trade_count: int = 10,
        drawdown: float = 15.0,
        failure_reasons: list[str] | None = None,
        weaknesses: list[str] | None = None,
        suggestions: list[str] | None = None,
    ) -> IterationLesson:
        return IterationLesson(
            iteration=iteration,
            strategy_name=name,
            overall_assessment="weak",
            sharpe=sharpe,
            cagr_pct=cagr_pct,
            trade_count=trade_count,
            max_drawdown_pct=drawdown,
            failure_reasons=failure_reasons or ["Sharpe below threshold"],
            weaknesses=weaknesses or ["Low CAGR"],
            suggested_improvements=suggestions or ["Try shorter lookback"],
        )

    def test_empty_lessons_returns_empty_string(self):
        assert build_failure_lessons_section([]) == ""

    def test_section_has_hard_constraints_header(self):
        lesson = self._make_lesson()
        text = build_failure_lessons_section([lesson])
        assert "Prior Iteration Results" in text

    def test_section_includes_iteration_number(self):
        lesson = self._make_lesson(iteration=3)
        text = build_failure_lessons_section([lesson])
        assert "Iteration 3" in text

    def test_section_includes_strategy_name(self):
        lesson = self._make_lesson(name="trend-rsi-v2")
        text = build_failure_lessons_section([lesson])
        assert "trend-rsi-v2" in text

    def test_section_includes_sharpe(self):
        lesson = self._make_lesson(sharpe=-0.204)
        text = build_failure_lessons_section([lesson])
        assert "-0.204" in text

    def test_section_includes_cagr(self):
        lesson = self._make_lesson(cagr_pct=1.2)
        text = build_failure_lessons_section([lesson])
        assert "CAGR=1.2%" in text

    def test_section_includes_trade_count(self):
        lesson = self._make_lesson(trade_count=8)
        text = build_failure_lessons_section([lesson])
        assert "Trades=8" in text

    def test_section_includes_failure_reasons(self):
        lesson = self._make_lesson(failure_reasons=["Sharpe ratio below threshold (0.50): -0.204"])
        text = build_failure_lessons_section([lesson])
        assert "Sharpe ratio below threshold" in text

    def test_section_includes_weaknesses(self):
        lesson = self._make_lesson(weaknesses=["Overconservative entry filter"])
        text = build_failure_lessons_section([lesson])
        assert "Overconservative entry filter" in text

    def test_section_includes_suggestions(self):
        lesson = self._make_lesson(suggestions=["Use a shorter momentum lookback"])
        text = build_failure_lessons_section([lesson])
        assert "Use a shorter momentum lookback" in text

    def test_zero_trade_lesson_has_explicit_warning(self):
        lesson = IterationLesson(
            iteration=1,
            strategy_name="no-trade-v1",
            overall_assessment="weak",
            sharpe=0.0,
            cagr_pct=0.0,
            trade_count=0,
            max_drawdown_pct=0.0,
            failure_reasons=["Zero trades executed"],
        )
        text = build_failure_lessons_section([lesson])
        text_lower = text.lower()
        assert "zero trades" in text_lower or "zero trade" in text_lower

    def test_multiple_lessons_all_appear(self):
        lessons = [
            self._make_lesson(iteration=1, name="strat-v1", sharpe=-0.2),
            self._make_lesson(iteration=2, name="strat-v2", sharpe=-0.05),
        ]
        text = build_failure_lessons_section(lessons)
        assert "Iteration 1" in text
        assert "Iteration 2" in text
        assert "strat-v1" in text
        assert "strat-v2" in text

    def test_max_lessons_cap_shows_most_recent(self):
        lessons = [
            self._make_lesson(iteration=i + 1, name=f"strat-v{i + 1}")
            for i in range(6)
        ]
        text = build_failure_lessons_section(lessons, max_lessons=3)
        # Should show iterations 4, 5, 6 (most recent), not 1, 2, 3
        assert "strat-v4" in text or "strat-v5" in text or "strat-v6" in text
        assert "strat-v1" not in text

    def test_lesson_with_no_metrics_still_shows_failure_reasons(self):
        lesson = IterationLesson(
            iteration=1,
            strategy_name="pipeline-fail",
            overall_assessment="unknown",
            sharpe=None,
            cagr_pct=None,
            trade_count=None,
            max_drawdown_pct=None,
            failure_reasons=["portfolio model: selection_value must be > 0"],
        )
        text = build_failure_lessons_section([lesson])
        assert "selection_value" in text


# ---------------------------------------------------------------------------
# Section D: build_iteration_prompt_with_lessons
# ---------------------------------------------------------------------------

class TestBuildIterationPromptWithLessons:
    def _make_lesson(self, iteration: int = 1, sharpe: float = -0.2) -> IterationLesson:
        return IterationLesson(
            iteration=iteration,
            strategy_name=f"strat-v{iteration}",
            overall_assessment="weak",
            sharpe=sharpe,
            cagr_pct=1.0,
            trade_count=10,
            max_drawdown_pct=15.0,
            failure_reasons=["Sharpe below threshold"],
            weaknesses=["Low CAGR"],
            suggested_improvements=["Try different lookback"],
        )

    def test_no_lessons_equals_knowledge_only_output(self):
        prompt = build_iteration_prompt_with_lessons(
            "find a momentum strategy", 0, [], []
        )
        expected = build_iteration_prompt_with_knowledge("find a momentum strategy", 0, [])
        assert prompt == expected

    def test_with_lessons_contains_lessons_section(self):
        lessons = [self._make_lesson(1, sharpe=-0.204)]
        prompt = build_iteration_prompt_with_lessons("find a strategy", 1, [], lessons)
        assert "Prior Iteration Results" in prompt

    def test_iteration_2_prompt_includes_iteration_1_lesson(self):
        """Core requirement: iteration 2 sees iteration 1 failure info."""
        lesson_1 = self._make_lesson(iteration=1, sharpe=-0.204)
        prompt = build_iteration_prompt_with_lessons(
            "find a high-Sharpe strategy", 1, [], [lesson_1]
        )
        assert "Iteration 1" in prompt
        assert "-0.204" in prompt or "Sharpe" in prompt

    def test_lessons_appear_after_angle_guidance(self):
        lessons = [self._make_lesson(1)]
        prompt = build_iteration_prompt_with_lessons("test", 0, [], lessons)
        angle_idx = prompt.find("Research angle")
        lessons_idx = prompt.find("Prior Iteration Results")
        assert angle_idx != -1
        assert lessons_idx != -1
        assert angle_idx < lessons_idx

    def test_first_iteration_has_no_lessons_section(self):
        prompt = build_iteration_prompt_with_lessons("test", 0, [], [])
        assert "Prior Iteration Results" not in prompt

    def test_knowledge_entries_and_lessons_both_appear(self):
        # Fake knowledge entry with minimal required attributes.
        entry = MagicMock()
        entry.id = "ke-001"
        entry.title = "Momentum finding"
        entry.summary = "Momentum works in trend markets."
        entry.confidence = 0.8
        entry.tags = ["momentum"]

        lessons = [self._make_lesson(1)]
        prompt = build_iteration_prompt_with_lessons("test", 1, [entry], lessons)
        assert "Momentum finding" in prompt
        assert "Prior Iteration Results" in prompt

    def test_low_sharpe_result_produces_useful_lesson_text(self):
        """Requirement: low Sharpe/CAGR results produce useful lesson text."""
        result = _make_result(
            metrics={"sharpe_ratio": -0.2, "cagr_pct": 0.5, "total_trades": 5, "max_drawdown_pct": 20.0},
            failure_reasons=["Sharpe ratio below threshold (0.50): -0.200"],
            weaknesses=["Negative alpha; no consistent edge"],
            suggestions=["Increase lookback; add RSI filter"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        text = build_failure_lessons_section([lesson])
        assert "Sharpe" in text
        assert "Negative alpha" in text or "alpha" in text.lower() or "edge" in text.lower()

    def test_no_trade_result_produces_explicit_warning_in_prompt(self):
        """Requirement: no-trade result produces a no-trade warning lesson."""
        result = _make_result(
            metrics=_NO_TRADE_METRICS,
            failure_reasons=["Zero trades executed"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        text = build_failure_lessons_section([lesson])
        assert "zero" in text.lower() and "trade" in text.lower()


# ---------------------------------------------------------------------------
# Section E: ResearchCampaignRunner integration
# ---------------------------------------------------------------------------

class TestCampaignRunnerLessonAccumulation:
    """Verify the runner passes lessons forward without hitting LLM or disk."""

    def _make_runner_with_mock_demo(self, side_effects: list):
        """Return a ResearchCampaignRunner whose demo_runner returns side_effects in order."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effects
        return ResearchCampaignRunner(
            demo_runner=demo_runner,
            universe=["SPY", "QQQ"],
            top_k=3,
        )

    def _completed_result(self, sharpe: float = -0.2, trade_count: int = 10) -> ResearchExecutionResult:
        return _make_result(
            metrics={
                "sharpe_ratio": sharpe,
                "cagr_pct": 2.0,
                "total_trades": trade_count,
                "max_drawdown_pct": 15.0,
            },
            failure_reasons=["Sharpe below threshold"],
        )

    def _invalid_result(self) -> ResearchExecutionResult:
        return _make_result(
            metrics=None,
            errors=["selection_value must be > 0, got 0.0"],
            candidate_name=None,
        )

    def test_first_iteration_prompt_has_no_lessons(self):
        """Iteration 0 must not contain the lessons block."""
        captured_prompts: list[str] = []

        def side_effect(prompt, universe, **kwargs):
            captured_prompts.append(prompt)
            return self._completed_result()

        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effect

        runner = ResearchCampaignRunner(
            demo_runner=demo_runner, universe=["SPY"], top_k=1
        )
        runner.run_campaign("find a strategy", iterations=1)

        assert len(captured_prompts) == 1
        assert "Prior Iteration Results" not in captured_prompts[0]

    def test_second_iteration_prompt_includes_first_lesson(self):
        """Iteration 1 prompt must contain failure info from iteration 0."""
        captured_prompts: list[str] = []

        def side_effect(prompt, universe, **kwargs):
            captured_prompts.append(prompt)
            return self._completed_result(sharpe=-0.204)

        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effect

        runner = ResearchCampaignRunner(
            demo_runner=demo_runner, universe=["SPY"], top_k=1
        )
        runner.run_campaign("find a strategy", iterations=2)

        assert len(captured_prompts) == 2
        # Second iteration prompt must mention the prior lesson
        assert "Prior Iteration Results" in captured_prompts[1]

    def test_invalid_result_lesson_appears_in_next_prompt(self):
        """Pipeline failure in iteration 0 still feeds a lesson to iteration 1."""
        captured_prompts: list[str] = []

        def side_effect(prompt, universe, **kwargs):
            captured_prompts.append(prompt)
            if len(captured_prompts) == 1:
                return self._invalid_result()
            return self._completed_result()

        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effect

        runner = ResearchCampaignRunner(
            demo_runner=demo_runner, universe=["SPY"], top_k=1
        )
        runner.run_campaign("find a strategy", iterations=2)

        assert "Prior Iteration Results" in captured_prompts[1]

    def test_prior_lessons_count_in_metadata(self):
        """iteration_metadata includes 'prior_lessons_count'."""
        captured_metadata: list[dict] = []

        def side_effect(prompt, universe, metadata=None, **kwargs):
            captured_metadata.append(dict(metadata or {}))
            return self._completed_result()

        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effect

        runner = ResearchCampaignRunner(
            demo_runner=demo_runner, universe=["SPY"], top_k=1
        )
        runner.run_campaign("find a strategy", iterations=3)

        assert captured_metadata[0]["prior_lessons_count"] == 0
        assert captured_metadata[1]["prior_lessons_count"] == 1
        assert captured_metadata[2]["prior_lessons_count"] == 2

    def test_exception_in_iteration_still_produces_lesson(self):
        """An exception in iteration 0 still generates a lesson for iteration 1."""
        captured_prompts: list[str] = []

        def side_effect(prompt, universe, **kwargs):
            captured_prompts.append(prompt)
            if len(captured_prompts) == 1:
                raise RuntimeError("LEAN workspace not found")
            return self._completed_result()

        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
        demo_runner = MagicMock()
        demo_runner.run.side_effect = side_effect

        runner = ResearchCampaignRunner(
            demo_runner=demo_runner, universe=["SPY"], top_k=1
        )
        runner.run_campaign("find a strategy", iterations=2)

        # Exception sentinel → lesson extracted → appears in next prompt
        assert "Prior Iteration Results" in captured_prompts[1]
