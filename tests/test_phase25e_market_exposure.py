"""Phase 25E — Stop repeated low-exposure / no-trade strategy generation.

Tests:
  A. Prompt guidance — anti-avoidance constraints appear in iteration prompts.
  B. Failure lessons — low-trade and no-trade lessons emit market-avoidance lesson text.
  C. Lesson extraction — market-avoidance patterns are surfaced in extracted lessons.
"""

from __future__ import annotations

from src.research_pipeline.campaign_prompt_angles import (
    AVOID_MARKET_ENTIRELY,
    IterationLesson,
    _DIVERSITY_CONSTRAINTS,
    build_failure_lessons_section,
    build_iteration_prompt,
    extract_iteration_lesson,
)

# The exact sentinel text added in Phase 25E.
AVOID_MARKET_TEXT = AVOID_MARKET_ENTIRELY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_lesson(
    iteration: int = 1,
    trade_count: int | None = None,
    sharpe: float | None = -0.5,
    cagr_pct: float | None = 1.0,
    failure_reasons: list[str] | None = None,
    weaknesses: list[str] | None = None,
    strategy_name: str = "test-strategy",
) -> IterationLesson:
    return IterationLesson(
        iteration=iteration,
        strategy_name=strategy_name,
        overall_assessment="underperformed",
        sharpe=sharpe,
        cagr_pct=cagr_pct,
        trade_count=trade_count,
        max_drawdown_pct=10.0,
        failure_reasons=failure_reasons or [],
        weaknesses=weaknesses or [],
    )


def _make_execution_result(
    total_trades: int = 0,
    sharpe: float = -0.5,
    cagr_pct: float = 1.0,
    failure_reasons: list[str] | None = None,
    errors: list[str] | None = None,
):
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
    from src.scoring.score_engine import ScoringResult

    inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
    pipeline_result = ResearchPipelineResult(
        hypothesis=None, research_candidate=None, strategy_spec=None
    )
    pipeline_run = ResearchPipelineRun.create(input=inp, result=pipeline_result)

    bt = BacktestExecutionResult(
        engine_name="simulated",
        strategy_name="test",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": sharpe,
            "cagr_pct": cagr_pct,
            "total_trades": total_trades,
            "max_drawdown_pct": 10.0,
        },
    )
    sr = ScoringResult(
        score=20.0,
        passed=False,
        metric_scores={},
        failure_reasons=failure_reasons or [],
        warnings=[],
        strategy_return_pct=cagr_pct,
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt,
        score_result=sr,
        analysis_report=None,
        errors=errors or [],
    )


# ---------------------------------------------------------------------------
# Section A: Prompt anti-avoidance guidance
# ---------------------------------------------------------------------------


class TestPromptAntiAvoidanceGuidance:
    """Constraints in _DIVERSITY_CONSTRAINTS and iteration prompts discourage market-avoidance."""

    def test_diversity_constraints_warns_against_restrictive_entry_threshold(self):
        text = _DIVERSITY_CONSTRAINTS.lower()
        assert "entry_threshold" in text

    def test_diversity_constraints_warns_against_excessive_cash(self):
        text = _DIVERSITY_CONSTRAINTS.lower()
        assert "allow_cash" in text or "cash" in text

    def test_diversity_constraints_discourages_inverse_vol_timing(self):
        # Warn against direction=negative historical_volatility as primary signal.
        text = _DIVERSITY_CONSTRAINTS.lower()
        assert "direction=negative" in text or ("negative" in text and "volatility" in text)

    def test_iteration_prompt_inherits_anti_avoidance_guidance(self):
        # build_iteration_prompt wraps _DIVERSITY_CONSTRAINTS — all guidance flows through.
        prompt = build_iteration_prompt("test", 0)
        assert "entry_threshold" in prompt.lower()

    def test_iteration_prompt_still_requires_minimum_trades(self):
        # Pre-existing "10 trades" constraint must survive Phase 25E edits.
        prompt = build_iteration_prompt("test", 0)
        assert "10 trades" in prompt


# ---------------------------------------------------------------------------
# Section B: Failure lessons emit "Do not solve drawdown by avoiding the market"
# ---------------------------------------------------------------------------


class TestNoTradeLessonEmitsAvoidanceLesson:
    """build_failure_lessons_section emits AVOID_MARKET_TEXT for < 10 trades."""

    def test_zero_trades_lesson_contains_avoid_market_text(self):
        lesson = _make_lesson(trade_count=0)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT in section

    def test_one_trade_lesson_contains_avoid_market_text(self):
        lesson = _make_lesson(trade_count=1)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT in section

    def test_five_trades_lesson_contains_avoid_market_text(self):
        lesson = _make_lesson(trade_count=5)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT in section

    def test_nine_trades_lesson_contains_avoid_market_text(self):
        lesson = _make_lesson(trade_count=9)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT in section

    def test_ten_trades_does_not_trigger_avoid_market_text(self):
        lesson = _make_lesson(trade_count=10)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT not in section

    def test_twenty_trades_does_not_trigger_avoid_market_text(self):
        lesson = _make_lesson(trade_count=20)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT not in section

    def test_none_trade_count_does_not_trigger_avoid_market_text(self):
        # Unknown trade count: do not assume market avoidance.
        lesson = _make_lesson(trade_count=None)
        section = build_failure_lessons_section([lesson])
        assert AVOID_MARKET_TEXT not in section

    def test_zero_trades_still_includes_existing_threshold_warning(self):
        lesson = _make_lesson(trade_count=0)
        section = build_failure_lessons_section([lesson])
        assert "too restrictive" in section.lower() or "thresholds" in section.lower()

    def test_avoid_market_text_present_in_multi_lesson_section_with_mixed_trades(self):
        lessons = [
            _make_lesson(iteration=1, trade_count=0),
            _make_lesson(iteration=2, trade_count=20),
            _make_lesson(iteration=3, trade_count=3),
        ]
        section = build_failure_lessons_section(lessons)
        assert AVOID_MARKET_TEXT in section

    def test_avoid_market_text_absent_when_all_lessons_have_high_trade_count(self):
        lessons = [
            _make_lesson(iteration=1, trade_count=20),
            _make_lesson(iteration=2, trade_count=30),
        ]
        section = build_failure_lessons_section(lessons)
        assert AVOID_MARKET_TEXT not in section

    def test_empty_lessons_returns_empty_string(self):
        assert build_failure_lessons_section([]) == ""

    def test_avoid_market_text_appears_after_iteration_header(self):
        lesson = _make_lesson(iteration=1, trade_count=0, strategy_name="low-exposure")
        section = build_failure_lessons_section([lesson])
        iter_pos = section.index("Iteration 1")
        avoid_pos = section.index(AVOID_MARKET_TEXT)
        assert avoid_pos > iter_pos

    def test_avoid_market_text_appears_once_per_low_trade_lesson(self):
        # Two low-trade lessons → text appears twice in the section.
        lessons = [
            _make_lesson(iteration=1, trade_count=0),
            _make_lesson(iteration=2, trade_count=2),
        ]
        section = build_failure_lessons_section(lessons)
        assert section.count(AVOID_MARKET_TEXT) >= 2

    def test_critical_reminder_still_appended_after_lessons(self):
        lesson = _make_lesson(trade_count=0)
        section = build_failure_lessons_section([lesson])
        assert "CRITICAL REMINDER" in section


# ---------------------------------------------------------------------------
# Section C: Lesson extraction surfaces market-avoidance for low trade counts
# ---------------------------------------------------------------------------


class TestLessonExtractionLowTrades:
    """extract_iteration_lesson adds market-avoidance content when trade count is very low."""

    def test_zero_trades_lesson_is_not_none(self):
        result = _make_execution_result(total_trades=0)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None

    def test_zero_trades_lesson_trade_count_is_captured(self):
        result = _make_execution_result(total_trades=0)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert lesson.trade_count == 0

    def test_zero_trades_lesson_has_market_avoidance_content(self):
        result = _make_execution_result(total_trades=0)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        combined = " ".join(lesson.failure_reasons + lesson.weaknesses).lower()
        assert "market" in combined or "trade" in combined or "exposure" in combined

    def test_two_trades_lesson_has_market_avoidance_content(self):
        result = _make_execution_result(total_trades=2)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        combined = " ".join(lesson.failure_reasons + lesson.weaknesses).lower()
        assert "market" in combined or "trade" in combined or "exposure" in combined

    def test_ten_trades_no_synthesized_avoidance_content(self):
        result = _make_execution_result(total_trades=50, sharpe=0.5, cagr_pct=10.0)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        # Synthesized market-avoidance text should NOT appear for healthy trade counts.
        combined = " ".join(lesson.weaknesses).lower()
        assert "market-avoidance" not in combined and "allow_cash" not in combined

    def test_zero_trades_lesson_iteration_is_one_based(self):
        result = _make_execution_result(total_trades=0)
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert lesson.iteration == 1

    def test_low_trades_lesson_with_score_failures_preserves_existing_failures(self):
        result = _make_execution_result(
            total_trades=1,
            failure_reasons=["sharpe below minimum: got -0.5, need 0.3"],
        )
        lesson = extract_iteration_lesson(result, 0)
        assert lesson is not None
        assert any("sharpe" in r.lower() for r in lesson.failure_reasons)

    def test_zero_trades_research_angle_stored_when_provided(self):
        result = _make_execution_result(total_trades=0)
        lesson = extract_iteration_lesson(result, 0, angle_name="low-drawdown-trend")
        assert lesson is not None
        assert lesson.research_angle == "low-drawdown-trend"
