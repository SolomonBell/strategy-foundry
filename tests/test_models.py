"""Tests for src/core models and enums.

Coverage:
- Each model instantiates correctly with required fields
- Invalid field values raise ValueError from __post_init__
- to_dict() produces a JSON-serializable dict
- A complete Experiment correctly links all pipeline objects by ID
"""

import json
from datetime import date, datetime

import pytest

from src.core import (
    BacktestResult,
    ConfidenceLevel,
    DataFrequency,
    Experiment,
    ExperimentStatus,
    GeneratedStrategy,
    GenerationMethod,
    Hypothesis,
    HypothesisStatus,
    LearningMemory,
    MemoryType,
    OverfittingRisk,
    ResearchNote,
    Scorecard,
    SignalDefinition,
    SourceType,
    StrategySpec,
    ValidationStatus,
)


# ---------------------------------------------------------------------------
# Fixtures — minimal valid instances of each model
# ---------------------------------------------------------------------------


@pytest.fixture
def research_note() -> ResearchNote:
    return ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="Jegadeesh & Titman (1993)",
        title="Returns to Buying Winners and Selling Losers",
        summary="Documents that strategies buying past winners and selling past losers earn significant abnormal returns.",
        key_hypotheses=["12-month momentum predicts 1-month forward returns"],
        signals=["12-month trailing total return"],
        asset_class="US equities",
        frequency=DataFrequency.MONTHLY,
        tags=["momentum", "equities"],
    )


@pytest.fixture
def hypothesis() -> Hypothesis:
    return Hypothesis(
        thesis="US equities in the top quintile by 12-month trailing return outperform on a risk-adjusted basis over 1-month holding periods.",
        expected_edge="Price momentum as documented by Jegadeesh & Titman (1993).",
        null_hypothesis="There is no statistically significant Sharpe difference between the top and bottom quintile on an OOS basis.",
        signal_description="12-month trailing total return, computed at each month-end.",
        asset_class="US equities",
        frequency=DataFrequency.MONTHLY,
        confidence_prior=ConfidenceLevel.MEDIUM,
    )


@pytest.fixture
def strategy_spec(hypothesis: Hypothesis) -> StrategySpec:
    return StrategySpec(
        hypothesis_id=hypothesis.id,
        name="momentum-12m-monthly-v1",
        description="Equal-weight top-quintile momentum, rebalanced monthly.",
        universe=["SPY"],
        in_sample_start=date(2000, 1, 1),
        in_sample_end=date(2015, 12, 31),
        out_of_sample_start=date(2016, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="Buy top quintile by 12M return at month end.",
        exit_rules="Rebalance monthly; exit if no longer in top quintile.",
        position_sizing="Equal weight within selected universe.",
        max_position_pct=0.10,
        stop_loss_pct=-0.15,
        benchmark="SPY",
        signals=[SignalDefinition(name="12m_return", description="12-month trailing total return", lookback=252)],
    )


@pytest.fixture
def generated_strategy(strategy_spec: StrategySpec) -> GeneratedStrategy:
    return GeneratedStrategy(
        spec_id=strategy_spec.id,
        code_path="results/experiments/test-id/strategy.py",
        code_hash="sha256:abc123def456",
        generation_method=GenerationMethod.MANUAL,
        validation_status=ValidationStatus.PASSED,
    )


@pytest.fixture
def backtest_result(generated_strategy: GeneratedStrategy, strategy_spec: StrategySpec) -> BacktestResult:
    return BacktestResult(
        strategy_id=generated_strategy.id,
        spec_id=strategy_spec.id,
        data_source="local:data/sample/spy_daily_2010_2023.csv",
        data_hash="sha256:deadbeef",
        date_range_start=date(2016, 1, 1),
        date_range_end=date(2023, 12, 31),
        universe_realized=["SPY"],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=0.001,
        equity_curve_path="results/experiments/test-id/equity_curve.csv",
        trade_log_path="results/experiments/test-id/trade_log.csv",
        total_return=0.85,
        annualized_return=0.088,
        benchmark_return=0.094,
        alpha=-0.006,
        sharpe_ratio=0.92,
        sortino_ratio=1.14,
        calmar_ratio=0.71,
        max_drawdown=-0.22,
        max_drawdown_duration_days=198,
        win_rate=0.54,
        profit_factor=1.31,
        num_trades=96,
    )


@pytest.fixture
def scorecard(backtest_result: BacktestResult) -> Scorecard:
    return Scorecard(
        backtest_result_id=backtest_result.id,
        thresholds_config_path="configs/scoring_thresholds_v1.yaml",
        metric_scores={"sharpe": 0.75, "drawdown": 0.80, "alpha": 0.40},
        aggregate_score=0.65,
        passed=False,
        failure_reasons=["Alpha negative: strategy underperformed benchmark"],
        in_sample_sharpe=1.12,
        out_of_sample_sharpe=0.92,
        oos_degradation_pct=17.9,
        overfitting_risk=OverfittingRisk.LOW,
        regime_results={"bull_2017_2019": 1.10, "bear_2022": 0.45},
    )


@pytest.fixture
def experiment(
    hypothesis: Hypothesis,
    strategy_spec: StrategySpec,
    generated_strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> Experiment:
    return Experiment(
        name="momentum-12m-monthly-v1",
        hypothesis_id=hypothesis.id,
        spec_id=strategy_spec.id,
        strategy_id=generated_strategy.id,
        backtest_result_id=backtest_result.id,
        scorecard_id=scorecard.id,
        status=ExperimentStatus.COMPLETED,
        passed=False,
        failure_reason="Alpha negative",
        human_notes="Benchmark-relative underperformance. Try adding trend filter.",
        next_steps="Re-run with 200-day MA regime filter.",
        tags=["momentum", "phase-1"],
    )


@pytest.fixture
def learning_memory(experiment: Experiment) -> LearningMemory:
    return LearningMemory(
        memory_type=MemoryType.FAILURE_PATTERN,
        summary="Raw 12-month momentum on SPY underperforms on an alpha basis without a trend filter.",
        evidence=f"experiment_id={experiment.id}",
        actionable_suggestion="Add a 200-day moving average regime filter before re-testing momentum.",
        source_experiment_ids=[experiment.id],
        confidence=ConfidenceLevel.MEDIUM,
    )


# ---------------------------------------------------------------------------
# ResearchNote
# ---------------------------------------------------------------------------


def test_research_note_instantiation(research_note: ResearchNote) -> None:
    assert research_note.title == "Returns to Buying Winners and Selling Losers"
    assert research_note.source_type == SourceType.MANUAL
    assert research_note.frequency == DataFrequency.MONTHLY
    assert len(research_note.id) == 36  # UUID format
    assert isinstance(research_note.created_at, datetime)


def test_research_note_empty_title_raises() -> None:
    with pytest.raises(ValueError, match="title"):
        ResearchNote(
            source_type=SourceType.PDF,
            source_ref="some/path.pdf",
            title="   ",
            summary="Valid summary.",
        )


def test_research_note_empty_summary_raises() -> None:
    with pytest.raises(ValueError, match="summary"):
        ResearchNote(
            source_type=SourceType.PDF,
            source_ref="some/path.pdf",
            title="Valid title",
            summary="",
        )


def test_research_note_empty_source_ref_raises() -> None:
    with pytest.raises(ValueError, match="source_ref"):
        ResearchNote(
            source_type=SourceType.WEB,
            source_ref="  ",
            title="Valid title",
            summary="Valid summary.",
        )


# ---------------------------------------------------------------------------
# Hypothesis
# ---------------------------------------------------------------------------


def test_hypothesis_instantiation(hypothesis: Hypothesis) -> None:
    assert hypothesis.status == HypothesisStatus.DRAFT
    assert hypothesis.confidence_prior == ConfidenceLevel.MEDIUM
    assert hypothesis.parent_experiment_id is None


def test_hypothesis_empty_thesis_raises() -> None:
    with pytest.raises(ValueError, match="thesis"):
        Hypothesis(
            thesis="",
            expected_edge="Some edge.",
            null_hypothesis="Some null.",
            signal_description="Some signal.",
            asset_class="US equities",
        )


def test_hypothesis_empty_null_hypothesis_raises() -> None:
    with pytest.raises(ValueError, match="null_hypothesis"):
        Hypothesis(
            thesis="Valid thesis.",
            expected_edge="Valid edge.",
            null_hypothesis="  ",
            signal_description="Some signal.",
            asset_class="US equities",
        )


def test_hypothesis_empty_asset_class_raises() -> None:
    with pytest.raises(ValueError, match="asset_class"):
        Hypothesis(
            thesis="Valid thesis.",
            expected_edge="Valid edge.",
            null_hypothesis="Valid null.",
            signal_description="Some signal.",
            asset_class="",
        )


# ---------------------------------------------------------------------------
# StrategySpec and SignalDefinition
# ---------------------------------------------------------------------------


def test_signal_definition_instantiation() -> None:
    sig = SignalDefinition(name="rsi_14", description="14-period RSI", lookback=14)
    assert sig.lookback == 14


def test_signal_definition_empty_name_raises() -> None:
    with pytest.raises(ValueError, match="name"):
        SignalDefinition(name="", description="desc", lookback=14)


def test_signal_definition_invalid_lookback_raises() -> None:
    with pytest.raises(ValueError, match="lookback"):
        SignalDefinition(name="rsi", description="desc", lookback=0)


def test_strategy_spec_instantiation(strategy_spec: StrategySpec) -> None:
    assert strategy_spec.version == 1
    assert strategy_spec.benchmark == "SPY"
    assert len(strategy_spec.signals) == 1
    assert strategy_spec.signals[0].name == "12m_return"


def test_strategy_spec_empty_universe_raises(hypothesis: Hypothesis) -> None:
    with pytest.raises(ValueError, match="universe"):
        StrategySpec(
            hypothesis_id=hypothesis.id,
            name="test",
            description="desc",
            universe=[],
            in_sample_start=date(2000, 1, 1),
            in_sample_end=date(2015, 12, 31),
            out_of_sample_start=date(2016, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy",
            exit_rules="sell",
            position_sizing="equal",
            max_position_pct=0.10,
        )


def test_strategy_spec_bad_in_sample_dates_raises(hypothesis: Hypothesis) -> None:
    with pytest.raises(ValueError, match="in_sample_end"):
        StrategySpec(
            hypothesis_id=hypothesis.id,
            name="test",
            description="desc",
            universe=["SPY"],
            in_sample_start=date(2015, 1, 1),
            in_sample_end=date(2010, 1, 1),  # before start
            out_of_sample_start=date(2016, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy",
            exit_rules="sell",
            position_sizing="equal",
            max_position_pct=0.10,
        )


def test_strategy_spec_oos_overlaps_is_raises(hypothesis: Hypothesis) -> None:
    with pytest.raises(ValueError, match="out_of_sample_start"):
        StrategySpec(
            hypothesis_id=hypothesis.id,
            name="test",
            description="desc",
            universe=["SPY"],
            in_sample_start=date(2000, 1, 1),
            in_sample_end=date(2015, 12, 31),
            out_of_sample_start=date(2015, 6, 1),  # overlaps IS
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy",
            exit_rules="sell",
            position_sizing="equal",
            max_position_pct=0.10,
        )


def test_strategy_spec_invalid_position_pct_raises(hypothesis: Hypothesis) -> None:
    with pytest.raises(ValueError, match="max_position_pct"):
        StrategySpec(
            hypothesis_id=hypothesis.id,
            name="test",
            description="desc",
            universe=["SPY"],
            in_sample_start=date(2000, 1, 1),
            in_sample_end=date(2015, 12, 31),
            out_of_sample_start=date(2016, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy",
            exit_rules="sell",
            position_sizing="equal",
            max_position_pct=1.5,  # > 1.0
        )


def test_strategy_spec_positive_stop_loss_raises(hypothesis: Hypothesis) -> None:
    with pytest.raises(ValueError, match="stop_loss_pct"):
        StrategySpec(
            hypothesis_id=hypothesis.id,
            name="test",
            description="desc",
            universe=["SPY"],
            in_sample_start=date(2000, 1, 1),
            in_sample_end=date(2015, 12, 31),
            out_of_sample_start=date(2016, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="buy",
            exit_rules="sell",
            position_sizing="equal",
            max_position_pct=0.10,
            stop_loss_pct=0.05,  # should be negative
        )


# ---------------------------------------------------------------------------
# GeneratedStrategy
# ---------------------------------------------------------------------------


def test_generated_strategy_instantiation(generated_strategy: GeneratedStrategy) -> None:
    assert generated_strategy.generation_method == GenerationMethod.MANUAL
    assert generated_strategy.validation_status == ValidationStatus.PASSED
    assert generated_strategy.model_id is None


def test_generated_strategy_llm_requires_model_id(strategy_spec: StrategySpec) -> None:
    with pytest.raises(ValueError, match="model_id"):
        GeneratedStrategy(
            spec_id=strategy_spec.id,
            code_path="some/path.py",
            code_hash="sha256:abc",
            generation_method=GenerationMethod.LLM,
            model_id=None,  # missing for LLM
        )


def test_generated_strategy_empty_code_path_raises(strategy_spec: StrategySpec) -> None:
    with pytest.raises(ValueError, match="code_path"):
        GeneratedStrategy(
            spec_id=strategy_spec.id,
            code_path="",
            code_hash="sha256:abc",
        )


# ---------------------------------------------------------------------------
# BacktestResult
# ---------------------------------------------------------------------------


def test_backtest_result_instantiation(backtest_result: BacktestResult) -> None:
    assert backtest_result.sharpe_ratio == 0.92
    assert backtest_result.max_drawdown == -0.22
    assert backtest_result.error is None


def test_backtest_result_positive_drawdown_raises(
    generated_strategy: GeneratedStrategy, strategy_spec: StrategySpec
) -> None:
    with pytest.raises(ValueError, match="max_drawdown"):
        BacktestResult(
            strategy_id=generated_strategy.id,
            spec_id=strategy_spec.id,
            data_source="local:data/sample/spy.csv",
            data_hash="sha256:abc",
            date_range_start=date(2016, 1, 1),
            date_range_end=date(2023, 12, 31),
            universe_realized=["SPY"],
            benchmark="SPY",
            slippage_bps=5.0,
            commission_per_trade=0.001,
            equity_curve_path="results/eq.csv",
            trade_log_path="results/trades.csv",
            total_return=0.5,
            annualized_return=0.06,
            benchmark_return=0.07,
            alpha=-0.01,
            sharpe_ratio=0.9,
            sortino_ratio=1.1,
            calmar_ratio=0.7,
            max_drawdown=0.22,  # must be negative
            max_drawdown_duration_days=100,
            win_rate=0.52,
            profit_factor=1.2,
            num_trades=50,
        )


def test_backtest_result_invalid_win_rate_raises(
    generated_strategy: GeneratedStrategy, strategy_spec: StrategySpec
) -> None:
    with pytest.raises(ValueError, match="win_rate"):
        BacktestResult(
            strategy_id=generated_strategy.id,
            spec_id=strategy_spec.id,
            data_source="local:data/sample/spy.csv",
            data_hash="sha256:abc",
            date_range_start=date(2016, 1, 1),
            date_range_end=date(2023, 12, 31),
            universe_realized=["SPY"],
            benchmark="SPY",
            slippage_bps=5.0,
            commission_per_trade=0.001,
            equity_curve_path="results/eq.csv",
            trade_log_path="results/trades.csv",
            total_return=0.5,
            annualized_return=0.06,
            benchmark_return=0.07,
            alpha=-0.01,
            sharpe_ratio=0.9,
            sortino_ratio=1.1,
            calmar_ratio=0.7,
            max_drawdown=-0.22,
            max_drawdown_duration_days=100,
            win_rate=1.5,  # > 1.0
            profit_factor=1.2,
            num_trades=50,
        )


def test_backtest_result_error_skips_metric_validation(
    generated_strategy: GeneratedStrategy, strategy_spec: StrategySpec
) -> None:
    """When error is set, metric validation is skipped — metrics are placeholder values."""
    result = BacktestResult(
        strategy_id=generated_strategy.id,
        spec_id=strategy_spec.id,
        data_source="local:data/sample/spy.csv",
        data_hash="sha256:abc",
        date_range_start=date(2016, 1, 1),
        date_range_end=date(2023, 12, 31),
        universe_realized=[],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=0.001,
        equity_curve_path="",
        trade_log_path="",
        total_return=0.0,
        annualized_return=0.0,
        benchmark_return=0.0,
        alpha=0.0,
        sharpe_ratio=0.0,
        sortino_ratio=0.0,
        calmar_ratio=0.0,
        max_drawdown=0.0,   # would normally fail validation
        max_drawdown_duration_days=0,
        win_rate=0.0,
        profit_factor=0.0,
        num_trades=0,
        error="Data file not found: data/sample/spy.csv",
    )
    assert result.error is not None


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def test_scorecard_instantiation(scorecard: Scorecard) -> None:
    assert scorecard.passed is False
    assert scorecard.overfitting_risk == OverfittingRisk.LOW
    assert scorecard.regime_results is not None


def test_scorecard_aggregate_score_out_of_range_raises(backtest_result: BacktestResult) -> None:
    with pytest.raises(ValueError, match="aggregate_score"):
        Scorecard(
            backtest_result_id=backtest_result.id,
            thresholds_config_path="configs/thresholds.yaml",
            metric_scores={"sharpe": 0.5},
            aggregate_score=1.5,  # > 1.0
            passed=True,
            failure_reasons=[],
            in_sample_sharpe=1.0,
            out_of_sample_sharpe=0.9,
            oos_degradation_pct=10.0,
            overfitting_risk=OverfittingRisk.LOW,
        )


def test_scorecard_metric_score_out_of_range_raises(backtest_result: BacktestResult) -> None:
    with pytest.raises(ValueError, match="metric_scores"):
        Scorecard(
            backtest_result_id=backtest_result.id,
            thresholds_config_path="configs/thresholds.yaml",
            metric_scores={"sharpe": 1.8},  # > 1.0
            aggregate_score=0.5,
            passed=False,
            failure_reasons=["sharpe too low"],
            in_sample_sharpe=1.0,
            out_of_sample_sharpe=0.9,
            oos_degradation_pct=10.0,
            overfitting_risk=OverfittingRisk.LOW,
        )


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


def test_experiment_instantiation(experiment: Experiment) -> None:
    assert experiment.status == ExperimentStatus.COMPLETED
    assert experiment.passed is False
    assert "momentum" in experiment.tags


def test_experiment_empty_name_raises(hypothesis: Hypothesis, strategy_spec: StrategySpec) -> None:
    with pytest.raises(ValueError, match="name"):
        Experiment(name="  ", hypothesis_id=hypothesis.id, spec_id=strategy_spec.id)


# ---------------------------------------------------------------------------
# LearningMemory
# ---------------------------------------------------------------------------


def test_learning_memory_instantiation(learning_memory: LearningMemory) -> None:
    assert learning_memory.memory_type == MemoryType.FAILURE_PATTERN
    assert learning_memory.retired is False
    assert learning_memory.confidence == ConfidenceLevel.MEDIUM


def test_learning_memory_empty_summary_raises() -> None:
    with pytest.raises(ValueError, match="summary"):
        LearningMemory(
            memory_type=MemoryType.PARAMETER_INSIGHT,
            summary="",
            evidence="experiment-123",
            actionable_suggestion="Try shorter lookback.",
        )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_to_dict_is_json_serializable(
    research_note: ResearchNote,
    hypothesis: Hypothesis,
    strategy_spec: StrategySpec,
    generated_strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
    experiment: Experiment,
    learning_memory: LearningMemory,
) -> None:
    """All models must produce dicts that round-trip through json.dumps without error."""
    models = [
        research_note,
        hypothesis,
        strategy_spec,
        generated_strategy,
        backtest_result,
        scorecard,
        experiment,
        learning_memory,
    ]
    for model in models:
        d = model.to_dict()
        assert isinstance(d, dict), f"{type(model).__name__}.to_dict() must return a dict"
        serialized = json.dumps(d)  # raises TypeError if anything is not serializable
        assert isinstance(serialized, str)


def test_to_dict_enum_values_are_strings(research_note: ResearchNote) -> None:
    d = research_note.to_dict()
    assert d["source_type"] == "manual"
    assert d["frequency"] == "monthly"


def test_to_dict_dates_are_iso_strings(strategy_spec: StrategySpec) -> None:
    d = strategy_spec.to_dict()
    assert d["in_sample_start"] == "2000-01-01"
    assert d["out_of_sample_end"] == "2023-12-31"


def test_to_dict_nested_signal_definition(strategy_spec: StrategySpec) -> None:
    d = strategy_spec.to_dict()
    assert isinstance(d["signals"], list)
    assert d["signals"][0]["name"] == "12m_return"
    assert d["signals"][0]["lookback"] == 252


# ---------------------------------------------------------------------------
# Full experiment linkage
# ---------------------------------------------------------------------------


def test_full_experiment_links_all_pipeline_objects(
    hypothesis: Hypothesis,
    strategy_spec: StrategySpec,
    generated_strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
    experiment: Experiment,
) -> None:
    """An Experiment must correctly link to all pipeline artifacts by ID."""
    assert experiment.hypothesis_id == hypothesis.id
    assert experiment.spec_id == strategy_spec.id
    assert experiment.strategy_id == generated_strategy.id
    assert experiment.backtest_result_id == backtest_result.id
    assert experiment.scorecard_id == scorecard.id

    # The spec links back to the hypothesis
    assert strategy_spec.hypothesis_id == hypothesis.id

    # The strategy links back to the spec
    assert generated_strategy.spec_id == strategy_spec.id

    # The backtest links back to both strategy and spec
    assert backtest_result.strategy_id == generated_strategy.id
    assert backtest_result.spec_id == strategy_spec.id

    # The scorecard links back to the backtest result
    assert scorecard.backtest_result_id == backtest_result.id


def test_full_experiment_serializes_to_json(experiment: Experiment) -> None:
    """A fully linked Experiment must serialize to valid JSON."""
    d = experiment.to_dict()
    json_str = json.dumps(d)
    assert '"momentum-12m-monthly-v1"' in json_str
    assert '"completed"' in json_str
