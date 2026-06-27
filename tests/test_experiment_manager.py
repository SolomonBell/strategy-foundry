"""Tests for ExperimentManager — experiment lifecycle orchestration.

All tests use a real ExperimentStore backed by pytest's tmp_path.
No mocking. The full pipeline is exercised end-to-end.
"""

from datetime import date
from pathlib import Path

import pytest

from src.agents.experiment_manager import ExperimentManager
from src.core.enums import (
    ExperimentStatus,
    OverfittingRisk,
    SourceType,
    ValidationStatus,
)
from src.core.models import (
    BacktestResult,
    Experiment,
    GeneratedStrategy,
    Hypothesis,
    ResearchNote,
    Scorecard,
    StrategySpec,
)
from src.database.experiment_store import ExperimentStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> ExperimentStore:
    return ExperimentStore(base_dir=tmp_path / "experiments")


@pytest.fixture
def manager(store: ExperimentStore) -> ExperimentManager:
    return ExperimentManager(store=store)


@pytest.fixture
def hypothesis() -> Hypothesis:
    return Hypothesis(
        thesis="SMA crossover on SPY produces positive risk-adjusted returns.",
        expected_edge="Trend following captures sustained directional moves.",
        null_hypothesis="Returns are indistinguishable from random on OOS data.",
        signal_description="50-day SMA vs 200-day SMA.",
        asset_class="US equities",
    )


@pytest.fixture
def spec(hypothesis: Hypothesis) -> StrategySpec:
    return StrategySpec(
        hypothesis_id=hypothesis.id,
        name="sma-crossover-v1",
        description="Classic SMA crossover on SPY.",
        universe=["SPY"],
        in_sample_start=date(2000, 1, 1),
        in_sample_end=date(2015, 12, 31),
        out_of_sample_start=date(2016, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="Buy when 50-day SMA crosses above 200-day SMA.",
        exit_rules="Sell when 50-day SMA crosses below 200-day SMA.",
        position_sizing="100% equity on signal.",
        max_position_pct=1.0,
    )


@pytest.fixture
def experiment(manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec) -> Experiment:
    return manager.create_experiment(
        name="sma-crossover-test",
        hypothesis_id=hypothesis.id,
        spec_id=spec.id,
    )


@pytest.fixture
def strategy(spec: StrategySpec) -> GeneratedStrategy:
    return GeneratedStrategy(
        spec_id=spec.id,
        code_path="src/strategies/examples/sma_crossover.py",
        code_hash="sha256:abc123",
        validation_status=ValidationStatus.PASSED,
    )


@pytest.fixture
def backtest_result(strategy: GeneratedStrategy, spec: StrategySpec) -> BacktestResult:
    return BacktestResult(
        strategy_id=strategy.id,
        spec_id=spec.id,
        data_source="local:data/sample/spy_daily.csv",
        data_hash="sha256:def456",
        date_range_start=date(2016, 1, 1),
        date_range_end=date(2023, 12, 31),
        universe_realized=["SPY"],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=0.001,
        equity_curve_path="results/eq.csv",
        trade_log_path="results/trades.csv",
        total_return=0.62,
        annualized_return=0.064,
        benchmark_return=0.094,
        alpha=-0.030,
        sharpe_ratio=0.78,
        sortino_ratio=1.02,
        calmar_ratio=0.58,
        max_drawdown=-0.19,
        max_drawdown_duration_days=240,
        win_rate=0.51,
        profit_factor=1.18,
        num_trades=12,
    )


@pytest.fixture
def scorecard(backtest_result: BacktestResult) -> Scorecard:
    return Scorecard(
        backtest_result_id=backtest_result.id,
        thresholds_config_path="configs/scoring_thresholds_v1.yaml",
        metric_scores={"sharpe": 0.60, "drawdown": 0.82},
        aggregate_score=0.71,
        passed=False,
        failure_reasons=["Sharpe 0.78 below threshold 0.80", "Alpha negative"],
        in_sample_sharpe=1.05,
        out_of_sample_sharpe=0.78,
        oos_degradation_pct=25.7,
        overfitting_risk=OverfittingRisk.MEDIUM,
    )


@pytest.fixture
def research_note() -> ResearchNote:
    return ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="Brock, Lakonishok, LeBaron (1992)",
        title="Simple Technical Trading Rules and the Stochastic Properties of Stock Returns",
        summary="Moving average rules show predictive ability in Dow Jones data.",
    )


# ---------------------------------------------------------------------------
# create_experiment
# ---------------------------------------------------------------------------


def test_create_returns_running_experiment(
    manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec
) -> None:
    exp = manager.create_experiment(
        name="test-exp", hypothesis_id=hypothesis.id, spec_id=spec.id
    )
    assert exp.status == ExperimentStatus.RUNNING
    assert exp.name == "test-exp"
    assert exp.hypothesis_id == hypothesis.id
    assert exp.spec_id == spec.id


def test_create_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    hypothesis: Hypothesis,
    spec: StrategySpec,
) -> None:
    exp = manager.create_experiment(
        name="test-exp", hypothesis_id=hypothesis.id, spec_id=spec.id
    )
    assert store.experiment_exists(exp.id)


def test_create_with_parent_and_tags(
    manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec
) -> None:
    parent = manager.create_experiment(
        name="parent", hypothesis_id=hypothesis.id, spec_id=spec.id
    )
    child = manager.create_experiment(
        name="child",
        hypothesis_id=hypothesis.id,
        spec_id=spec.id,
        parent_experiment_id=parent.id,
        tags=["retry", "phase-1"],
        notes="Re-run after fixing data issue.",
    )
    assert child.parent_experiment_id == parent.id
    assert "retry" in child.tags
    assert child.human_notes == "Re-run after fixing data issue."


def test_create_empty_name_raises(
    manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec
) -> None:
    with pytest.raises(ValueError, match="name"):
        manager.create_experiment(name="  ", hypothesis_id=hypothesis.id, spec_id=spec.id)


def test_create_empty_hypothesis_id_raises(
    manager: ExperimentManager, spec: StrategySpec
) -> None:
    with pytest.raises(ValueError, match="hypothesis_id"):
        manager.create_experiment(name="test", hypothesis_id="", spec_id=spec.id)


def test_create_empty_spec_id_raises(
    manager: ExperimentManager, hypothesis: Hypothesis
) -> None:
    with pytest.raises(ValueError, match="spec_id"):
        manager.create_experiment(name="test", hypothesis_id=hypothesis.id, spec_id="")


# ---------------------------------------------------------------------------
# attach_hypothesis (guard)
# ---------------------------------------------------------------------------


def test_attach_hypothesis_passes_on_matching_id(
    manager: ExperimentManager,
    experiment: Experiment,
    hypothesis: Hypothesis,
) -> None:
    result = manager.attach_hypothesis(experiment.id, hypothesis)
    assert result.hypothesis_id == hypothesis.id


def test_attach_hypothesis_raises_on_id_mismatch(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    wrong_hyp = Hypothesis(
        thesis="Different thesis.",
        expected_edge="Different edge.",
        null_hypothesis="Different null.",
        signal_description="Different signal.",
        asset_class="crypto",
    )
    with pytest.raises(ValueError, match="hypothesis.id"):
        manager.attach_hypothesis(experiment.id, wrong_hyp)


def test_attach_hypothesis_does_not_save(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    hypothesis: Hypothesis,
) -> None:
    before = store.load_experiment(experiment.id)
    manager.attach_hypothesis(experiment.id, hypothesis)
    after = store.load_experiment(experiment.id)
    assert before == after  # no write occurred


# ---------------------------------------------------------------------------
# attach_strategy_spec (guard)
# ---------------------------------------------------------------------------


def test_attach_strategy_spec_passes_on_matching_ids(
    manager: ExperimentManager, experiment: Experiment, spec: StrategySpec
) -> None:
    result = manager.attach_strategy_spec(experiment.id, spec)
    assert result.spec_id == spec.id


def test_attach_strategy_spec_raises_on_spec_id_mismatch(
    manager: ExperimentManager, experiment: Experiment, hypothesis: Hypothesis
) -> None:
    wrong_spec = StrategySpec(
        hypothesis_id=hypothesis.id,
        name="other-spec",
        description="Different.",
        universe=["QQQ"],
        in_sample_start=date(2000, 1, 1),
        in_sample_end=date(2015, 12, 31),
        out_of_sample_start=date(2016, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="buy",
        exit_rules="sell",
        position_sizing="equal",
        max_position_pct=0.10,
    )
    with pytest.raises(ValueError, match="spec.id"):
        manager.attach_strategy_spec(experiment.id, wrong_spec)


def test_attach_strategy_spec_raises_on_hypothesis_id_mismatch(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    wrong_hyp = Hypothesis(
        thesis="Different thesis.",
        expected_edge="Different edge.",
        null_hypothesis="Different null.",
        signal_description="Different signal.",
        asset_class="crypto",
    )
    mismatched_spec = StrategySpec(
        hypothesis_id=wrong_hyp.id,  # wrong hypothesis
        name="spec-wrong-hyp",
        description="Bad chain.",
        universe=["SPY"],
        in_sample_start=date(2000, 1, 1),
        in_sample_end=date(2015, 12, 31),
        out_of_sample_start=date(2016, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="buy",
        exit_rules="sell",
        position_sizing="equal",
        max_position_pct=0.10,
    )
    # Force the spec.id to match (so only hypothesis mismatch triggers)
    mismatched_spec.id = experiment.spec_id
    with pytest.raises(ValueError, match="spec.hypothesis_id"):
        manager.attach_strategy_spec(experiment.id, mismatched_spec)


# ---------------------------------------------------------------------------
# attach_research_note
# ---------------------------------------------------------------------------


def test_attach_research_note_appends_note_id(
    manager: ExperimentManager,
    experiment: Experiment,
    research_note: ResearchNote,
) -> None:
    updated = manager.attach_research_note(experiment.id, research_note)
    assert research_note.id in updated.source_note_ids


def test_attach_research_note_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    research_note: ResearchNote,
) -> None:
    manager.attach_research_note(experiment.id, research_note)
    saved = store.load_experiment(experiment.id)
    assert research_note.id in saved["source_note_ids"]


def test_attach_research_note_no_duplicates(
    manager: ExperimentManager,
    experiment: Experiment,
    research_note: ResearchNote,
) -> None:
    manager.attach_research_note(experiment.id, research_note)
    with pytest.raises(ValueError, match="already attached"):
        manager.attach_research_note(experiment.id, research_note)


def test_attach_multiple_research_notes(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    note1 = ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="Paper A",
        title="Paper A",
        summary="Summary A.",
    )
    note2 = ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="Paper B",
        title="Paper B",
        summary="Summary B.",
    )
    manager.attach_research_note(experiment.id, note1)
    updated = manager.attach_research_note(experiment.id, note2)
    assert note1.id in updated.source_note_ids
    assert note2.id in updated.source_note_ids
    assert len(updated.source_note_ids) == 2


# ---------------------------------------------------------------------------
# attach_generated_strategy
# ---------------------------------------------------------------------------


def test_attach_generated_strategy_sets_strategy_id(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
) -> None:
    updated = manager.attach_generated_strategy(experiment.id, strategy)
    assert updated.strategy_id == strategy.id


def test_attach_generated_strategy_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    strategy: GeneratedStrategy,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    saved = store.load_experiment(experiment.id)
    assert saved["strategy_id"] == strategy.id


def test_attach_generated_strategy_raises_when_already_attached(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    with pytest.raises(ValueError, match="already has strategy_id"):
        manager.attach_generated_strategy(experiment.id, strategy)


def test_attach_generated_strategy_raises_on_spec_id_mismatch(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    wrong_strategy = GeneratedStrategy(
        spec_id="completely-wrong-spec-id",
        code_path="some/path.py",
        code_hash="sha256:xyz",
        validation_status=ValidationStatus.PASSED,
    )
    with pytest.raises(ValueError, match="strategy.spec_id"):
        manager.attach_generated_strategy(experiment.id, wrong_strategy)


def test_attach_generated_strategy_raises_when_not_passed(
    manager: ExperimentManager, experiment: Experiment, spec: StrategySpec
) -> None:
    for status in (ValidationStatus.PENDING, ValidationStatus.FAILED):
        pending_strategy = GeneratedStrategy(
            spec_id=spec.id,
            code_path="some/path.py",
            code_hash="sha256:xyz",
            validation_status=status,
        )
        with pytest.raises(ValueError, match="validation_status"):
            manager.attach_generated_strategy(experiment.id, pending_strategy)


def test_attach_generated_strategy_raises_on_non_running(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
) -> None:
    manager.fail_experiment(experiment.id, stage="manual", reason="Abandoned.")
    with pytest.raises(ValueError, match="'failed'"):
        manager.attach_generated_strategy(experiment.id, strategy)


# ---------------------------------------------------------------------------
# attach_backtest_result
# ---------------------------------------------------------------------------


def test_attach_backtest_result_sets_result_id(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    updated = manager.attach_backtest_result(experiment.id, backtest_result)
    assert updated.backtest_result_id == backtest_result.id


def test_attach_backtest_result_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    saved = store.load_experiment(experiment.id)
    assert saved["backtest_result_id"] == backtest_result.id


def test_attach_backtest_result_requires_strategy_first(
    manager: ExperimentManager,
    experiment: Experiment,
    backtest_result: BacktestResult,
) -> None:
    with pytest.raises(ValueError, match="no strategy_id"):
        manager.attach_backtest_result(experiment.id, backtest_result)


def test_attach_backtest_result_raises_when_already_attached(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    with pytest.raises(ValueError, match="already has backtest_result_id"):
        manager.attach_backtest_result(experiment.id, backtest_result)


def test_attach_backtest_result_raises_on_strategy_id_mismatch(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    spec: StrategySpec,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    wrong_result = BacktestResult(
        strategy_id="wrong-strategy-id",
        spec_id=spec.id,
        data_source="local:spy.csv",
        data_hash="sha256:abc",
        date_range_start=date(2016, 1, 1),
        date_range_end=date(2023, 12, 31),
        universe_realized=["SPY"],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=0.001,
        equity_curve_path="eq.csv",
        trade_log_path="trades.csv",
        total_return=0.5,
        annualized_return=0.06,
        benchmark_return=0.09,
        alpha=-0.03,
        sharpe_ratio=0.75,
        sortino_ratio=1.0,
        calmar_ratio=0.6,
        max_drawdown=-0.20,
        max_drawdown_duration_days=100,
        win_rate=0.52,
        profit_factor=1.2,
        num_trades=10,
    )
    with pytest.raises(ValueError, match="result.strategy_id"):
        manager.attach_backtest_result(experiment.id, wrong_result)


def test_attach_backtest_result_raises_on_spec_id_mismatch(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    wrong_spec_result = BacktestResult(
        strategy_id=strategy.id,
        spec_id="wrong-spec-id",
        data_source="local:spy.csv",
        data_hash="sha256:abc",
        date_range_start=date(2016, 1, 1),
        date_range_end=date(2023, 12, 31),
        universe_realized=["SPY"],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=0.001,
        equity_curve_path="eq.csv",
        trade_log_path="trades.csv",
        total_return=0.5,
        annualized_return=0.06,
        benchmark_return=0.09,
        alpha=-0.03,
        sharpe_ratio=0.75,
        sortino_ratio=1.0,
        calmar_ratio=0.6,
        max_drawdown=-0.20,
        max_drawdown_duration_days=100,
        win_rate=0.52,
        profit_factor=1.2,
        num_trades=10,
    )
    with pytest.raises(ValueError, match="result.spec_id"):
        manager.attach_backtest_result(experiment.id, wrong_spec_result)


def test_attach_backtest_result_raises_when_result_has_error(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    spec: StrategySpec,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    crashed_result = BacktestResult(
        strategy_id=strategy.id,
        spec_id=spec.id,
        data_source="local:spy.csv",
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
        max_drawdown=0.0,
        max_drawdown_duration_days=0,
        win_rate=0.0,
        profit_factor=0.0,
        num_trades=0,
        error="Data file not found.",
    )
    with pytest.raises(ValueError, match="error="):
        manager.attach_backtest_result(experiment.id, crashed_result)


# ---------------------------------------------------------------------------
# attach_scorecard
# ---------------------------------------------------------------------------


def test_attach_scorecard_sets_scorecard_id_and_passed(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    updated = manager.attach_scorecard(experiment.id, scorecard)
    assert updated.scorecard_id == scorecard.id
    assert updated.passed == scorecard.passed


def test_attach_scorecard_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    saved = store.load_experiment(experiment.id)
    assert saved["scorecard_id"] == scorecard.id
    assert saved["passed"] == scorecard.passed


def test_attach_scorecard_requires_backtest_first(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    with pytest.raises(ValueError, match="no backtest_result_id"):
        manager.attach_scorecard(experiment.id, scorecard)


def test_attach_scorecard_raises_when_already_attached(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    with pytest.raises(ValueError, match="already has scorecard_id"):
        manager.attach_scorecard(experiment.id, scorecard)


def test_attach_scorecard_raises_on_backtest_result_id_mismatch(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    wrong_scorecard = Scorecard(
        backtest_result_id="wrong-backtest-id",
        thresholds_config_path="configs/thresholds.yaml",
        metric_scores={"sharpe": 0.5},
        aggregate_score=0.5,
        passed=False,
        failure_reasons=["Sharpe too low"],
        in_sample_sharpe=1.0,
        out_of_sample_sharpe=0.8,
        oos_degradation_pct=20.0,
        overfitting_risk=OverfittingRisk.LOW,
    )
    with pytest.raises(ValueError, match="scorecard.backtest_result_id"):
        manager.attach_scorecard(experiment.id, wrong_scorecard)


# ---------------------------------------------------------------------------
# finalize_experiment
# ---------------------------------------------------------------------------


def test_finalize_sets_completed_status(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    updated = manager.finalize_experiment(experiment.id)
    assert updated.status == ExperimentStatus.COMPLETED


def test_finalize_sets_completed_at(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    updated = manager.finalize_experiment(experiment.id)
    assert updated.completed_at is not None


def test_finalize_with_notes_and_next_steps(
    manager: ExperimentManager,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    updated = manager.finalize_experiment(
        experiment.id,
        notes="Underperformed benchmark due to negative alpha.",
        next_steps="Add 200-day MA regime filter and re-run.",
    )
    assert "Underperformed benchmark" in updated.human_notes
    assert updated.next_steps == "Add 200-day MA regime filter and re-run."


def test_finalize_appends_to_existing_notes(
    manager: ExperimentManager,
    hypothesis: Hypothesis,
    spec: StrategySpec,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    # Create experiment with initial notes
    exp = manager.create_experiment(
        name="notes-test",
        hypothesis_id=hypothesis.id,
        spec_id=spec.id,
        notes="Initial note set at creation.",
    )
    manager.attach_generated_strategy(exp.id, strategy)
    manager.attach_backtest_result(exp.id, backtest_result)
    manager.attach_scorecard(exp.id, scorecard)
    updated = manager.finalize_experiment(exp.id, notes="Finalization note.")
    assert "Initial note set at creation." in updated.human_notes
    assert "Finalization note." in updated.human_notes


def test_finalize_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    manager.attach_generated_strategy(experiment.id, strategy)
    manager.attach_backtest_result(experiment.id, backtest_result)
    manager.attach_scorecard(experiment.id, scorecard)
    manager.finalize_experiment(experiment.id)
    saved = store.load_experiment(experiment.id)
    assert saved["status"] == "completed"
    assert saved["completed_at"] is not None


def test_finalize_requires_scorecard(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    with pytest.raises(ValueError, match="no scorecard attached"):
        manager.finalize_experiment(experiment.id)


def test_finalize_raises_on_non_running(
    manager: ExperimentManager,
    experiment: Experiment,
) -> None:
    manager.fail_experiment(experiment.id, stage="manual", reason="Abandoned.")
    with pytest.raises(ValueError, match="'failed'"):
        manager.finalize_experiment(experiment.id)


# ---------------------------------------------------------------------------
# fail_experiment
# ---------------------------------------------------------------------------


def test_fail_sets_failed_status(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    updated = manager.fail_experiment(
        experiment.id, stage="backtesting", reason="Data file not found."
    )
    assert updated.status == ExperimentStatus.FAILED


def test_fail_sets_failure_fields(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    updated = manager.fail_experiment(
        experiment.id, stage="code_validation", reason="Generated code has syntax errors."
    )
    assert updated.failure_stage == "code_validation"
    assert updated.failure_reason == "Generated code has syntax errors."
    assert updated.completed_at is not None


def test_fail_is_persisted(
    manager: ExperimentManager,
    store: ExperimentStore,
    experiment: Experiment,
) -> None:
    manager.fail_experiment(experiment.id, stage="backtesting", reason="OOM error.")
    saved = store.load_experiment(experiment.id)
    assert saved["status"] == "failed"
    assert saved["failure_stage"] == "backtesting"


def test_fail_requires_running(
    manager: ExperimentManager,
    experiment: Experiment,
) -> None:
    manager.fail_experiment(experiment.id, stage="manual", reason="First failure.")
    with pytest.raises(ValueError, match="'failed'"):
        manager.fail_experiment(experiment.id, stage="manual", reason="Second failure.")


def test_fail_raises_on_empty_stage(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    with pytest.raises(ValueError, match="stage"):
        manager.fail_experiment(experiment.id, stage="  ", reason="Valid reason.")


def test_fail_raises_on_empty_reason(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    with pytest.raises(ValueError, match="reason"):
        manager.fail_experiment(experiment.id, stage="backtesting", reason="")


def test_fail_can_be_called_without_strategy(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    """fail_experiment is valid at any pipeline stage, even with no strategy attached."""
    updated = manager.fail_experiment(
        experiment.id, stage="manual", reason="Hypothesis rejected on reflection."
    )
    assert updated.status == ExperimentStatus.FAILED
    assert updated.strategy_id is None


# ---------------------------------------------------------------------------
# load_experiment and list_experiments
# ---------------------------------------------------------------------------


def test_load_experiment_returns_dict(
    manager: ExperimentManager, experiment: Experiment
) -> None:
    loaded = manager.load_experiment(experiment.id)
    assert isinstance(loaded, dict)
    assert loaded["id"] == experiment.id
    assert loaded["name"] == experiment.name


def test_load_experiment_raises_for_unknown_id(
    manager: ExperimentManager,
) -> None:
    with pytest.raises(FileNotFoundError):
        manager.load_experiment("nonexistent-id")


def test_list_experiments_returns_created_ids(
    manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec
) -> None:
    exp1 = manager.create_experiment("exp-1", hypothesis.id, spec.id)
    exp2 = manager.create_experiment("exp-2", hypothesis.id, spec.id)
    ids = manager.list_experiments()
    assert exp1.id in ids
    assert exp2.id in ids


def test_list_experiments_is_sorted(
    manager: ExperimentManager, hypothesis: Hypothesis, spec: StrategySpec
) -> None:
    for i in range(4):
        manager.create_experiment(f"exp-{i}", hypothesis.id, spec.id)
    ids = manager.list_experiments()
    assert ids == sorted(ids)


# ---------------------------------------------------------------------------
# Empty experiment_id validation (all mutating methods)
# ---------------------------------------------------------------------------


def test_empty_experiment_id_raises_on_attach_generated_strategy(
    manager: ExperimentManager, strategy: GeneratedStrategy
) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.attach_generated_strategy("", strategy)


def test_empty_experiment_id_raises_on_attach_backtest_result(
    manager: ExperimentManager, backtest_result: BacktestResult
) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.attach_backtest_result("  ", backtest_result)


def test_empty_experiment_id_raises_on_attach_scorecard(
    manager: ExperimentManager, scorecard: Scorecard
) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.attach_scorecard("", scorecard)


def test_empty_experiment_id_raises_on_finalize(manager: ExperimentManager) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.finalize_experiment("")


def test_empty_experiment_id_raises_on_fail(manager: ExperimentManager) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.fail_experiment("  ", stage="manual", reason="reason")


def test_empty_experiment_id_raises_on_load(manager: ExperimentManager) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        manager.load_experiment("")


# ---------------------------------------------------------------------------
# Full pipeline integration test
# ---------------------------------------------------------------------------


def test_full_pipeline(
    manager: ExperimentManager,
    store: ExperimentStore,
    hypothesis: Hypothesis,
    spec: StrategySpec,
    strategy: GeneratedStrategy,
    backtest_result: BacktestResult,
    scorecard: Scorecard,
) -> None:
    """End-to-end: create → note → strategy → backtest → scorecard → finalize."""
    note = ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="Classic MA paper",
        title="MA Reference",
        summary="Moving averages as trend indicators.",
    )

    # Create
    exp = manager.create_experiment(
        name="full-pipeline-test",
        hypothesis_id=hypothesis.id,
        spec_id=spec.id,
        tags=["integration"],
    )
    assert exp.status == ExperimentStatus.RUNNING

    # Guards
    manager.attach_hypothesis(exp.id, hypothesis)
    manager.attach_strategy_spec(exp.id, spec)

    # Research note
    manager.attach_research_note(exp.id, note)

    # Strategy
    exp = manager.attach_generated_strategy(exp.id, strategy)
    assert exp.strategy_id == strategy.id

    # Backtest
    exp = manager.attach_backtest_result(exp.id, backtest_result)
    assert exp.backtest_result_id == backtest_result.id

    # Scorecard
    exp = manager.attach_scorecard(exp.id, scorecard)
    assert exp.scorecard_id == scorecard.id
    assert exp.passed == scorecard.passed

    # Finalize
    exp = manager.finalize_experiment(
        exp.id,
        notes="SMA crossover underperformed. Alpha negative.",
        next_steps="Add volatility filter before re-testing.",
    )
    assert exp.status == ExperimentStatus.COMPLETED
    assert exp.completed_at is not None

    # Verify everything persisted correctly
    saved = store.load_experiment(exp.id)
    assert saved["status"] == "completed"
    assert saved["passed"] is False
    assert saved["strategy_id"] == strategy.id
    assert saved["backtest_result_id"] == backtest_result.id
    assert saved["scorecard_id"] == scorecard.id
    assert note.id in saved["source_note_ids"]
    assert saved["next_steps"] == "Add volatility filter before re-testing."
