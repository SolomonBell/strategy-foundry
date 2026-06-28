"""Tests for src/pipeline/interfaces.py and injected-provider orchestration."""

from __future__ import annotations

from datetime import date

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.improvement.improvement_plan import ImprovementPlan
from src.improvement.strategy_mutator import MutationResult
from src.orchestration.improvement_cycle import (
    ImprovementCycleOrchestrator,
    ImprovementCycleResult,
)
from src.pipeline import (
    AnalysisProvider,
    BacktestRunner,
    ImprovementPlanProvider,
    MutationProvider,
    ScoreProvider,
)
from src.orchestration.improvement_cycle import (
    _DefaultAnalysisProvider,
    _DefaultImprovementPlanProvider,
    _DefaultMutationProvider,
    _DefaultScoreProvider,
)
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_spec(
    name: str = "test-strategy-v1",
    stop_loss_pct: float | None = -0.12,
    version: int = 1,
) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="Test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Go long when SMA50 > SMA200.",
        exit_rules="Exit when SMA50 < SMA200.",
        position_sizing="100% allocation.",
        max_position_pct=1.0,
        stop_loss_pct=stop_loss_pct,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        version=version,
    )


def _make_backtest(
    total_trades: float = 4.0,
    cagr_pct: float = 4.9,
    sharpe: float = 0.26,
    drawdown: float = 34.0,
    net_profit: float = 3.0,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": total_trades,
            "cagr_pct": cagr_pct,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": drawdown,
            "net_profit_pct": net_profit,
        },
    )


def _make_scoring_result(score: float = 42.0, passed: bool = False) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=[] if passed else ["low_sharpe"],
        warnings=[],
        metric_scores={"cagr": 10.0, "sharpe": 0.0, "drawdown": 0.0,
                       "benchmark_excess": 10.0, "trade_count": 2.0},
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        strategy_return_pct=3.0,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )


def _make_analysis_report(spec: StrategySpec | None = None) -> AnalysisReport:
    from src.analysis.analysis_agent import AnalysisAgent
    bt = _make_backtest()
    sr = _make_scoring_result()
    return AnalysisAgent().analyze(strategy_spec=spec, backtest_result=bt, scoring_result=sr)


def _make_improvement_plan(spec: StrategySpec) -> ImprovementPlan:
    return ImprovementPlan(
        source_strategy_name=spec.name,
        source_strategy_id=spec.id,
        source_score=42.0,
        source_passed=False,
        changes=[],
        rationale="No changes proposed.",
        expected_overall_impact="low",
        confidence_score=0.5,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Fake providers for injection tests
# ---------------------------------------------------------------------------


class _FakeScoreProvider(ScoreProvider):
    """Returns a fixed ScoringResult; records that it was called."""

    def __init__(self, result: ScoringResult) -> None:
        self.result = result
        self.call_count = 0
        self.last_kwargs: dict = {}

    def score(
        self,
        backtest_result: BacktestExecutionResult,
        *,
        benchmark_symbol: str | None = None,
        benchmark_return_pct: float | None = None,
    ) -> ScoringResult:
        self.call_count += 1
        self.last_kwargs = {
            "benchmark_symbol": benchmark_symbol,
            "benchmark_return_pct": benchmark_return_pct,
        }
        return self.result


class _FakeAnalysisProvider(AnalysisProvider):
    """Returns a fixed AnalysisReport; records that it was called."""

    def __init__(self, report: AnalysisReport) -> None:
        self.report = report
        self.call_count = 0
        self.received_scoring_result: ScoringResult | None = None

    def analyze(
        self,
        strategy_spec: StrategySpec | None,
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
    ) -> AnalysisReport:
        self.call_count += 1
        self.received_scoring_result = scoring_result
        return self.report


class _FakeImprovementPlanProvider(ImprovementPlanProvider):
    """Returns a fixed ImprovementPlan; records inputs."""

    def __init__(self, fixed_plan: ImprovementPlan) -> None:
        self._fixed_plan = fixed_plan
        self.call_count = 0
        self.received_analysis: AnalysisReport | None = None

    def plan(
        self,
        strategy_spec: StrategySpec | None,
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
        analysis_report: AnalysisReport,
    ) -> ImprovementPlan:
        self.call_count += 1
        self.received_analysis = analysis_report
        return self._fixed_plan


class _FakeMutationProvider(MutationProvider):
    """Returns a fixed MutationResult; records inputs."""

    def __init__(self, result: MutationResult) -> None:
        self.result = result
        self.call_count = 0

    def mutate(
        self,
        spec: StrategySpec,
        plan: ImprovementPlan,
    ) -> MutationResult:
        self.call_count += 1
        return self.result


class _FakeBacktestRunner(BacktestRunner):
    """Returns a fixed BacktestExecutionResult."""

    def __init__(self, result: BacktestExecutionResult) -> None:
        self.result = result
        self.call_count = 0

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        self.call_count += 1
        return self.result


# ---------------------------------------------------------------------------
# Interface structure tests
# ---------------------------------------------------------------------------


def test_interfaces_importable_from_pipeline_package():
    from src.pipeline import (  # noqa: F401
        AnalysisProvider,
        BacktestRunner,
        ImprovementPlanProvider,
        MutationProvider,
        ScoreProvider,
    )


def test_score_provider_is_abstract():
    with pytest.raises(TypeError):
        ScoreProvider()  # type: ignore[abstract]


def test_analysis_provider_is_abstract():
    with pytest.raises(TypeError):
        AnalysisProvider()  # type: ignore[abstract]


def test_improvement_plan_provider_is_abstract():
    with pytest.raises(TypeError):
        ImprovementPlanProvider()  # type: ignore[abstract]


def test_mutation_provider_is_abstract():
    with pytest.raises(TypeError):
        MutationProvider()  # type: ignore[abstract]


def test_backtest_runner_is_abstract():
    with pytest.raises(TypeError):
        BacktestRunner()  # type: ignore[abstract]


def test_fake_score_provider_implements_interface():
    sr = _make_scoring_result()
    provider = _FakeScoreProvider(sr)
    assert isinstance(provider, ScoreProvider)


def test_fake_analysis_provider_implements_interface():
    report = _make_analysis_report()
    provider = _FakeAnalysisProvider(report)
    assert isinstance(provider, AnalysisProvider)


def test_fake_plan_provider_implements_interface():
    spec = _make_spec()
    plan = _make_improvement_plan(spec)
    provider = _FakeImprovementPlanProvider(plan)
    assert isinstance(provider, ImprovementPlanProvider)


def test_fake_mutation_provider_implements_interface():
    import copy
    spec = _make_spec()
    mutated = copy.deepcopy(spec)
    result = MutationResult(
        original_strategy_id=spec.id,
        mutated_spec=mutated,
        applied_changes=[],
        skipped_changes=[],
        warnings=[],
    )
    provider = _FakeMutationProvider(result)
    assert isinstance(provider, MutationProvider)


def test_fake_backtest_runner_implements_interface():
    bt = _make_backtest()
    runner = _FakeBacktestRunner(bt)
    assert isinstance(runner, BacktestRunner)


# ---------------------------------------------------------------------------
# Default providers satisfy interfaces
# ---------------------------------------------------------------------------


def test_default_score_provider_is_score_provider():
    assert isinstance(_DefaultScoreProvider(), ScoreProvider)


def test_default_analysis_provider_is_analysis_provider():
    assert isinstance(_DefaultAnalysisProvider(), AnalysisProvider)


def test_default_plan_provider_is_improvement_plan_provider():
    assert isinstance(_DefaultImprovementPlanProvider(), ImprovementPlanProvider)


def test_default_mutation_provider_is_mutation_provider():
    assert isinstance(_DefaultMutationProvider(), MutationProvider)


def test_default_score_provider_produces_scoring_result():
    provider = _DefaultScoreProvider()
    result = provider.score(_make_backtest())
    assert isinstance(result, ScoringResult)


def test_default_analysis_provider_produces_analysis_report():
    provider = _DefaultAnalysisProvider()
    spec = _make_spec()
    sr = _DefaultScoreProvider().score(_make_backtest())
    report = provider.analyze(spec, _make_backtest(), sr)
    assert isinstance(report, AnalysisReport)


def test_default_plan_provider_produces_improvement_plan():
    spec = _make_spec()
    bt = _make_backtest()
    sr = _DefaultScoreProvider().score(bt)
    report = _DefaultAnalysisProvider().analyze(spec, bt, sr)
    plan = _DefaultImprovementPlanProvider().plan(spec, bt, sr, report)
    assert isinstance(plan, ImprovementPlan)


def test_default_mutation_provider_produces_mutation_result():
    spec = _make_spec()
    bt = _make_backtest()
    sr = _DefaultScoreProvider().score(bt)
    report = _DefaultAnalysisProvider().analyze(spec, bt, sr)
    plan = _DefaultImprovementPlanProvider().plan(spec, bt, sr, report)
    result = _DefaultMutationProvider().mutate(spec, plan)
    assert isinstance(result, MutationResult)


# ---------------------------------------------------------------------------
# Orchestrator constructor injection
# ---------------------------------------------------------------------------


def _build_fake_mutation_result(spec: StrategySpec) -> MutationResult:
    import copy
    mutated = copy.deepcopy(spec)
    mutated.version = spec.version + 1
    return MutationResult(
        original_strategy_id=spec.id,
        mutated_spec=mutated,
        applied_changes=[],
        skipped_changes=[],
        warnings=[],
    )


def test_default_constructor_uses_all_defaults():
    orch = ImprovementCycleOrchestrator()
    assert isinstance(orch._score_provider, ScoreProvider)
    assert isinstance(orch._analysis_provider, AnalysisProvider)
    assert isinstance(orch._improvement_plan_provider, ImprovementPlanProvider)
    assert isinstance(orch._mutation_provider, MutationProvider)


def test_injected_score_provider_is_used():
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_scorer.call_count == 1


def test_injected_analysis_provider_is_used():
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_analyser.call_count == 1


def test_injected_plan_provider_is_used():
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_planner.call_count == 1


def test_injected_mutation_provider_is_used():
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_mutator.call_count == 1


def test_call_order_score_before_analysis():
    """Analysis provider receives the ScoringResult from the score provider."""
    spec = _make_spec()
    sr = _make_scoring_result(score=77.7)
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_analyser.received_scoring_result is sr


def test_call_order_analysis_before_plan():
    """Plan provider receives the AnalysisReport from the analysis provider."""
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest())

    assert fake_planner.received_analysis is report


def test_injected_scorer_benchmark_kwargs_forwarded():
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    orch.run_cycle(spec, _make_backtest(), benchmark_symbol="QQQ", benchmark_return_pct=55.0)

    assert fake_scorer.last_kwargs["benchmark_symbol"] == "QQQ"
    assert fake_scorer.last_kwargs["benchmark_return_pct"] == pytest.approx(55.0)


def test_result_contains_injected_artifacts():
    spec = _make_spec()
    sr = _make_scoring_result(score=77.7)
    fake_scorer = _FakeScoreProvider(sr)
    report = _make_analysis_report(spec)
    fake_analyser = _FakeAnalysisProvider(report)
    plan = _make_improvement_plan(spec)
    fake_planner = _FakeImprovementPlanProvider(plan)
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(
        score_provider=fake_scorer,
        analysis_provider=fake_analyser,
        improvement_plan_provider=fake_planner,
        mutation_provider=fake_mutator,
    )
    result = orch.run_cycle(spec, _make_backtest())

    assert result.scoring_result is sr
    assert result.analysis_report is report
    assert result.improvement_plan is plan
    assert result.mutation_result is mut_result
    assert result.mutated_spec is mut_result.mutated_spec


def test_partial_injection_only_scorer():
    """Injecting only the scorer; others remain default."""
    spec = _make_spec()
    sr = _make_scoring_result()
    fake_scorer = _FakeScoreProvider(sr)

    orch = ImprovementCycleOrchestrator(score_provider=fake_scorer)
    result = orch.run_cycle(spec, _make_backtest())

    assert fake_scorer.call_count == 1
    assert isinstance(result, ImprovementCycleResult)
    assert result.scoring_result is sr


def test_partial_injection_only_mutator():
    """Injecting only the mutator; others remain default."""
    spec = _make_spec()
    mut_result = _build_fake_mutation_result(spec)
    fake_mutator = _FakeMutationProvider(mut_result)

    orch = ImprovementCycleOrchestrator(mutation_provider=fake_mutator)
    result = orch.run_cycle(spec, _make_backtest())

    assert fake_mutator.call_count == 1
    assert result.mutation_result is mut_result


# ---------------------------------------------------------------------------
# Default behavior preservation (no injection)
# ---------------------------------------------------------------------------


def test_default_orchestrator_still_passes_existing_tests():
    spec = _make_spec()
    bt = _make_backtest()
    result = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    assert isinstance(result, ImprovementCycleResult)
    assert result.scoring_result.passed is False
    assert result.mutated_spec.stop_loss_pct == pytest.approx(-0.08)


def test_default_orchestrator_deterministic():
    spec = _make_spec()
    bt = _make_backtest()
    r1 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    r2 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    assert r1.scoring_result.score == r2.scoring_result.score
    assert [c.field_path for c in r1.improvement_plan.changes] == [
        c.field_path for c in r2.improvement_plan.changes
    ]


# ---------------------------------------------------------------------------
# BacktestRunner smoke test (not injected into orchestrator)
# ---------------------------------------------------------------------------


def test_backtest_runner_can_be_called():
    bt = _make_backtest()
    runner = _FakeBacktestRunner(bt)
    result = runner.run(_make_spec())
    assert result is bt
    assert runner.call_count == 1
