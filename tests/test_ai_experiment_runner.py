"""Tests for src/llm/ai_experiment_runner.py — AIExperimentRunner.

Tests verify:
  - valid AI pipeline calls ExperimentRunner exactly once
  - invalid AI pipeline skips ExperimentRunner entirely
  - benchmark_symbol and benchmark_return are forwarded to ExperimentRunner
  - warnings from research and experiment stages are combined in order
  - research pipeline errors are preserved when invalid
  - strategy_spec is None when invalid, StrategySpec when valid
  - experiment_result is None when invalid, ExperimentRunResult when valid
  - serialization round-trip is stable for both valid and invalid paths
  - repeated runs are deterministic with fixed providers
  - the runner works with any LLMProvider via the injected pipeline
"""

from __future__ import annotations

import json

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.experiments.experiment_runner import ExperimentRunResult, ExperimentRunner
from src.llm.ai_experiment_runner import AIExperimentRunResult, AIExperimentRunner
from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.ai_research_pipeline import AIResearchPipeline
from src.llm.ai_strategy_service import AIStrategyGenerationService
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.pipeline.interfaces import BacktestRunner
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType


# ---------------------------------------------------------------------------
# Strategy layer fixture — complete valid spec JSON
# ---------------------------------------------------------------------------

_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "momentum-v1",
        "description": "A momentum strategy based on 12-month returns.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight, max 5% per position.",
        "max_position_pct": 0.05,
        "stop_loss_pct": -0.10,
        "signals": [{"name": "momentum", "description": "12-month return", "lookback": 252}],
        "benchmark": "SPY",
    },
    "assumptions": ["daily data available"],
    "risks": ["regime change may affect results"],
})


# ---------------------------------------------------------------------------
# Test doubles — LLM providers
# ---------------------------------------------------------------------------


class _FixedLLMProvider(LLMProvider):
    """Returns a fixed content string for any request."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


# ---------------------------------------------------------------------------
# Test doubles — backtest layer
# ---------------------------------------------------------------------------


def _make_backtest_result(
    warnings: list[str] | None = None,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake",
        strategy_name="momentum-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 10.0,
            "cagr_pct": 8.0,
            "sharpe_ratio": 0.9,
            "max_drawdown_pct": 15.0,
            "net_profit_pct": 40.0,
        },
        warnings=warnings or [],
    )


class _FixedBacktestRunner(BacktestRunner):
    """Returns a canned BacktestExecutionResult; records last call."""

    def __init__(self, result: BacktestExecutionResult) -> None:
        self._result = result
        self.call_count: int = 0
        self.last_spec: StrategySpec | None = None
        self.last_kwargs: dict = {}

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        self.call_count += 1
        self.last_spec = spec
        return self._result


class _SpyExperimentRunner:
    """Wraps ExperimentRunner and records every run() call."""

    def __init__(self, inner: ExperimentRunner) -> None:
        self._inner = inner
        self.call_count: int = 0
        self.last_spec: StrategySpec | None = None
        self.last_benchmark_symbol: str | None = None
        self.last_benchmark_return: float | None = None

    def run(
        self,
        spec: StrategySpec,
        *,
        benchmark_symbol: str | None = None,
        benchmark_return: float | None = None,
    ) -> ExperimentRunResult:
        self.call_count += 1
        self.last_spec = spec
        self.last_benchmark_symbol = benchmark_symbol
        self.last_benchmark_return = benchmark_return
        return self._inner.run(
            spec,
            benchmark_symbol=benchmark_symbol,
            benchmark_return=benchmark_return,
        )


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _mock_hypothesis_service() -> AIHypothesisService:
    return AIHypothesisService(task_service=LLMTaskService(provider=MockLLMProvider()))


def _valid_strategy_service() -> AIStrategyGenerationService:
    return AIStrategyGenerationService(
        task_service=LLMTaskService(provider=_FixedLLMProvider(_VALID_STRATEGY_JSON))
    )


def _mock_strategy_service() -> AIStrategyGenerationService:
    return AIStrategyGenerationService(
        task_service=LLMTaskService(provider=MockLLMProvider())
    )


def _valid_pipeline() -> AIResearchPipeline:
    return AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_valid_strategy_service(),
    )


def _mock_pipeline() -> AIResearchPipeline:
    """Both services use MockLLMProvider — strategy candidate is incomplete → invalid."""
    return AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_mock_strategy_service(),
    )


def _mock_experiment_runner(
    warnings: list[str] | None = None,
) -> ExperimentRunner:
    return ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result(warnings=warnings))
    )


def _valid_ai_runner(
    exp_runner: ExperimentRunner | None = None,
) -> AIExperimentRunner:
    return AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=exp_runner if exp_runner is not None else _mock_experiment_runner(),
    )


def _invalid_ai_runner(
    exp_runner: ExperimentRunner | None = None,
) -> AIExperimentRunner:
    return AIExperimentRunner(
        research_pipeline=_mock_pipeline(),
        experiment_runner=exp_runner if exp_runner is not None else _mock_experiment_runner(),
    )


def _default_corpus() -> ResearchCorpus:
    c = ResearchCorpus()
    c.add(ResearchDocument(
        title="Momentum Revisited",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="arXiv:2301.00001",
        content="Momentum strategies in large-cap equities.",
        symbols=["SPY"],
    ))
    return c


# ---------------------------------------------------------------------------
# AIExperimentRunResult — construction and types
# ---------------------------------------------------------------------------


def test_runner_returns_result_type():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIExperimentRunResult)


def test_result_stores_research_result():
    from src.llm.ai_research_pipeline import AIResearchPipelineResult
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.research_result, AIResearchPipelineResult)


def test_result_stores_experiment_result_when_valid():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.experiment_result, ExperimentRunResult)


def test_experiment_result_is_none_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.experiment_result is None


def test_result_errors_is_list():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.errors, list)


def test_result_warnings_is_list():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# valid property
# ---------------------------------------------------------------------------


def test_valid_true_when_research_pipeline_succeeds():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.valid is True


def test_valid_false_when_research_pipeline_fails():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.valid is False


def test_valid_matches_research_result():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.valid == result.research_result.valid


# ---------------------------------------------------------------------------
# strategy_spec field
# ---------------------------------------------------------------------------


def test_strategy_spec_is_strategy_spec_when_valid():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.strategy_spec, StrategySpec)


def test_strategy_spec_name_matches_fixture():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.strategy_spec.name == "momentum-v1"


def test_strategy_spec_is_none_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.strategy_spec is None


# ---------------------------------------------------------------------------
# ExperimentRunner call gating
# ---------------------------------------------------------------------------


def test_experiment_runner_called_when_valid():
    fake_runner = _FixedBacktestRunner(_make_backtest_result())
    exp_runner = ExperimentRunner(backtest_runner=fake_runner)
    runner = _valid_ai_runner(exp_runner=exp_runner)
    runner.run(_default_corpus(), universe=["SPY"])
    assert fake_runner.call_count == 1


def test_experiment_runner_not_called_when_invalid():
    fake_runner = _FixedBacktestRunner(_make_backtest_result())
    exp_runner = ExperimentRunner(backtest_runner=fake_runner)
    runner = _invalid_ai_runner(exp_runner=exp_runner)
    runner.run(_default_corpus(), universe=["SPY"])
    assert fake_runner.call_count == 0


def test_experiment_runner_receives_strategy_spec():
    fake_runner = _FixedBacktestRunner(_make_backtest_result())
    exp_runner = ExperimentRunner(backtest_runner=fake_runner)
    runner = _valid_ai_runner(exp_runner=exp_runner)
    result = runner.run(_default_corpus(), universe=["SPY"])
    assert fake_runner.last_spec is not None
    assert fake_runner.last_spec.name == result.strategy_spec.name


# ---------------------------------------------------------------------------
# Benchmark args forwarding
# ---------------------------------------------------------------------------


def test_benchmark_symbol_forwarded_to_experiment_runner():
    spy = _SpyExperimentRunner(_mock_experiment_runner())
    runner = AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=spy,  # type: ignore[arg-type]
    )
    runner.run(_default_corpus(), universe=["SPY"], benchmark_symbol="SPY")
    assert spy.last_benchmark_symbol == "SPY"


def test_benchmark_return_forwarded_to_experiment_runner():
    spy = _SpyExperimentRunner(_mock_experiment_runner())
    runner = AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=spy,  # type: ignore[arg-type]
    )
    runner.run(_default_corpus(), universe=["SPY"], benchmark_return=46.0)
    assert spy.last_benchmark_return == 46.0


def test_none_benchmark_args_forwarded_as_none():
    spy = _SpyExperimentRunner(_mock_experiment_runner())
    runner = AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=spy,  # type: ignore[arg-type]
    )
    runner.run(_default_corpus(), universe=["SPY"])
    assert spy.last_benchmark_symbol is None
    assert spy.last_benchmark_return is None


def test_benchmark_args_not_forwarded_when_invalid():
    spy = _SpyExperimentRunner(_mock_experiment_runner())
    runner = AIExperimentRunner(
        research_pipeline=_mock_pipeline(),
        experiment_runner=spy,  # type: ignore[arg-type]
    )
    runner.run(_default_corpus(), universe=["SPY"], benchmark_symbol="SPY")
    assert spy.call_count == 0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_errors_empty_when_valid():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.errors == []


def test_errors_present_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert len(result.errors) > 0


def test_errors_match_research_result_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.errors == result.research_result.errors


def test_errors_are_strings():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert all(isinstance(e, str) for e in result.errors)


# ---------------------------------------------------------------------------
# Warnings — combined from research and experiment stages
# ---------------------------------------------------------------------------


def test_no_research_warnings_for_complete_corpus():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.research_result.warnings == []


def test_research_warnings_appear_in_pipeline_result():
    corpus = ResearchCorpus()  # empty → hypothesis warning
    result = _valid_ai_runner().run(corpus, universe=["SPY"])
    assert any("empty" in w.lower() for w in result.warnings)


def test_experiment_warnings_appear_in_result():
    bt_result = _make_backtest_result(warnings=["Low trade count"])
    exp_runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt_result))
    runner = _valid_ai_runner(exp_runner=exp_runner)
    result = runner.run(_default_corpus(), universe=["SPY"])
    assert any("Low trade count" in w for w in result.warnings)


def test_research_warnings_precede_experiment_warnings():
    corpus = ResearchCorpus()  # triggers hypothesis warning
    bt_result = _make_backtest_result(warnings=["backtest-warning"])
    exp_runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt_result))
    runner = AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=exp_runner,
    )
    result = runner.run(corpus, universe=["SPY"])
    research_warnings = result.research_result.warnings
    exp_warnings = result.experiment_result.warnings
    assert result.warnings == research_warnings + exp_warnings


def test_warnings_only_from_research_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.warnings == result.research_result.warnings


# ---------------------------------------------------------------------------
# AIExperimentRunResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_keys():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    d = result.to_dict()
    for key in ("research_result", "experiment_result", "strategy_spec", "errors", "warnings"):
        assert key in d, f"Missing key: {key}"


def test_to_dict_research_result_is_dict():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["research_result"], dict)


def test_to_dict_experiment_result_is_dict_when_valid():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["experiment_result"], dict)


def test_to_dict_experiment_result_is_none_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.to_dict()["experiment_result"] is None


def test_to_dict_strategy_spec_is_dict_when_valid():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["strategy_spec"], dict)


def test_to_dict_strategy_spec_is_none_when_invalid():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert result.to_dict()["strategy_spec"] is None


# ---------------------------------------------------------------------------
# AIExperimentRunResult — from_dict round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_valid():
    original = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert restored.valid is True
    assert restored.strategy_spec is not None
    assert restored.experiment_result is not None
    assert restored.errors == []


def test_from_dict_round_trip_invalid():
    original = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert restored.valid is False
    assert restored.strategy_spec is None
    assert restored.experiment_result is None
    assert len(restored.errors) > 0


def test_from_dict_round_trip_preserves_strategy_spec_name():
    original = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert restored.strategy_spec.name == original.strategy_spec.name


def test_from_dict_round_trip_preserves_errors():
    original = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert restored.errors == original.errors


def test_from_dict_round_trip_preserves_warnings():
    corpus = ResearchCorpus()
    original = _valid_ai_runner().run(corpus, universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert restored.warnings == original.warnings


def test_from_dict_round_trip_preserves_mutated_spec_name():
    original = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    restored = AIExperimentRunResult.from_dict(original.to_dict())
    assert (
        restored.experiment_result.mutated_spec.name
        == original.experiment_result.mutated_spec.name
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_valid_runs():
    runner = _valid_ai_runner()
    corpus = _default_corpus()
    r1 = runner.run(corpus, universe=["SPY"])
    r2 = runner.run(corpus, universe=["SPY"])
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors
    assert r1.strategy_spec.name == r2.strategy_spec.name


def test_deterministic_invalid_runs():
    runner = _invalid_ai_runner()
    corpus = _default_corpus()
    r1 = runner.run(corpus, universe=["SPY"])
    r2 = runner.run(corpus, universe=["SPY"])
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors


def test_deterministic_warnings():
    runner = _valid_ai_runner()
    corpus = _default_corpus()
    r1 = runner.run(corpus, universe=["SPY"])
    r2 = runner.run(corpus, universe=["SPY"])
    assert r1.warnings == r2.warnings


# ---------------------------------------------------------------------------
# Provider-agnostic behavior
# ---------------------------------------------------------------------------


def test_works_with_mock_provider_for_all_services():
    result = _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIExperimentRunResult)


def test_works_with_fixed_provider_for_strategy():
    result = _valid_ai_runner().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIExperimentRunResult)
    assert result.valid is True


def test_runner_can_be_constructed():
    runner = AIExperimentRunner(
        research_pipeline=_valid_pipeline(),
        experiment_runner=_mock_experiment_runner(),
    )
    assert runner is not None


# ---------------------------------------------------------------------------
# Input mutation safety
# ---------------------------------------------------------------------------


def test_universe_not_mutated_by_runner():
    u = ["SPY", "GLD"]
    _valid_ai_runner().run(_default_corpus(), universe=u)
    assert u == ["SPY", "GLD"]
