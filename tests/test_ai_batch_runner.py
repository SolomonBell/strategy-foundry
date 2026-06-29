"""Tests for src/llm/ai_batch_runner.py — AIBatchResearchRunner.

Tests verify:
  - count < 1 raises ValueError with a clear message
  - run_batch executes exactly count runs
  - items are indexed 0..count-1 in order
  - valid and invalid results are collected separately
  - one run raising does not abort the batch
  - exception items carry error messages and are invalid
  - best_item is the highest-scoring valid item
  - best_item is None when all runs are invalid
  - score is extracted from experiment_result.improvement_cycle_result.scoring_result
  - strategy_id is populated for valid runs
  - warnings from each run are preserved in items and in AIBatchRunResult.warnings
  - benchmark_symbol and benchmark_return are forwarded to every run
  - serialization round-trip is stable for AIBatchRunItem and AIBatchRunResult
  - repeated runs are deterministic with fixed test doubles
  - no network calls are made
"""

from __future__ import annotations

import json
import socket

import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.experiments.experiment_runner import ExperimentRunner
from src.llm.ai_batch_runner import (
    AIBatchResearchRunner,
    AIBatchRunItem,
    AIBatchRunResult,
    _DIVERSITY_INSTRUCTION,
    _extract_score,
)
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
# Strategy candidate JSON — valid, complete StrategySpec
# ---------------------------------------------------------------------------

_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-batch-test-001",
        "name": "momentum-batch-v1",
        "description": "A momentum strategy for batch testing.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight, max 20% per position.",
        "max_position_pct": 0.20,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "momentum_12m", "description": "12-month price return", "lookback": 252}
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "monthly",
    },
    "assumptions": ["daily data available"],
    "risks": ["momentum crash risk"],
})


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _FixedLLMProvider(LLMProvider):
    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


class _FixedBacktestRunner(BacktestRunner):
    def __init__(
        self,
        *,
        cagr: float = 8.0,
        sharpe: float = 0.9,
        drawdown: float = 15.0,
        warnings: list[str] | None = None,
    ) -> None:
        self._cagr = cagr
        self._sharpe = sharpe
        self._drawdown = drawdown
        self._warnings = list(warnings or [])

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return BacktestExecutionResult(
            engine_name="fake",
            strategy_name=spec.name,
            status=BacktestStatus.COMPLETED,
            metrics={
                "total_trades": 20.0,
                "cagr_pct": self._cagr,
                "sharpe_ratio": self._sharpe,
                "max_drawdown_pct": self._drawdown,
                "net_profit_pct": self._cagr * 5.0,
            },
            warnings=list(self._warnings),
        )


class _CannedAIExperimentRunner:
    """Returns results from a pre-built list in sequence.

    If an element is an Exception instance the run() call raises it instead
    of returning it.  Wraps when the index exceeds the list length.
    """

    def __init__(self, results: list) -> None:
        self._results = results
        self.calls: list[dict] = []

    def run(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        constraints=None,
        prior_failures=None,
        benchmark_symbol=None,
        benchmark_return=None,
    ) -> AIExperimentRunResult:
        self.calls.append(
            {
                "universe": universe,
                "prior_failures": list(prior_failures) if prior_failures is not None else None,
                "benchmark_symbol": benchmark_symbol,
                "benchmark_return": benchmark_return,
            }
        )
        idx = (len(self.calls) - 1) % len(self._results)
        entry = self._results[idx]
        if isinstance(entry, Exception):
            raise entry
        return entry


# ---------------------------------------------------------------------------
# Factory helpers — AI stack
# ---------------------------------------------------------------------------


def _default_corpus() -> ResearchCorpus:
    c = ResearchCorpus()
    c.add(
        ResearchDocument(
            title="Momentum Revisited",
            document_type=ResearchDocumentType.ACADEMIC_PAPER,
            source="arXiv:2301.00001",
            content="Momentum strategies in large-cap equities.",
            symbols=["SPY"],
        )
    )
    return c


def _valid_ai_runner(
    *,
    cagr: float = 8.0,
    sharpe: float = 0.9,
    drawdown: float = 15.0,
    warnings: list[str] | None = None,
) -> AIExperimentRunner:
    """Real AIExperimentRunner wired to a fixed LLM provider and fake backtest."""
    hyp = AIHypothesisService(
        task_service=LLMTaskService(provider=MockLLMProvider())
    )
    strat = AIStrategyGenerationService(
        task_service=LLMTaskService(provider=_FixedLLMProvider(_VALID_STRATEGY_JSON))
    )
    pipeline = AIResearchPipeline(hypothesis_service=hyp, strategy_service=strat)
    exp = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(
            cagr=cagr, sharpe=sharpe, drawdown=drawdown, warnings=warnings
        )
    )
    return AIExperimentRunner(research_pipeline=pipeline, experiment_runner=exp)


def _invalid_ai_runner() -> AIExperimentRunner:
    """Real AIExperimentRunner that always fails research validation (MockLLM strategy)."""
    hyp = AIHypothesisService(
        task_service=LLMTaskService(provider=MockLLMProvider())
    )
    strat = AIStrategyGenerationService(
        task_service=LLMTaskService(provider=MockLLMProvider())
    )
    pipeline = AIResearchPipeline(hypothesis_service=hyp, strategy_service=strat)
    exp = ExperimentRunner(backtest_runner=_FixedBacktestRunner())
    return AIExperimentRunner(research_pipeline=pipeline, experiment_runner=exp)


def _build_valid_result(
    *, cagr: float = 8.0, sharpe: float = 0.9, drawdown: float = 15.0,
    warnings: list[str] | None = None,
) -> AIExperimentRunResult:
    return _valid_ai_runner(cagr=cagr, sharpe=sharpe, drawdown=drawdown, warnings=warnings).run(
        _default_corpus(), universe=["SPY"]
    )


def _build_invalid_result() -> AIExperimentRunResult:
    return _invalid_ai_runner().run(_default_corpus(), universe=["SPY"])


def _make_batch_runner(
    results: list,
) -> tuple[AIBatchResearchRunner, _CannedAIExperimentRunner]:
    canned: _CannedAIExperimentRunner = _CannedAIExperimentRunner(results)
    batch = AIBatchResearchRunner(ai_experiment_runner=canned)  # type: ignore[arg-type]
    return batch, canned


# ---------------------------------------------------------------------------
# count validation
# ---------------------------------------------------------------------------


def test_count_zero_raises_value_error():
    batch = AIBatchResearchRunner(ai_experiment_runner=_valid_ai_runner())
    with pytest.raises(ValueError):
        batch.run_batch(_default_corpus(), universe=["SPY"], count=0)


def test_count_negative_raises_value_error():
    batch = AIBatchResearchRunner(ai_experiment_runner=_valid_ai_runner())
    with pytest.raises(ValueError):
        batch.run_batch(_default_corpus(), universe=["SPY"], count=-1)


def test_count_zero_error_message_mentions_count():
    batch = AIBatchResearchRunner(ai_experiment_runner=_valid_ai_runner())
    with pytest.raises(ValueError, match="count"):
        batch.run_batch(_default_corpus(), universe=["SPY"], count=0)


# ---------------------------------------------------------------------------
# Run count and index ordering
# ---------------------------------------------------------------------------


def test_run_count_one_produces_one_item():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert len(result.items) == 1


def test_run_count_three_produces_three_items():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert len(result.items) == 3


def test_items_are_indexed_zero_based():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert [it.index for it in result.items] == [0, 1, 2]


def test_items_preserve_original_order():
    valid = _build_valid_result()
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([valid, invalid, valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.items[0].valid is True
    assert result.items[1].valid is False
    assert result.items[2].valid is True


def test_canned_runner_called_count_times():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=4)
    assert len(canned.calls) == 4


# ---------------------------------------------------------------------------
# Valid / invalid counts
# ---------------------------------------------------------------------------


def test_all_valid_valid_count():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.valid_count == 3


def test_all_valid_invalid_count_is_zero():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.invalid_count == 0


def test_all_invalid_valid_count_is_zero():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.valid_count == 0


def test_all_invalid_invalid_count():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.invalid_count == 3


def test_mixed_valid_invalid_counts():
    valid = _build_valid_result()
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([valid, invalid, valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.valid_count == 2
    assert result.invalid_count == 1


def test_valid_plus_invalid_equals_total():
    valid = _build_valid_result()
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([valid, invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=4)
    assert result.valid_count + result.invalid_count == 4


# ---------------------------------------------------------------------------
# Score extraction
# ---------------------------------------------------------------------------


def test_valid_item_has_score():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].score is not None


def test_valid_item_score_is_float():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert isinstance(result.items[0].score, float)


def test_invalid_item_score_is_none():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].score is None


def test_extract_score_returns_none_for_invalid_result():
    invalid = _build_invalid_result()
    assert _extract_score(invalid) is None


def test_extract_score_returns_float_for_valid_result():
    valid = _build_valid_result()
    score = _extract_score(valid)
    assert isinstance(score, float)


def test_score_matches_scoring_result():
    valid = _build_valid_result()
    expected = valid.experiment_result.improvement_cycle_result.scoring_result.score
    score = _extract_score(valid)
    assert score == expected


# ---------------------------------------------------------------------------
# strategy_id
# ---------------------------------------------------------------------------


def test_valid_item_has_strategy_id():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].strategy_id is not None


def test_valid_item_strategy_id_matches_spec():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].strategy_id == valid.strategy_spec.id


def test_invalid_item_strategy_id_is_none():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].strategy_id is None


# ---------------------------------------------------------------------------
# best_item selection
# ---------------------------------------------------------------------------


def test_best_item_none_when_all_invalid():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert result.best_item is None


def test_best_item_set_when_valid_result_exists():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.best_item is not None


def test_best_item_is_valid():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.best_item.valid is True


def test_best_item_has_highest_score_of_two_valid():
    low = _build_valid_result(cagr=1.0, sharpe=0.05, drawdown=40.0)
    high = _build_valid_result(cagr=25.0, sharpe=2.0, drawdown=5.0)
    low_score = _extract_score(low)
    high_score = _extract_score(high)
    assert high_score is not None and low_score is not None
    assert high_score > low_score, (
        f"test assumption failed: high score ({high_score}) must exceed low ({low_score})"
    )

    batch, _ = _make_batch_runner([low, high])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert result.best_item is not None
    assert result.best_item.score == high_score


def test_best_item_highest_score_with_mixed_validity():
    low = _build_valid_result(cagr=1.0, sharpe=0.05, drawdown=40.0)
    high = _build_valid_result(cagr=25.0, sharpe=2.0, drawdown=5.0)
    invalid = _build_invalid_result()
    high_score = _extract_score(high)

    batch, _ = _make_batch_runner([low, invalid, high])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert result.best_item is not None
    assert result.best_item.score == high_score


# ---------------------------------------------------------------------------
# Failure handling — one run raising does not abort the batch
# ---------------------------------------------------------------------------


def test_exception_run_does_not_stop_batch():
    valid = _build_valid_result()
    exc = RuntimeError("simulated run failure")
    batch, _ = _make_batch_runner([exc, valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert len(result.items) == 2


def test_exception_item_is_invalid():
    exc = RuntimeError("simulated run failure")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].valid is False


def test_exception_item_has_error_message():
    exc = RuntimeError("simulated run failure")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert len(result.items[0].errors) > 0


def test_exception_item_error_mentions_run_index():
    exc = RuntimeError("boom")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    error_text = " ".join(result.items[0].errors)
    assert "0" in error_text


def test_exception_item_error_mentions_exception():
    exc = RuntimeError("descriptive failure message")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    error_text = " ".join(result.items[0].errors)
    assert "descriptive failure message" in error_text


def test_exception_item_result_is_none():
    exc = RuntimeError("boom")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].result is None


def test_exception_item_score_is_none():
    exc = RuntimeError("boom")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert result.items[0].score is None


def test_valid_results_after_exception_are_collected():
    valid = _build_valid_result()
    exc = RuntimeError("boom")
    batch, _ = _make_batch_runner([exc, valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert result.valid_count == 1
    assert result.items[1].valid is True


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_per_run_warnings_in_item():
    valid_with_warn = _build_valid_result(warnings=["backtest-warning"])
    batch, _ = _make_batch_runner([valid_with_warn])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    assert any("backtest-warning" in w for w in result.items[0].warnings)


def test_batch_warnings_contain_all_run_warnings():
    valid_with_warn = _build_valid_result(warnings=["backtest-warning"])
    batch, _ = _make_batch_runner([valid_with_warn])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    backtest_warns = [w for w in result.warnings if "backtest-warning" in w]
    assert len(backtest_warns) == 2  # one per run


def test_exception_run_adds_no_warnings_to_batch():
    exc = RuntimeError("boom")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    # exception item has no warnings (errors only)
    assert result.items[0].warnings == []


# ---------------------------------------------------------------------------
# Benchmark args forwarding
# ---------------------------------------------------------------------------


def test_benchmark_symbol_forwarded():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=1, benchmark_symbol="QQQ")
    assert canned.calls[0]["benchmark_symbol"] == "QQQ"


def test_benchmark_return_forwarded():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=1, benchmark_return=42.5)
    assert canned.calls[0]["benchmark_return"] == 42.5


def test_benchmark_args_forwarded_to_all_runs():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(
        _default_corpus(),
        universe=["SPY"],
        count=3,
        benchmark_symbol="SPY",
        benchmark_return=10.0,
    )
    for call in canned.calls:
        assert call["benchmark_symbol"] == "SPY"
        assert call["benchmark_return"] == 10.0


# ---------------------------------------------------------------------------
# Serialization — AIBatchRunItem
# ---------------------------------------------------------------------------


def test_batch_item_to_dict_contains_required_keys():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    d = result.items[0].to_dict()
    for key in ("index", "result", "valid", "score", "strategy_id", "errors", "warnings"):
        assert key in d, f"key {key!r} missing from AIBatchRunItem.to_dict()"


def test_batch_item_round_trip_valid():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    item = result.items[0]
    restored = AIBatchRunItem.from_dict(item.to_dict())
    assert restored.index == item.index
    assert restored.valid == item.valid
    assert restored.score == item.score
    assert restored.strategy_id == item.strategy_id
    assert restored.errors == item.errors
    assert restored.warnings == item.warnings


def test_batch_item_round_trip_invalid():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    item = result.items[0]
    restored = AIBatchRunItem.from_dict(item.to_dict())
    assert restored.index == item.index
    assert restored.valid is False
    assert restored.score is None
    assert restored.strategy_id is None


def test_batch_item_round_trip_exception_item():
    exc = RuntimeError("test boom")
    batch, _ = _make_batch_runner([exc])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    item = result.items[0]
    restored = AIBatchRunItem.from_dict(item.to_dict())
    assert restored.result is None
    assert restored.valid is False
    assert len(restored.errors) > 0


# ---------------------------------------------------------------------------
# Serialization — AIBatchRunResult
# ---------------------------------------------------------------------------


def test_batch_result_to_dict_contains_required_keys():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    d = result.to_dict()
    for key in ("items", "valid_count", "invalid_count", "best_item", "warnings"):
        assert key in d, f"key {key!r} missing from AIBatchRunResult.to_dict()"


def test_batch_result_round_trip_valid():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    restored = AIBatchRunResult.from_dict(result.to_dict())
    assert restored.valid_count == result.valid_count
    assert restored.invalid_count == result.invalid_count
    assert len(restored.items) == len(result.items)
    assert restored.best_item is not None
    assert restored.best_item.score == result.best_item.score


def test_batch_result_round_trip_all_invalid():
    invalid = _build_invalid_result()
    batch, _ = _make_batch_runner([invalid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    restored = AIBatchRunResult.from_dict(result.to_dict())
    assert restored.best_item is None
    assert restored.valid_count == 0


def test_batch_result_to_dict_is_json_serializable():
    valid = _build_valid_result()
    batch, _ = _make_batch_runner([valid])
    result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
    raw = json.dumps(result.to_dict())
    assert isinstance(raw, str)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_with_fixed_provider():
    valid = _build_valid_result()
    batch1, _ = _make_batch_runner([valid])
    batch2, _ = _make_batch_runner([valid])
    r1 = batch1.run_batch(_default_corpus(), universe=["SPY"], count=2)
    r2 = batch2.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert r1.valid_count == r2.valid_count
    assert r1.invalid_count == r2.invalid_count
    assert r1.best_item.score == r2.best_item.score


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls():
    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call in test")

    socket.socket = _BlockSocket
    try:
        valid = _build_valid_result()
        batch, _ = _make_batch_runner([valid])
        result = batch.run_batch(_default_corpus(), universe=["SPY"], count=1)
        assert result.valid_count == 1
    finally:
        socket.socket = original


# ---------------------------------------------------------------------------
# Diversity — prior_failures forwarding
# ---------------------------------------------------------------------------


def test_diversity_first_run_gets_user_prior_failures():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(
        _default_corpus(), universe=["SPY"], count=2, prior_failures=["user-fail-1"]
    )
    assert canned.calls[0]["prior_failures"] == ["user-fail-1"]


def test_diversity_first_run_gets_none_when_no_user_prior_failures():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    assert canned.calls[0]["prior_failures"] is None


def test_diversity_second_run_includes_strategy_name():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    assert pf is not None
    assert any("momentum-batch-v1" in s for s in pf)


def test_diversity_second_run_avoids_strategy_name_label():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    assert any("Avoid repeating strategy name" in s for s in pf)


def test_diversity_second_run_includes_hypothesis():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    assert pf is not None
    assert any("Avoid repeating hypothesis" in s for s in pf)


def test_diversity_second_run_includes_generic_instruction():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    assert any(_DIVERSITY_INSTRUCTION in s for s in pf)


def test_diversity_user_prior_failures_preserved_in_later_runs():
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(
        _default_corpus(), universe=["SPY"], count=2, prior_failures=["user-fail-1"]
    )
    pf = canned.calls[1]["prior_failures"]
    assert "user-fail-1" in pf


def test_diversity_invalid_run_hypothesis_added_to_context():
    # Invalid run still generates a hypothesis; later runs should avoid it.
    invalid = _build_invalid_result()
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([invalid, valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    assert pf is not None
    assert any("Avoid repeating hypothesis" in s for s in pf)


def test_diversity_invalid_run_strategy_name_not_added():
    # Invalid run has no validated StrategySpec — its name must not appear in context.
    invalid = _build_invalid_result()
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([invalid, valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    # If a strategy name entry appears at all it belongs to the *valid* result from
    # a prior run — not an invalid one (since invalid has no strategy_spec).
    # Run 0 here is *invalid*, so no strategy name should exist yet.
    assert pf is None or not any("Avoid repeating strategy name" in s for s in (pf or []))


def test_diversity_exception_run_does_not_add_to_context():
    exc = RuntimeError("boom")
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([exc, valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=2)
    pf = canned.calls[1]["prior_failures"]
    # Exception items have no result — diversity context must be empty → no diversity entries.
    assert pf is None or pf == []


def test_diversity_third_run_includes_second_run_strategy_name():
    # With 3 runs using the same valid result, run 2's prior_failures must mention
    # the strategy name (de-duplicated — it appears once even though two runs produced it).
    valid = _build_valid_result()
    batch, canned = _make_batch_runner([valid])
    batch.run_batch(_default_corpus(), universe=["SPY"], count=3)
    pf2 = canned.calls[2]["prior_failures"]
    name_entries = [s for s in pf2 if "Avoid repeating strategy name" in s]
    assert len(name_entries) == 1  # de-duplicated


def test_diversity_repeated_runs_are_deterministic():
    valid = _build_valid_result()
    batch1, canned1 = _make_batch_runner([valid])
    batch2, canned2 = _make_batch_runner([valid])
    batch1.run_batch(_default_corpus(), universe=["SPY"], count=3)
    batch2.run_batch(_default_corpus(), universe=["SPY"], count=3)
    assert canned1.calls[1]["prior_failures"] == canned2.calls[1]["prior_failures"]
    assert canned1.calls[2]["prior_failures"] == canned2.calls[2]["prior_failures"]
