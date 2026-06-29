"""Tests for src/llm/batch_inspector.py — inspect_batch and helpers.

All tests are deterministic (no LLM calls, no network).  Where real
AIExperimentRunResult objects are needed the tests reuse the same full-stack
helpers from test_ai_batch_runner to keep behaviour grounded in reality.
"""

from __future__ import annotations

import json

import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.experiments.experiment_runner import ExperimentRunner
from src.llm.ai_batch_runner import AIBatchRunItem, AIBatchRunResult
from src.llm.ai_experiment_runner import AIExperimentRunResult, AIExperimentRunner
from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.ai_research_pipeline import AIResearchPipeline
from src.llm.ai_strategy_service import AIStrategyGenerationService
from src.llm.batch_inspector import (
    DiversityLevel,
    DiversityStats,
    _assess_diversity,
    _find_duplicates,
    _get_entry_rules,
    _get_exit_rules,
    _get_hypothesis,
    _get_signal_key,
    _get_strategy_name,
    _get_universe,
    _unique_nonempty,
    inspect_batch,
)
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.pipeline.interfaces import BacktestRunner
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType


# ---------------------------------------------------------------------------
# Shared test-double infrastructure (mirrors test_ai_batch_runner.py)
# ---------------------------------------------------------------------------

_VALID_STRATEGY_JSON_A: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-inspector-001",
        "name": "momentum-12m-v1",
        "description": "12-month momentum strategy.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight.",
        "max_position_pct": 0.20,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "momentum_12m", "description": "12-month price return", "lookback": 252}
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "monthly",
    },
    "assumptions": ["daily data available"],
    "risks": ["momentum crash"],
})

_VALID_STRATEGY_JSON_B: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-inspector-002",
        "name": "mean-reversion-20d-v1",
        "description": "20-day mean reversion strategy.",
        "universe": ["QQQ"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when price is 2 std devs below 20-day mean.",
        "exit_rules": "Sell when price reverts to 20-day mean.",
        "position_sizing": "Fixed 10% allocation.",
        "max_position_pct": 0.10,
        "stop_loss_pct": -0.05,
        "signals": [
            {"name": "zscore_20d", "description": "20-day z-score", "lookback": 20}
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": ["daily data available"],
    "risks": ["trend risk"],
})


class _FixedLLMProvider(LLMProvider):
    def __init__(self, strategy_json: str) -> None:
        self._strategy_json = strategy_json

    def complete(self, request: LLMRequest) -> LLMResponse:
        pt = request.metadata.get("prompt_type", "")
        if pt == "hypothesis_generation":
            return MockLLMProvider().complete(request)
        if pt == "strategy_generation":
            return LLMResponse(content=self._strategy_json, model="fixed")
        raise ValueError(f"Unknown prompt_type: {pt!r}")


class _FixedBacktestRunner(BacktestRunner):
    def __init__(self, *, cagr: float = 8.0, sharpe: float = 0.9, drawdown: float = 15.0) -> None:
        self._cagr = cagr
        self._sharpe = sharpe
        self._drawdown = drawdown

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
            warnings=[],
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


def _make_ai_runner(strategy_json: str, *, cagr: float = 8.0) -> AIExperimentRunner:
    task_svc = LLMTaskService(provider=_FixedLLMProvider(strategy_json))
    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(
            task_service=LLMTaskService(provider=MockLLMProvider())
        ),
        strategy_service=AIStrategyGenerationService(task_service=task_svc),
    )
    return AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=ExperimentRunner(backtest_runner=_FixedBacktestRunner(cagr=cagr)),
    )


def _valid_result_a(*, cagr: float = 8.0) -> AIExperimentRunResult:
    return _make_ai_runner(_VALID_STRATEGY_JSON_A, cagr=cagr).run(
        _default_corpus(), universe=["SPY"]
    )


def _valid_result_b() -> AIExperimentRunResult:
    return _make_ai_runner(_VALID_STRATEGY_JSON_B).run(
        _default_corpus(), universe=["QQQ"]
    )


def _invalid_result() -> AIExperimentRunResult:
    task_svc = LLMTaskService(provider=MockLLMProvider())
    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(task_service=task_svc),
        strategy_service=AIStrategyGenerationService(task_service=task_svc),
    )
    return AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=ExperimentRunner(backtest_runner=_FixedBacktestRunner()),
    ).run(_default_corpus(), universe=["SPY"])


def _make_item(
    index: int,
    result: AIExperimentRunResult | None,
    *,
    valid: bool,
    score: float | None,
) -> AIBatchRunItem:
    return AIBatchRunItem(
        index=index,
        result=result,
        valid=valid,
        score=score,
        strategy_id=(
            result.strategy_spec.id if result is not None and result.strategy_spec else None
        ),
        errors=[] if valid else ["invalid"],
        warnings=[],
    )


def _make_batch(items: list[AIBatchRunItem]) -> AIBatchRunResult:
    valid = [it for it in items if it.valid]
    best = max(valid, key=lambda it: it.score or 0.0) if valid else None
    return AIBatchRunResult(
        items=items,
        valid_count=len(valid),
        invalid_count=len(items) - len(valid),
        best_item=best,
    )


# ---------------------------------------------------------------------------
# _find_duplicates
# ---------------------------------------------------------------------------


def test_find_duplicates_empty():
    assert _find_duplicates([]) == []


def test_find_duplicates_no_duplicates():
    assert _find_duplicates(["a", "b", "c"]) == []


def test_find_duplicates_one_duplicate():
    assert _find_duplicates(["a", "b", "a"]) == ["a"]


def test_find_duplicates_multiple():
    result = _find_duplicates(["x", "y", "x", "y", "z"])
    assert set(result) == {"x", "y"}


def test_find_duplicates_ignores_empty_strings():
    assert _find_duplicates(["", ""]) == []


def test_find_duplicates_preserves_first_seen_order():
    result = _find_duplicates(["b", "a", "b", "a"])
    assert result == ["b", "a"]


# ---------------------------------------------------------------------------
# _unique_nonempty
# ---------------------------------------------------------------------------


def test_unique_nonempty_empty():
    assert _unique_nonempty([]) == []


def test_unique_nonempty_no_dupes():
    assert _unique_nonempty(["a", "b", "c"]) == ["a", "b", "c"]


def test_unique_nonempty_deduplicates():
    assert _unique_nonempty(["a", "b", "a"]) == ["a", "b"]


def test_unique_nonempty_ignores_empty():
    assert _unique_nonempty(["", "a", ""]) == ["a"]


def test_unique_nonempty_preserves_order():
    assert _unique_nonempty(["c", "a", "b", "a"]) == ["c", "a", "b"]


# ---------------------------------------------------------------------------
# Field extractors on exception items (result=None)
# ---------------------------------------------------------------------------


def test_get_hypothesis_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_hypothesis(item) == ""


def test_get_strategy_name_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_strategy_name(item) == ""


def test_get_entry_rules_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_entry_rules(item) == ""


def test_get_exit_rules_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_exit_rules(item) == ""


def test_get_universe_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_universe(item) == []


def test_get_signal_key_none_result():
    item = _make_item(0, None, valid=False, score=None)
    assert _get_signal_key(item) == ""


# ---------------------------------------------------------------------------
# Field extractors on valid results
# ---------------------------------------------------------------------------


def test_get_strategy_name_valid():
    result = _valid_result_a()
    item = _make_item(0, result, valid=True, score=50.0)
    assert _get_strategy_name(item) == "momentum-12m-v1"


def test_get_entry_rules_valid():
    result = _valid_result_a()
    item = _make_item(0, result, valid=True, score=50.0)
    assert "12-month return" in _get_entry_rules(item)


def test_get_universe_valid():
    result = _valid_result_a()
    item = _make_item(0, result, valid=True, score=50.0)
    assert _get_universe(item) == ["SPY"]


def test_get_signal_key_valid():
    result = _valid_result_a()
    item = _make_item(0, result, valid=True, score=50.0)
    key = _get_signal_key(item)
    assert "momentum_12m" in key
    assert "252" in key


def test_get_hypothesis_valid():
    result = _valid_result_a()
    item = _make_item(0, result, valid=True, score=50.0)
    hyp = _get_hypothesis(item)
    assert isinstance(hyp, str) and len(hyp) > 0


def test_get_hypothesis_invalid():
    result = _invalid_result()
    item = _make_item(0, result, valid=False, score=None)
    hyp = _get_hypothesis(item)
    assert isinstance(hyp, str) and len(hyp) > 0


# ---------------------------------------------------------------------------
# inspect_batch — empty batch
# ---------------------------------------------------------------------------


def test_empty_batch_returns_empty_rows():
    batch = _make_batch([])
    inspection = inspect_batch(batch)
    assert inspection.rows == []


def test_empty_batch_zero_counts():
    batch = _make_batch([])
    inspection = inspect_batch(batch)
    assert inspection.stats.total_count == 0
    assert inspection.stats.valid_count == 0


def test_empty_batch_no_scores():
    batch = _make_batch([])
    inspection = inspect_batch(batch)
    assert inspection.stats.average_score is None
    assert inspection.stats.best_score is None
    assert inspection.stats.worst_score is None


def test_empty_batch_assessment_is_low():
    batch = _make_batch([])
    inspection = inspect_batch(batch)
    assert inspection.assessment.level == DiversityLevel.LOW


# ---------------------------------------------------------------------------
# inspect_batch — all valid
# ---------------------------------------------------------------------------


def test_all_valid_row_count():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert len(inspection.rows) == 2


def test_all_valid_valid_count():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.valid_count == 2
    assert inspection.stats.invalid_count == 0


def test_all_valid_unique_names():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert len(inspection.stats.unique_strategy_names) == 2
    assert inspection.stats.duplicate_strategy_names == []


def test_all_valid_unique_signals():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.unique_signal_configs == 2


def test_all_valid_scores_computed():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=80.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.best_score == pytest.approx(80.0)
    assert inspection.stats.worst_score == pytest.approx(60.0)
    assert inspection.stats.average_score == pytest.approx(70.0)


def test_all_valid_different_strategies_not_low():
    # Both use MockLLMProvider for hypothesis → same hypothesis text → MEDIUM at worst.
    # Unique names, entry/exit rules, and signals guarantee it's not LOW.
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.assessment.level != DiversityLevel.LOW


# ---------------------------------------------------------------------------
# inspect_batch — mixed valid / invalid
# ---------------------------------------------------------------------------


def test_mixed_row_count():
    a = _valid_result_a()
    inv = _invalid_result()
    items = [
        _make_item(0, a, valid=True, score=55.0),
        _make_item(1, inv, valid=False, score=None),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert len(inspection.rows) == 2


def test_mixed_invalid_row_name():
    inv = _invalid_result()
    items = [_make_item(0, inv, valid=False, score=None)]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.rows[0].name == "(invalid)"


def test_mixed_valid_count():
    a = _valid_result_a()
    inv = _invalid_result()
    items = [
        _make_item(0, a, valid=True, score=55.0),
        _make_item(1, inv, valid=False, score=None),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.valid_count == 1
    assert inspection.stats.invalid_count == 1


def test_mixed_invalid_hypothesis_included_in_stats():
    # invalid items still produce hypotheses → should be reflected in all_hypotheses
    inv = _invalid_result()
    a = _valid_result_a()
    items = [
        _make_item(0, inv, valid=False, score=None),
        _make_item(1, a, valid=True, score=55.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert len(inspection.stats.all_hypotheses) >= 1


# ---------------------------------------------------------------------------
# inspect_batch — duplicate names
# ---------------------------------------------------------------------------


def test_duplicate_names_appear_in_stats():
    a1 = _valid_result_a()
    a2 = _valid_result_a()
    items = [
        _make_item(0, a1, valid=True, score=55.0),
        _make_item(1, a2, valid=True, score=60.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert "momentum-12m-v1" in inspection.stats.duplicate_strategy_names


def test_duplicate_names_lowers_assessment():
    a1 = _valid_result_a()
    a2 = _valid_result_a()
    items = [
        _make_item(0, a1, valid=True, score=55.0),
        _make_item(1, a2, valid=True, score=60.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.assessment.level in (DiversityLevel.MEDIUM, DiversityLevel.LOW)


# ---------------------------------------------------------------------------
# inspect_batch — duplicate hypotheses
# ---------------------------------------------------------------------------


def test_duplicate_hypotheses_appear_in_stats():
    # Both A results come from MockLLMProvider → same hypothesis
    a1 = _valid_result_a()
    a2 = _valid_result_a()
    items = [
        _make_item(0, a1, valid=True, score=55.0),
        _make_item(1, a2, valid=True, score=60.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert len(inspection.stats.duplicate_hypotheses) >= 1


# ---------------------------------------------------------------------------
# inspect_batch — duplicate signals
# ---------------------------------------------------------------------------


def test_duplicate_signals_detected():
    a1 = _valid_result_a()
    a2 = _valid_result_a()
    items = [
        _make_item(0, a1, valid=True, score=55.0),
        _make_item(1, a2, valid=True, score=60.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.unique_signal_configs < 2


def test_unique_signals_detected():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=55.0),
        _make_item(1, b, valid=True, score=60.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.stats.unique_signal_configs == 2


# ---------------------------------------------------------------------------
# inspect_batch — rows formatting
# ---------------------------------------------------------------------------


def test_rows_in_index_order():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    assert [r.index for r in inspection.rows] == [0, 1]


def test_row_score_matches_item():
    a = _valid_result_a()
    items = [_make_item(0, a, valid=True, score=77.5)]
    inspection = inspect_batch(_make_batch(items))
    assert inspection.rows[0].score == pytest.approx(77.5)


def test_row_hypothesis_truncated_at_60():
    a = _valid_result_a()
    items = [_make_item(0, a, valid=True, score=50.0)]
    inspection = inspect_batch(_make_batch(items))
    hyp_short = inspection.rows[0].hypothesis_short
    assert len(hyp_short) <= 63  # 60 chars + "..."


def test_row_universe_joined():
    a = _valid_result_a()
    items = [_make_item(0, a, valid=True, score=50.0)]
    inspection = inspect_batch(_make_batch(items))
    assert "SPY" in inspection.rows[0].universe


# ---------------------------------------------------------------------------
# _assess_diversity — recommendation level logic
# ---------------------------------------------------------------------------


def _make_stats(**overrides) -> DiversityStats:
    defaults = dict(
        total_count=2,
        valid_count=2,
        invalid_count=0,
        all_strategy_names=["a", "b"],
        unique_strategy_names=["a", "b"],
        duplicate_strategy_names=[],
        all_hypotheses=["h1", "h2"],
        unique_hypotheses=["h1", "h2"],
        duplicate_hypotheses=[],
        unique_entry_rules=["e1", "e2"],
        duplicate_entry_rules=[],
        unique_exit_rules=["x1", "x2"],
        duplicate_exit_rules=[],
        signal_keys=["s1", "s2"],
        unique_signal_configs=2,
        scores=[60.0, 70.0],
        average_score=65.0,
        best_score=70.0,
        worst_score=60.0,
    )
    defaults.update(overrides)
    return DiversityStats(**defaults)


def test_assessment_high_all_unique():
    stats = _make_stats()
    result = _assess_diversity(stats)
    assert result.level == DiversityLevel.HIGH


def test_assessment_medium_one_problem():
    stats = _make_stats(
        duplicate_strategy_names=["a"],
    )
    result = _assess_diversity(stats)
    assert result.level == DiversityLevel.MEDIUM


def test_assessment_low_two_problems():
    stats = _make_stats(
        duplicate_strategy_names=["a"],
        duplicate_hypotheses=["h1"],
    )
    result = _assess_diversity(stats)
    assert result.level == DiversityLevel.LOW


def test_assessment_low_includes_recommendation():
    stats = _make_stats(
        duplicate_strategy_names=["a"],
        duplicate_hypotheses=["h1"],
    )
    result = _assess_diversity(stats)
    assert any("diversity pressure" in r.lower() for r in result.reasons)


def test_assessment_no_valid_is_low():
    stats = _make_stats(valid_count=0, total_count=2)
    result = _assess_diversity(stats)
    assert result.level == DiversityLevel.LOW


def test_assessment_duplicate_signals_counts_as_problem():
    stats = _make_stats(unique_signal_configs=1)  # 1 unique but valid_count=2 → dup
    result = _assess_diversity(stats)
    assert result.level in (DiversityLevel.MEDIUM, DiversityLevel.LOW)


def test_assessment_reasons_include_name_count():
    stats = _make_stats()
    result = _assess_diversity(stats)
    assert any("unique names" in r for r in result.reasons)


def test_assessment_reasons_include_hypothesis_count():
    stats = _make_stats()
    result = _assess_diversity(stats)
    assert any("unique hypothes" in r for r in result.reasons)


# ---------------------------------------------------------------------------
# to_dict — serialization
# ---------------------------------------------------------------------------


def test_inspection_to_dict_keys():
    a = _valid_result_a()
    items = [_make_item(0, a, valid=True, score=60.0)]
    inspection = inspect_batch(_make_batch(items))
    d = inspection.to_dict()
    assert "rows" in d and "stats" in d and "assessment" in d


def test_inspection_to_dict_is_json_serializable():
    a = _valid_result_a()
    items = [_make_item(0, a, valid=True, score=60.0)]
    inspection = inspect_batch(_make_batch(items))
    raw = json.dumps(inspection.to_dict())
    assert isinstance(raw, str)


def test_inspection_to_dict_assessment_level():
    a = _valid_result_a()
    b = _valid_result_b()
    items = [
        _make_item(0, a, valid=True, score=60.0),
        _make_item(1, b, valid=True, score=70.0),
    ]
    inspection = inspect_batch(_make_batch(items))
    d = inspection.to_dict()
    assert d["assessment"]["level"] in ("HIGH", "MEDIUM", "LOW")
