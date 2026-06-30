"""Tests for CandidateWindowExecutionService — Phase 17B.

Coverage:
  - execute() returns a WindowExecutionResult.
  - Period label preserved in result.
  - start_date and end_date preserved in result.
  - Score extracted from score_result.score.
  - passed extracted from score_result.passed.
  - sharpe_ratio extracted from execution_result.metrics["sharpe_ratio"].
  - Errors propagated from ResearchExecutionResult.errors.
  - Warnings propagated from ResearchExecutionResult.warnings.
  - execute_candidate() called with correct start_date and end_date.
  - execute_candidate() called with the same candidate object.
  - When score_result is None, score=None and passed=False.
  - When execution_result is None, sharpe_ratio=None.
  - When execution_result has no sharpe_ratio key, sharpe_ratio=None.
  - All three period labels: train, validation, out_of_sample.
  - Errors in result make WindowExecutionResult.valid False.
  - Empty errors make WindowExecutionResult.valid True.
  - Deterministic: two calls with same inputs produce equal results.
  - No LLM call (anthropic import blocked).
  - No mutation of candidate during execute().
  - Package-level import of CandidateWindowExecutionService.
  - _override_spec_dates integration: start_date passed to execute_candidate.
  - Integration: WalkForwardValidator + CandidateWindowExecutionService + fake service.
  - Integration: combined_score computed correctly from three faked results.
  - Integration: overfitting_risk "low" when all periods produce similar scores.
  - Integration: train failure aborts validation and OOS.
"""

from __future__ import annotations

import socket
import uuid
from datetime import date
from typing import Any

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult
from src.validation.candidate_window_execution_service import (
    CandidateWindowExecutionService,
    _to_window_result,
)
from src.validation.validation_window import ValidationWindow
from src.validation.walk_forward_validator import WalkForwardValidator, WindowExecutionResult


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

_CANDIDATE_DICT: dict[str, Any] = {
    "id": str(uuid.uuid4()),
    "name": "momentum-252-v1",
    "description": "12-month price momentum strategy.",
    "status": "draft",
    "tags": [],
    "notes": [],
    "hypothesis": {
        "title": "Price Momentum",
        "statement": "Past winners outperform.",
        "rationale": "Academic literature.",
        "expected_edge": "Momentum premium.",
        "risks": [],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single 252-day momentum factor.",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "top-20-equal-weight",
        "description": "Top 20 equal weight.",
        "selection_method": "top_n",
        "selection_value": 20,
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 20,
            "max_position_pct": 0.10,
            "min_position_pct": 0.02,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "monthly",
    },
    "risk_model": {
        "name": "basic-risk",
        "description": "20% max drawdown.",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-close",
        "description": "Daily market close.",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
}


def _make_candidate() -> ResearchCandidate:
    return ResearchCandidate.from_dict({**_CANDIDATE_DICT, "id": str(uuid.uuid4())})


def _make_backtest_result(
    *,
    sharpe: float = 1.2,
    status: BacktestStatus = BacktestStatus.COMPLETED,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake-engine",
        strategy_name="momentum-252-v1",
        status=status,
        metrics={"sharpe_ratio": sharpe, "cagr_pct": 8.0, "max_drawdown_pct": 15.0},
    )


def _make_score_result(*, score: float = 72.0, passed: bool = True) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=[] if passed else ["score below threshold"],
        warnings=[],
        metric_scores={"sharpe": 20.0, "cagr": 16.0, "drawdown": 14.0, "trade_count": 10.0},
        strategy_return_pct=8.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=7.0,
        excess_return_pct=1.0,
        outperformed_benchmark=True,
    )


def _make_pipeline_run(candidate: ResearchCandidate) -> ResearchPipelineRun:
    synthetic_input = StrategyGenerationInput(
        hypothesis=candidate.description or candidate.name,
        hypothesis_id=candidate.id,
    )
    pipeline_result = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=candidate,
        strategy_spec=None,
        errors=[],
    )
    return ResearchPipelineRun.create(input=synthetic_input, result=pipeline_result)


def _make_success_result(
    candidate: ResearchCandidate,
    *,
    score: float = 72.0,
    sharpe: float = 1.2,
    passed: bool = True,
    warnings: list[str] | None = None,
) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(candidate),
        execution_result=_make_backtest_result(sharpe=sharpe),
        score_result=_make_score_result(score=score, passed=passed),
        analysis_report=None,
        errors=[],
        warnings=list(warnings or []),
    )


def _make_failure_result(
    candidate: ResearchCandidate,
    *,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(candidate),
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=list(errors or ["backtest stage failed: something went wrong"]),
        warnings=list(warnings or []),
    )


# ---------------------------------------------------------------------------
# Fake ResearchExecutionService
# ---------------------------------------------------------------------------


class _FakeResearchExecutionService:
    """Records execute_candidate() calls and returns a preset result."""

    def __init__(self, result: ResearchExecutionResult) -> None:
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> ResearchExecutionResult:
        self.calls.append(
            {
                "candidate": candidate,
                "metadata": metadata,
                "start_date": start_date,
                "end_date": end_date,
            }
        )
        return self._result


class _MultiResultFakeService:
    """Returns different results per period, keyed by period label."""

    def __init__(self, results: dict[str, ResearchExecutionResult]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []
        self._call_count = 0

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> ResearchExecutionResult:
        self.calls.append(
            {
                "candidate": candidate,
                "start_date": start_date,
                "end_date": end_date,
            }
        )
        # Return results in call order: train, validation, oos
        result_key = ["train", "validation", "out_of_sample"][self._call_count]
        self._call_count += 1
        return self._results[result_key]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TRAIN_START = date(2015, 1, 1)
_TRAIN_END = date(2018, 12, 31)
_VAL_START = date(2019, 1, 1)
_VAL_END = date(2020, 12, 31)
_OOS_START = date(2021, 1, 1)
_OOS_END = date(2023, 12, 31)


def _default_window() -> ValidationWindow:
    return ValidationWindow(
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        validation_start=_VAL_START,
        validation_end=_VAL_END,
        out_of_sample_start=_OOS_START,
        out_of_sample_end=_OOS_END,
    )


# ---------------------------------------------------------------------------
# execute() — return type and basic field extraction
# ---------------------------------------------------------------------------


def test_execute_returns_window_execution_result() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert isinstance(result, WindowExecutionResult)


def test_execute_preserves_period_label() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "validation", _VAL_START, _VAL_END)
    assert result.period == "validation"


def test_execute_preserves_start_date() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.start_date == _TRAIN_START


def test_execute_preserves_end_date() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.end_date == _TRAIN_END


def test_execute_extracts_score() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate, score=68.5))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.score == 68.5


def test_execute_extracts_passed_true() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate, passed=True))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.passed is True


def test_execute_extracts_passed_false() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate, passed=False))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.passed is False


def test_execute_extracts_sharpe_ratio() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate, sharpe=0.95))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.sharpe_ratio == 0.95


def test_execute_propagates_errors() -> None:
    candidate = _make_candidate()
    failure = _make_failure_result(candidate, errors=["backtest crashed"])
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(failure))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.errors == ["backtest crashed"]


def test_execute_propagates_warnings() -> None:
    candidate = _make_candidate()
    success = _make_success_result(candidate, warnings=["low trade count"])
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(success))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.warnings == ["low trade count"]


# ---------------------------------------------------------------------------
# Passthrough to execute_candidate()
# ---------------------------------------------------------------------------


def test_execute_calls_execute_candidate_with_start_date() -> None:
    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert fake.calls[0]["start_date"] == _TRAIN_START


def test_execute_calls_execute_candidate_with_end_date() -> None:
    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert fake.calls[0]["end_date"] == _TRAIN_END


def test_execute_calls_execute_candidate_with_same_candidate() -> None:
    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert fake.calls[0]["candidate"] is candidate


def test_execute_calls_execute_candidate_once() -> None:
    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# None score_result and execution_result
# ---------------------------------------------------------------------------


def test_execute_score_none_when_score_result_absent() -> None:
    candidate = _make_candidate()
    failure = _make_failure_result(candidate)
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(failure))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.score is None


def test_execute_passed_false_when_score_result_absent() -> None:
    candidate = _make_candidate()
    failure = _make_failure_result(candidate)
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(failure))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.passed is False


def test_execute_sharpe_none_when_execution_result_absent() -> None:
    candidate = _make_candidate()
    failure = _make_failure_result(candidate)
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(failure))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.sharpe_ratio is None


def test_execute_sharpe_none_when_sharpe_key_missing() -> None:
    candidate = _make_candidate()
    bt = BacktestExecutionResult(
        engine_name="fake",
        strategy_name="s",
        status=BacktestStatus.COMPLETED,
        metrics={"cagr_pct": 9.0},  # no sharpe_ratio key
    )
    res = ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(candidate),
        execution_result=bt,
        score_result=_make_score_result(),
        analysis_report=None,
        errors=[],
        warnings=[],
    )
    svc = CandidateWindowExecutionService(_FakeResearchExecutionService(res))
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.sharpe_ratio is None


# ---------------------------------------------------------------------------
# valid property
# ---------------------------------------------------------------------------


def test_execute_result_valid_when_no_errors() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.valid is True


def test_execute_result_invalid_when_errors_present() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_failure_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.valid is False


# ---------------------------------------------------------------------------
# All three period labels
# ---------------------------------------------------------------------------


def test_execute_period_train() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert result.period == "train"


def test_execute_period_validation() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "validation", _VAL_START, _VAL_END)
    assert result.period == "validation"


def test_execute_period_out_of_sample() -> None:
    candidate = _make_candidate()
    svc = CandidateWindowExecutionService(
        _FakeResearchExecutionService(_make_success_result(candidate))
    )
    result = svc.execute(candidate, "out_of_sample", _OOS_START, _OOS_END)
    assert result.period == "out_of_sample"


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_execute_deterministic() -> None:
    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate, score=65.0))
    svc = CandidateWindowExecutionService(fake)
    r1 = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    r2 = svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    assert r1.score == r2.score
    assert r1.sharpe_ratio == r2.sharpe_ratio
    assert r1.passed == r2.passed
    assert r1.period == r2.period


# ---------------------------------------------------------------------------
# No LLM call
# ---------------------------------------------------------------------------


def test_execute_does_not_call_llm(monkeypatch) -> None:
    import anthropic

    def _block(*args, **kwargs):
        raise AssertionError("Unexpected Anthropic API call in execute()")

    monkeypatch.setattr(anthropic.Anthropic, "__init__", _block)

    candidate = _make_candidate()
    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    # Must not raise
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)


# ---------------------------------------------------------------------------
# No mutation of candidate
# ---------------------------------------------------------------------------


def test_execute_does_not_mutate_candidate() -> None:
    candidate = _make_candidate()
    original_id = candidate.id
    original_name = candidate.name
    original_description = candidate.description

    fake = _FakeResearchExecutionService(_make_success_result(candidate))
    svc = CandidateWindowExecutionService(fake)
    svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)

    assert candidate.id == original_id
    assert candidate.name == original_name
    assert candidate.description == original_description


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_execute_no_network_calls() -> None:
    original = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Unexpected network call: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        candidate = _make_candidate()
        fake = _FakeResearchExecutionService(_make_success_result(candidate))
        svc = CandidateWindowExecutionService(fake)
        svc.execute(candidate, "train", _TRAIN_START, _TRAIN_END)
    finally:
        socket.getaddrinfo = original


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


def test_package_level_import() -> None:
    from src.validation import CandidateWindowExecutionService as CWES

    assert CWES is CandidateWindowExecutionService


# ---------------------------------------------------------------------------
# _to_window_result helper
# ---------------------------------------------------------------------------


def test_to_window_result_success_mapping() -> None:
    candidate = _make_candidate()
    res = _make_success_result(candidate, score=80.0, sharpe=1.5, passed=True)
    wr = _to_window_result(res, "validation", _VAL_START, _VAL_END)
    assert wr.score == 80.0
    assert wr.sharpe_ratio == 1.5
    assert wr.passed is True
    assert wr.period == "validation"
    assert wr.start_date == _VAL_START
    assert wr.end_date == _VAL_END


def test_to_window_result_failure_mapping() -> None:
    candidate = _make_candidate()
    res = _make_failure_result(candidate, errors=["stage failed"], warnings=["low data"])
    wr = _to_window_result(res, "out_of_sample", _OOS_START, _OOS_END)
    assert wr.score is None
    assert wr.sharpe_ratio is None
    assert wr.passed is False
    assert wr.errors == ["stage failed"]
    assert wr.warnings == ["low data"]


def test_to_window_result_errors_are_a_copy() -> None:
    candidate = _make_candidate()
    res = _make_failure_result(candidate, errors=["e1"])
    wr = _to_window_result(res, "train", _TRAIN_START, _TRAIN_END)
    wr.errors.append("injected")
    assert res.errors == ["e1"]  # original not mutated


def test_to_window_result_warnings_are_a_copy() -> None:
    candidate = _make_candidate()
    res = _make_success_result(candidate, warnings=["w1"])
    wr = _to_window_result(res, "train", _TRAIN_START, _TRAIN_END)
    wr.warnings.append("injected")
    assert res.warnings == ["w1"]


# ---------------------------------------------------------------------------
# Integration: WalkForwardValidator + CandidateWindowExecutionService
# ---------------------------------------------------------------------------


def test_integration_all_periods_succeed() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_success_result(candidate, score=80.0, sharpe=1.4, passed=True),
        "validation": _make_success_result(candidate, score=75.0, sharpe=1.2, passed=True),
        "out_of_sample": _make_success_result(candidate, score=70.0, sharpe=1.0, passed=True),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)

    val_result = validator.evaluate(candidate)

    assert val_result.valid is True
    assert val_result.train_result.score == 80.0
    assert val_result.validation_result.score == 75.0
    assert val_result.out_of_sample_result.score == 70.0


def test_integration_combined_score_weighted() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_success_result(candidate, score=80.0),
        "validation": _make_success_result(candidate, score=75.0),
        "out_of_sample": _make_success_result(candidate, score=70.0),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)

    val_result = validator.evaluate(candidate)

    # combined = 0.2*80 + 0.3*75 + 0.5*70 = 16 + 22.5 + 35 = 73.5
    assert abs(val_result.combined_score - 73.5) < 1e-6


def test_integration_overfitting_risk_low_when_consistent() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_success_result(candidate, score=72.0),
        "validation": _make_success_result(candidate, score=70.0),
        "out_of_sample": _make_success_result(candidate, score=68.0),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)

    val_result = validator.evaluate(candidate)

    # Max degradation: max(72-70, 70-68) = 2 — under 10 threshold → low
    assert val_result.overfitting_risk == "low"


def test_integration_overfitting_risk_high_when_large_drop() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_success_result(candidate, score=90.0),
        "validation": _make_success_result(candidate, score=70.0),
        "out_of_sample": _make_success_result(candidate, score=50.0),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)

    val_result = validator.evaluate(candidate)

    # Max degradation: max(90-70, 70-50) = 20 → high
    assert val_result.overfitting_risk == "high"


def test_integration_train_failure_aborts_validation_and_oos() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_failure_result(candidate, errors=["backtest crashed"]),
        "validation": _make_success_result(candidate, score=75.0),
        "out_of_sample": _make_success_result(candidate, score=70.0),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)

    val_result = validator.evaluate(candidate)

    assert val_result.valid is False
    assert val_result.train_result.valid is False
    assert val_result.validation_result.valid is False
    assert val_result.out_of_sample_result.valid is False
    # Only train was executed
    assert fake_svc._call_count == 1


def test_integration_date_passthrough_to_execute_candidate() -> None:
    candidate = _make_candidate()
    window = _default_window()

    results = {
        "train": _make_success_result(candidate, score=75.0),
        "validation": _make_success_result(candidate, score=72.0),
        "out_of_sample": _make_success_result(candidate, score=70.0),
    }
    fake_svc = _MultiResultFakeService(results)
    window_svc = CandidateWindowExecutionService(fake_svc)
    validator = WalkForwardValidator(window_svc, window)
    validator.evaluate(candidate)

    # Train call
    assert fake_svc.calls[0]["start_date"] == _TRAIN_START
    assert fake_svc.calls[0]["end_date"] == _TRAIN_END
    # Validation call
    assert fake_svc.calls[1]["start_date"] == _VAL_START
    assert fake_svc.calls[1]["end_date"] == _VAL_END
    # OOS call
    assert fake_svc.calls[2]["start_date"] == _OOS_START
    assert fake_svc.calls[2]["end_date"] == _OOS_END
