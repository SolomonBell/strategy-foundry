"""Tests for WalkForwardValidator, WalkForwardValidationResult, and
WindowExecutionResult — Phase 17A.

Coverage:
  WindowExecutionResult:
  - valid when no errors.
  - invalid when errors present.
  - aborted() factory produces non-valid result with reason in errors.
  - to_dict() / from_dict() round-trip.

  WalkForwardValidationResult:
  - valid when all three periods succeeded.
  - invalid when any period has errors.
  - valid/invalid round-trips through to_dict/from_dict.
  - to_dict() / from_dict() round-trip for all fields.

  Combined-score computation:
  - OOS weighted 50%, validation 30%, train 20%.
  - All weights add up correctly.
  - Zero when OOS score is None.
  - Partial when some scores are None.

  Degradation computation:
  - Positive when later period underperforms.
  - Negative when later period outperforms.
  - Zero when either score is None.

  Overfitting-risk assessment:
  - "low" when max degradation < 10.
  - "moderate" when 10 ≤ max degradation < 20.
  - "high" when max degradation ≥ 20.

  WalkForwardValidator.evaluate():
  - Calls execution_service three times in order.
  - Passes correct period labels and date ranges.
  - Stops on training-period infrastructure failure.
  - Stops on validation-period infrastructure failure.
  - Propagates OOS errors without stopping.
  - Collects warnings from all completed periods.
  - Computes combined score correctly.
  - Computes degradation correctly.
  - Sets overfitting_risk correctly.
  - Result valid when all three succeed.
  - Result invalid when any period fails.
  - Deterministic: same service + window + candidate → same result.
  - No LLM calls.
  - No network calls.

  Package-level imports.
"""

from __future__ import annotations

import socket
from datetime import date
from typing import Any

from src.validation.validation_window import ValidationWindow
from src.validation.walk_forward_validator import (
    WalkForwardValidationResult,
    WalkForwardValidator,
    WindowExecutionResult,
    _assess_overfitting_risk,
    _compute_combined_score,
    _compute_degradation,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_window() -> ValidationWindow:
    return ValidationWindow(
        train_start=date(2015, 1, 1),
        train_end=date(2018, 12, 31),
        validation_start=date(2019, 1, 1),
        validation_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
    )


def _success(
    period: str,
    start: date,
    end: date,
    score: float = 72.0,
    sharpe: float = 1.5,
) -> WindowExecutionResult:
    return WindowExecutionResult(
        period=period,
        start_date=start,
        end_date=end,
        score=score,
        sharpe_ratio=sharpe,
        passed=True,
        errors=[],
        warnings=[],
    )


def _failure(period: str, start: date, end: date) -> WindowExecutionResult:
    return WindowExecutionResult(
        period=period,
        start_date=start,
        end_date=end,
        score=None,
        sharpe_ratio=None,
        passed=False,
        errors=["simulated infrastructure failure"],
        warnings=[],
    )


_W = _make_window()


def _make_all_success_results() -> dict[str, WindowExecutionResult]:
    return {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }


class _MockWindowService:
    """Test double for the duck-typed execution_service."""

    def __init__(self, results: dict[str, WindowExecutionResult]) -> None:
        self._results = results
        self.calls: list[tuple[Any, str, date, date]] = []

    def execute(
        self,
        candidate: Any,
        period: str,
        start_date: date,
        end_date: date,
    ) -> WindowExecutionResult:
        self.calls.append((candidate, period, start_date, end_date))
        return self._results[period]


_SENTINEL_CANDIDATE = object()  # anonymous stand-in


def _make_validator(
    results: dict[str, WindowExecutionResult] | None = None,
    window: ValidationWindow | None = None,
) -> tuple[WalkForwardValidator, _MockWindowService]:
    w = window or _make_window()
    r = results or _make_all_success_results()
    svc = _MockWindowService(r)
    validator = WalkForwardValidator(execution_service=svc, window=w)
    return validator, svc


# ---------------------------------------------------------------------------
# WindowExecutionResult — valid property
# ---------------------------------------------------------------------------


def test_window_result_valid_when_no_errors() -> None:
    r = _success("train", _W.train_start, _W.train_end)
    assert r.valid is True


def test_window_result_invalid_when_errors_present() -> None:
    r = _failure("train", _W.train_start, _W.train_end)
    assert r.valid is False


def test_window_result_valid_with_empty_error_list() -> None:
    r = WindowExecutionResult(
        period="train",
        start_date=_W.train_start,
        end_date=_W.train_end,
        score=72.0,
        sharpe_ratio=1.5,
        passed=True,
        errors=[],
        warnings=["minor warning"],
    )
    assert r.valid is True


# ---------------------------------------------------------------------------
# WindowExecutionResult — aborted() factory
# ---------------------------------------------------------------------------


def test_aborted_result_has_error() -> None:
    r = WindowExecutionResult.aborted("validation", _W.validation_start, _W.validation_end, "upstream failed")
    assert r.errors == ["upstream failed"]


def test_aborted_result_is_not_valid() -> None:
    r = WindowExecutionResult.aborted("validation", _W.validation_start, _W.validation_end, "upstream failed")
    assert r.valid is False


def test_aborted_result_score_is_none() -> None:
    r = WindowExecutionResult.aborted("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, "x")
    assert r.score is None


def test_aborted_result_passed_is_false() -> None:
    r = WindowExecutionResult.aborted("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, "x")
    assert r.passed is False


# ---------------------------------------------------------------------------
# WindowExecutionResult — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_window_result_to_dict_has_period() -> None:
    assert "period" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_score() -> None:
    assert "score" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_sharpe_ratio() -> None:
    assert "sharpe_ratio" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_passed() -> None:
    assert "passed" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_errors() -> None:
    assert "errors" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_start_date() -> None:
    assert "start_date" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_to_dict_has_end_date() -> None:
    assert "end_date" in _success("train", _W.train_start, _W.train_end).to_dict()


def test_window_result_round_trip_period() -> None:
    r = _success("validation", _W.validation_start, _W.validation_end, score=80.0)
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.period == "validation"


def test_window_result_round_trip_score() -> None:
    r = _success("train", _W.train_start, _W.train_end, score=65.5)
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.score == 65.5


def test_window_result_round_trip_sharpe() -> None:
    r = _success("train", _W.train_start, _W.train_end, sharpe=1.8)
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.sharpe_ratio == 1.8


def test_window_result_round_trip_none_score() -> None:
    r = _failure("train", _W.train_start, _W.train_end)
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.score is None


def test_window_result_round_trip_errors() -> None:
    r = _failure("train", _W.train_start, _W.train_end)
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.errors == r.errors


def test_window_result_round_trip_start_end_dates() -> None:
    r = _success("train", date(2015, 3, 15), date(2018, 9, 30))
    restored = WindowExecutionResult.from_dict(r.to_dict())
    assert restored.start_date == date(2015, 3, 15)
    assert restored.end_date == date(2018, 9, 30)


# ---------------------------------------------------------------------------
# _compute_combined_score
# ---------------------------------------------------------------------------


def test_combined_score_all_same_scores() -> None:
    # 0.2*72 + 0.3*72 + 0.5*72 = 72
    train = _success("train", _W.train_start, _W.train_end, score=72.0)
    val = _success("validation", _W.validation_start, _W.validation_end, score=72.0)
    oos = _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=72.0)
    assert abs(_compute_combined_score(train, val, oos) - 72.0) < 1e-6


def test_combined_score_oos_weighted_50pct() -> None:
    # Only OOS has a score
    train = _success("train", _W.train_start, _W.train_end, score=None)
    object.__setattr__(train, "score", None)
    train2 = WindowExecutionResult("train", _W.train_start, _W.train_end, None, None, False)
    val2 = WindowExecutionResult("validation", _W.validation_start, _W.validation_end, None, None, False)
    oos2 = WindowExecutionResult("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, 80.0, 1.5, True)
    # 0.5 * 80 = 40
    assert abs(_compute_combined_score(train2, val2, oos2) - 40.0) < 1e-6


def test_combined_score_validation_weighted_30pct() -> None:
    train2 = WindowExecutionResult("train", _W.train_start, _W.train_end, None, None, False)
    val2 = WindowExecutionResult("validation", _W.validation_start, _W.validation_end, 80.0, 1.5, True)
    oos2 = WindowExecutionResult("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, None, None, False)
    # 0.3 * 80 = 24
    assert abs(_compute_combined_score(train2, val2, oos2) - 24.0) < 1e-6


def test_combined_score_train_weighted_20pct() -> None:
    train2 = WindowExecutionResult("train", _W.train_start, _W.train_end, 80.0, 1.5, True)
    val2 = WindowExecutionResult("validation", _W.validation_start, _W.validation_end, None, None, False)
    oos2 = WindowExecutionResult("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, None, None, False)
    # 0.2 * 80 = 16
    assert abs(_compute_combined_score(train2, val2, oos2) - 16.0) < 1e-6


def test_combined_score_zero_when_all_none() -> None:
    r = WindowExecutionResult("train", _W.train_start, _W.train_end, None, None, False)
    assert _compute_combined_score(r, r, r) == 0.0


def test_combined_score_partial_with_some_none() -> None:
    train2 = WindowExecutionResult("train", _W.train_start, _W.train_end, 60.0, 1.0, True)
    val2 = WindowExecutionResult("validation", _W.validation_start, _W.validation_end, None, None, False)
    oos2 = WindowExecutionResult("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, 80.0, 1.5, True)
    # 0.2*60 + 0.5*80 = 12 + 40 = 52
    assert abs(_compute_combined_score(train2, val2, oos2) - 52.0) < 1e-6


# ---------------------------------------------------------------------------
# _compute_degradation
# ---------------------------------------------------------------------------


def test_degradation_positive_when_score_drops() -> None:
    result = _compute_degradation(80.0, 60.0)
    assert result == pytest.approx(20.0, abs=1e-6)


def test_degradation_negative_when_score_improves() -> None:
    result = _compute_degradation(60.0, 80.0)
    assert result == pytest.approx(-20.0, abs=1e-6)


def test_degradation_zero_when_score_unchanged() -> None:
    assert _compute_degradation(72.0, 72.0) == pytest.approx(0.0, abs=1e-6)


def test_degradation_zero_when_earlier_none() -> None:
    assert _compute_degradation(None, 72.0) == 0.0


def test_degradation_zero_when_later_none() -> None:
    assert _compute_degradation(72.0, None) == 0.0


def test_degradation_zero_when_both_none() -> None:
    assert _compute_degradation(None, None) == 0.0


# ---------------------------------------------------------------------------
# _assess_overfitting_risk
# ---------------------------------------------------------------------------


def test_overfitting_risk_low_when_both_degradations_below_10() -> None:
    assert _assess_overfitting_risk(5.0, 3.0) == "low"


def test_overfitting_risk_low_at_zero_degradation() -> None:
    assert _assess_overfitting_risk(0.0, 0.0) == "low"


def test_overfitting_risk_low_at_negative_degradation() -> None:
    assert _assess_overfitting_risk(-5.0, -3.0) == "low"


def test_overfitting_risk_moderate_when_max_is_10() -> None:
    assert _assess_overfitting_risk(10.0, 5.0) == "moderate"


def test_overfitting_risk_moderate_when_max_is_between_10_and_20() -> None:
    assert _assess_overfitting_risk(15.0, 8.0) == "moderate"


def test_overfitting_risk_high_when_max_is_20() -> None:
    assert _assess_overfitting_risk(20.0, 5.0) == "high"


def test_overfitting_risk_high_when_max_exceeds_20() -> None:
    assert _assess_overfitting_risk(30.0, 5.0) == "high"


def test_overfitting_risk_uses_max_of_two_degradations() -> None:
    # tv=5 (low), vos=25 (high) → should be "high"
    assert _assess_overfitting_risk(5.0, 25.0) == "high"


# ---------------------------------------------------------------------------
# WalkForwardValidationResult — valid property
# ---------------------------------------------------------------------------


def _make_full_result(
    train: WindowExecutionResult,
    val: WindowExecutionResult,
    oos: WindowExecutionResult,
    errors: list[str] | None = None,
) -> WalkForwardValidationResult:
    combined = _compute_combined_score(train, val, oos)
    deg_tv = _compute_degradation(train.score, val.score)
    deg_vos = _compute_degradation(val.score, oos.score)
    risk = _assess_overfitting_risk(deg_tv, deg_vos)
    return WalkForwardValidationResult(
        window=_make_window(),
        train_result=train,
        validation_result=val,
        out_of_sample_result=oos,
        combined_score=combined,
        degradation_tv=deg_tv,
        degradation_vos=deg_vos,
        overfitting_risk=risk,
        errors=errors or [],
        warnings=[],
    )


def test_wf_result_valid_when_all_three_succeed() -> None:
    r = _make_full_result(
        _success("train", _W.train_start, _W.train_end),
        _success("validation", _W.validation_start, _W.validation_end),
        _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    )
    assert r.valid is True


def test_wf_result_invalid_when_train_fails() -> None:
    r = _make_full_result(
        _failure("train", _W.train_start, _W.train_end),
        _success("validation", _W.validation_start, _W.validation_end),
        _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
        errors=["train failed"],
    )
    assert r.valid is False


def test_wf_result_invalid_when_validation_fails() -> None:
    r = _make_full_result(
        _success("train", _W.train_start, _W.train_end),
        _failure("validation", _W.validation_start, _W.validation_end),
        _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
        errors=["val failed"],
    )
    assert r.valid is False


def test_wf_result_invalid_when_oos_fails() -> None:
    r = _make_full_result(
        _success("train", _W.train_start, _W.train_end),
        _success("validation", _W.validation_start, _W.validation_end),
        _failure("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
        errors=["oos failed"],
    )
    assert r.valid is False


# ---------------------------------------------------------------------------
# WalkForwardValidationResult — to_dict / from_dict
# ---------------------------------------------------------------------------


def _make_default_wf_result() -> WalkForwardValidationResult:
    return _make_full_result(
        _success("train", _W.train_start, _W.train_end, score=80.0),
        _success("validation", _W.validation_start, _W.validation_end, score=70.0),
        _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=65.0),
    )


def test_wf_result_to_dict_has_window() -> None:
    assert "window" in _make_default_wf_result().to_dict()


def test_wf_result_to_dict_has_combined_score() -> None:
    assert "combined_score" in _make_default_wf_result().to_dict()


def test_wf_result_to_dict_has_degradation_tv() -> None:
    assert "degradation_tv" in _make_default_wf_result().to_dict()


def test_wf_result_to_dict_has_degradation_vos() -> None:
    assert "degradation_vos" in _make_default_wf_result().to_dict()


def test_wf_result_to_dict_has_overfitting_risk() -> None:
    assert "overfitting_risk" in _make_default_wf_result().to_dict()


def test_wf_result_round_trip_combined_score() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert abs(restored.combined_score - r.combined_score) < 1e-6


def test_wf_result_round_trip_degradation_tv() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert abs(restored.degradation_tv - r.degradation_tv) < 1e-6


def test_wf_result_round_trip_degradation_vos() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert abs(restored.degradation_vos - r.degradation_vos) < 1e-6


def test_wf_result_round_trip_overfitting_risk() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert restored.overfitting_risk == r.overfitting_risk


def test_wf_result_round_trip_valid_state() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert restored.valid == r.valid


def test_wf_result_round_trip_window_dates() -> None:
    r = _make_default_wf_result()
    restored = WalkForwardValidationResult.from_dict(r.to_dict())
    assert restored.window.train_start == r.window.train_start
    assert restored.window.out_of_sample_end == r.window.out_of_sample_end


# ---------------------------------------------------------------------------
# WalkForwardValidator — call structure
# ---------------------------------------------------------------------------


def test_evaluate_calls_service_three_times() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert len(svc.calls) == 3


def test_evaluate_calls_train_first() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert svc.calls[0][1] == "train"


def test_evaluate_calls_validation_second() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert svc.calls[1][1] == "validation"


def test_evaluate_calls_oos_third() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert svc.calls[2][1] == "out_of_sample"


def test_evaluate_passes_train_dates() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    _, period, start, end = svc.calls[0]
    assert start == _W.train_start
    assert end == _W.train_end


def test_evaluate_passes_validation_dates() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    _, period, start, end = svc.calls[1]
    assert start == _W.validation_start
    assert end == _W.validation_end


def test_evaluate_passes_oos_dates() -> None:
    validator, svc = _make_validator()
    validator.evaluate(_SENTINEL_CANDIDATE)
    _, period, start, end = svc.calls[2]
    assert start == _W.out_of_sample_start
    assert end == _W.out_of_sample_end


def test_evaluate_passes_candidate_to_all_calls() -> None:
    validator, svc = _make_validator()
    candidate = object()
    validator.evaluate(candidate)
    for call in svc.calls:
        assert call[0] is candidate


# ---------------------------------------------------------------------------
# WalkForwardValidator — infrastructure failure propagation
# ---------------------------------------------------------------------------


def test_evaluate_stops_on_train_failure_service_called_once() -> None:
    results = {
        "train": _failure("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert len(svc.calls) == 1


def test_evaluate_stops_on_train_failure_result_invalid() -> None:
    results = {
        "train": _failure("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.valid is False


def test_evaluate_stops_on_train_failure_val_aborted() -> None:
    results = {
        "train": _failure("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "aborted" in result.validation_result.errors[0].lower()


def test_evaluate_stops_on_train_failure_oos_aborted() -> None:
    results = {
        "train": _failure("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "aborted" in result.out_of_sample_result.errors[0].lower()


def test_evaluate_stops_on_validation_failure_service_called_twice() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _failure("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert len(svc.calls) == 2


def test_evaluate_stops_on_validation_failure_oos_aborted() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _failure("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "aborted" in result.out_of_sample_result.errors[0].lower()


def test_evaluate_oos_failure_still_runs_all_three() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _failure("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    validator.evaluate(_SENTINEL_CANDIDATE)
    assert len(svc.calls) == 3


def test_evaluate_oos_failure_propagates_errors() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _failure("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert len(result.errors) > 0


def test_evaluate_oos_failure_result_invalid() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end),
        "validation": _success("validation", _W.validation_start, _W.validation_end),
        "out_of_sample": _failure("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end),
    }
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.valid is False


# ---------------------------------------------------------------------------
# WalkForwardValidator — warnings collection
# ---------------------------------------------------------------------------


def test_evaluate_collects_warnings_from_train() -> None:
    results = _make_all_success_results()
    results["train"] = WindowExecutionResult(
        "train", _W.train_start, _W.train_end, 72.0, 1.5, True,
        errors=[], warnings=["train warning"]
    )
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "train warning" in result.warnings


def test_evaluate_collects_warnings_from_validation() -> None:
    results = _make_all_success_results()
    results["validation"] = WindowExecutionResult(
        "validation", _W.validation_start, _W.validation_end, 72.0, 1.5, True,
        errors=[], warnings=["val warning"]
    )
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "val warning" in result.warnings


def test_evaluate_collects_warnings_from_oos() -> None:
    results = _make_all_success_results()
    results["out_of_sample"] = WindowExecutionResult(
        "out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, 72.0, 1.5, True,
        errors=[], warnings=["oos warning"]
    )
    validator, svc = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert "oos warning" in result.warnings


# ---------------------------------------------------------------------------
# WalkForwardValidator — combined score, degradation, overfitting risk
# ---------------------------------------------------------------------------


def test_evaluate_combined_score_computed() -> None:
    # train=80, val=70, oos=65: 0.2*80 + 0.3*70 + 0.5*65 = 16+21+32.5 = 69.5
    results = {
        "train": _success("train", _W.train_start, _W.train_end, score=80.0),
        "validation": _success("validation", _W.validation_start, _W.validation_end, score=70.0),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=65.0),
    }
    validator, _ = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert abs(result.combined_score - 69.5) < 1e-6


def test_evaluate_degradation_tv_correct() -> None:
    # train=80, val=65 → degradation=15
    results = {
        "train": _success("train", _W.train_start, _W.train_end, score=80.0),
        "validation": _success("validation", _W.validation_start, _W.validation_end, score=65.0),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=60.0),
    }
    validator, _ = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert abs(result.degradation_tv - 15.0) < 1e-6


def test_evaluate_degradation_vos_correct() -> None:
    # val=65, oos=60 → degradation=5
    results = {
        "train": _success("train", _W.train_start, _W.train_end, score=80.0),
        "validation": _success("validation", _W.validation_start, _W.validation_end, score=65.0),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=60.0),
    }
    validator, _ = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert abs(result.degradation_vos - 5.0) < 1e-6


def test_evaluate_overfitting_risk_low_when_stable() -> None:
    # all same score → zero degradation → low risk
    results = _make_all_success_results()  # score=72 everywhere
    validator, _ = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.overfitting_risk == "low"


def test_evaluate_overfitting_risk_high_when_large_drop() -> None:
    results = {
        "train": _success("train", _W.train_start, _W.train_end, score=90.0),
        "validation": _success("validation", _W.validation_start, _W.validation_end, score=60.0),
        "out_of_sample": _success("out_of_sample", _W.out_of_sample_start, _W.out_of_sample_end, score=50.0),
    }
    validator, _ = _make_validator(results)
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.overfitting_risk == "high"


def test_evaluate_result_valid_when_all_succeed() -> None:
    validator, _ = _make_validator()
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.valid is True


# ---------------------------------------------------------------------------
# WalkForwardValidator — determinism
# ---------------------------------------------------------------------------


def test_evaluate_deterministic_same_inputs() -> None:
    validator, _ = _make_validator()
    r1 = validator.evaluate(_SENTINEL_CANDIDATE)
    validator2, _ = _make_validator()
    r2 = validator2.evaluate(_SENTINEL_CANDIDATE)
    assert r1.combined_score == r2.combined_score
    assert r1.overfitting_risk == r2.overfitting_risk
    assert r1.degradation_tv == r2.degradation_tv


# ---------------------------------------------------------------------------
# No LLM / no network
# ---------------------------------------------------------------------------


def test_no_network_calls_during_evaluate() -> None:
    validator, _ = _make_validator()
    original = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Unexpected network call: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        result = validator.evaluate(_SENTINEL_CANDIDATE)
        assert result.valid is True
    finally:
        socket.getaddrinfo = original


def test_evaluate_does_not_call_llm(monkeypatch: Any) -> None:
    # Verify no Anthropic client is instantiated during evaluation.
    import anthropic

    def _block_llm(self: Any, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("LLM client should not be instantiated during evaluate()")

    monkeypatch.setattr(anthropic.Anthropic, "__init__", _block_llm)
    validator, _ = _make_validator()
    result = validator.evaluate(_SENTINEL_CANDIDATE)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_validation_window() -> None:
    from src.validation import ValidationWindow as VW
    assert VW is ValidationWindow


def test_package_exports_walk_forward_validator() -> None:
    from src.validation import WalkForwardValidator as WFV
    assert WFV is WalkForwardValidator


def test_package_exports_walk_forward_validation_result() -> None:
    from src.validation import WalkForwardValidationResult as WFVR
    assert WFVR is WalkForwardValidationResult


def test_package_exports_window_execution_result() -> None:
    from src.validation import WindowExecutionResult as WER
    assert WER is WindowExecutionResult


# ---------------------------------------------------------------------------
# Import of private helpers (direct test of helper functions)
# ---------------------------------------------------------------------------

import pytest  # noqa: E402  (moved to bottom to keep module-level order clean)
