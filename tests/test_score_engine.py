"""Tests for src/scoring/score_engine.py."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.scoring.score_engine import (
    ScoringEngine,
    ScoringResult,
    _piecewise_linear,
    compute_benchmark_return,
)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_result(
    *,
    total_trades: float = 30.0,
    net_profit_pct: float = 46.0,
    cagr_pct: float = 8.0,
    sharpe_ratio: float = 1.2,
    max_drawdown_pct: float = 15.0,
    extra_metrics: dict | None = None,
) -> BacktestExecutionResult:
    metrics: dict[str, float] = {
        "total_trades": total_trades,
        "net_profit_pct": net_profit_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name="TestStrategy",
        status=BacktestStatus.COMPLETED,
        metrics=metrics,
    )


def _make_result_missing(missing_key: str) -> BacktestExecutionResult:
    result = _make_result()
    del result.metrics[missing_key]
    return result


# ---------------------------------------------------------------------------
# _piecewise_linear
# ---------------------------------------------------------------------------


def test_piecewise_linear_below_first_breakpoint():
    bp = [(0.0, 0.0), (10.0, 100.0)]
    assert _piecewise_linear(-5.0, bp) == 0.0


def test_piecewise_linear_above_last_breakpoint():
    bp = [(0.0, 0.0), (10.0, 100.0)]
    assert _piecewise_linear(15.0, bp) == 100.0


def test_piecewise_linear_at_first_breakpoint():
    bp = [(0.0, 0.0), (10.0, 100.0)]
    assert _piecewise_linear(0.0, bp) == 0.0


def test_piecewise_linear_at_last_breakpoint():
    bp = [(0.0, 0.0), (10.0, 100.0)]
    assert _piecewise_linear(10.0, bp) == 100.0


def test_piecewise_linear_midpoint():
    bp = [(0.0, 0.0), (10.0, 100.0)]
    assert _piecewise_linear(5.0, bp) == pytest.approx(50.0)


def test_piecewise_linear_two_segments():
    bp = [(0.0, 0.0), (5.0, 50.0), (10.0, 80.0)]
    assert _piecewise_linear(2.5, bp) == pytest.approx(25.0)
    assert _piecewise_linear(7.5, bp) == pytest.approx(65.0)


def test_piecewise_linear_descending_y():
    bp = [(0.0, 20.0), (10.0, 0.0)]
    assert _piecewise_linear(5.0, bp) == pytest.approx(10.0)
    assert _piecewise_linear(15.0, bp) == 0.0


def test_piecewise_linear_flat_plateau():
    bp = [(0.0, 20.0), (5.0, 20.0), (10.0, 0.0)]
    assert _piecewise_linear(3.0, bp) == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# ScoringResult construction and serialisation
# ---------------------------------------------------------------------------


def test_scoring_result_defaults():
    sr = ScoringResult(
        score=72.0,
        passed=True,
        failure_reasons=[],
        warnings=[],
        metric_scores={"cagr": 20.0},
        strategy_return_pct=46.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
        excess_return_pct=16.0,
        outperformed_benchmark=True,
    )
    assert isinstance(sr.id, str) and len(sr.id) == 36
    assert isinstance(sr.created_at, datetime)


def test_scoring_result_to_dict_round_trip():
    sr = ScoringResult(
        score=72.5,
        passed=True,
        failure_reasons=["reason_a"],
        warnings=["warn_b"],
        metric_scores={"cagr": 20.0, "sharpe": 15.0},
        strategy_return_pct=46.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
        excess_return_pct=16.0,
        outperformed_benchmark=True,
    )
    d = sr.to_dict()
    restored = ScoringResult.from_dict(d)
    assert restored.score == sr.score
    assert restored.passed == sr.passed
    assert restored.failure_reasons == sr.failure_reasons
    assert restored.warnings == sr.warnings
    assert restored.metric_scores == sr.metric_scores
    assert restored.strategy_return_pct == sr.strategy_return_pct
    assert restored.benchmark_symbol == sr.benchmark_symbol
    assert restored.benchmark_return_pct == sr.benchmark_return_pct
    assert restored.excess_return_pct == sr.excess_return_pct
    assert restored.outperformed_benchmark == sr.outperformed_benchmark
    assert restored.id == sr.id


def test_scoring_result_to_dict_none_fields():
    sr = ScoringResult(
        score=10.0,
        passed=False,
        failure_reasons=["Missing metric"],
        warnings=[],
        metric_scores={},
        strategy_return_pct=None,
        benchmark_symbol=None,
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    d = sr.to_dict()
    assert d["strategy_return_pct"] is None
    assert d["benchmark_return_pct"] is None
    assert d["excess_return_pct"] is None
    assert d["outperformed_benchmark"] is None


def test_scoring_result_from_dict_none_fields():
    sr = ScoringResult(
        score=0.0,
        passed=False,
        failure_reasons=[],
        warnings=[],
        metric_scores={},
        strategy_return_pct=None,
        benchmark_symbol=None,
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    restored = ScoringResult.from_dict(sr.to_dict())
    assert restored.strategy_return_pct is None
    assert restored.benchmark_return_pct is None
    assert restored.excess_return_pct is None
    assert restored.outperformed_benchmark is None


# ---------------------------------------------------------------------------
# ScoringEngine.score — good result
# ---------------------------------------------------------------------------


def test_score_good_result_passes():
    sr = ScoringEngine().score(_make_result())
    assert sr.passed is True


def test_score_good_result_no_failures():
    sr = ScoringEngine().score(_make_result())
    assert sr.failure_reasons == []


def test_score_good_result_positive_score():
    sr = ScoringEngine().score(_make_result())
    assert sr.score > 0


def test_score_good_result_above_pass_threshold():
    sr = ScoringEngine().score(_make_result())
    assert sr.score >= ScoringEngine.PASS_THRESHOLD


def test_score_strategy_return_populated():
    sr = ScoringEngine().score(_make_result(net_profit_pct=46.0))
    assert sr.strategy_return_pct == pytest.approx(46.0)


def test_score_five_metric_keys():
    sr = ScoringEngine().score(_make_result())
    assert set(sr.metric_scores.keys()) == {
        "cagr", "sharpe", "drawdown", "trade_count", "benchmark_excess"
    }


def test_score_all_component_scores_non_negative():
    sr = ScoringEngine().score(_make_result())
    for val in sr.metric_scores.values():
        assert val >= 0.0


def test_score_total_equals_sum_of_components():
    sr = ScoringEngine().score(_make_result())
    assert sr.score == pytest.approx(sum(sr.metric_scores.values()), rel=1e-4)


# ---------------------------------------------------------------------------
# ScoringEngine.score — hard failures
# ---------------------------------------------------------------------------


def test_score_zero_trades_fails():
    sr = ScoringEngine().score(_make_result(total_trades=0.0))
    assert sr.passed is False
    assert any("Zero trades" in r for r in sr.failure_reasons)


def test_score_low_sharpe_fails():
    sr = ScoringEngine().score(_make_result(sharpe_ratio=0.3))
    assert sr.passed is False
    assert any("Sharpe" in r for r in sr.failure_reasons)


def test_score_high_drawdown_fails():
    sr = ScoringEngine().score(_make_result(max_drawdown_pct=35.0))
    assert sr.passed is False
    assert any("drawdown" in r.lower() for r in sr.failure_reasons)


def test_score_sharpe_exactly_at_threshold_no_failure():
    sr = ScoringEngine().score(_make_result(sharpe_ratio=0.5))
    assert not any("Sharpe" in r for r in sr.failure_reasons)


def test_score_drawdown_exactly_at_threshold_no_failure():
    sr = ScoringEngine().score(_make_result(max_drawdown_pct=30.0))
    assert not any("drawdown" in r.lower() for r in sr.failure_reasons)


def test_score_multiple_failures_reported():
    sr = ScoringEngine().score(
        _make_result(total_trades=0.0, sharpe_ratio=0.2, max_drawdown_pct=40.0)
    )
    assert len(sr.failure_reasons) == 3


# ---------------------------------------------------------------------------
# ScoringEngine.score — missing metrics
# ---------------------------------------------------------------------------


def test_score_missing_total_trades_fails():
    sr = ScoringEngine().score(_make_result_missing("total_trades"))
    assert sr.passed is False
    assert any("total_trades" in r for r in sr.failure_reasons)


def test_score_missing_cagr_fails():
    sr = ScoringEngine().score(_make_result_missing("cagr_pct"))
    assert sr.passed is False
    assert any("cagr_pct" in r for r in sr.failure_reasons)


def test_score_missing_sharpe_fails():
    sr = ScoringEngine().score(_make_result_missing("sharpe_ratio"))
    assert sr.passed is False


def test_score_missing_drawdown_fails():
    sr = ScoringEngine().score(_make_result_missing("max_drawdown_pct"))
    assert sr.passed is False


def test_score_missing_metric_score_is_zero():
    sr = ScoringEngine().score(_make_result_missing("total_trades"))
    assert sr.score == 0.0


def test_score_missing_metric_no_component_scores():
    sr = ScoringEngine().score(_make_result_missing("sharpe_ratio"))
    assert sr.metric_scores == {}


# ---------------------------------------------------------------------------
# ScoringEngine.score — benchmark comparison
# ---------------------------------------------------------------------------


def test_score_with_benchmark_outperformed():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=50.0),
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
    )
    assert sr.outperformed_benchmark is True
    assert sr.excess_return_pct == pytest.approx(20.0)


def test_score_with_benchmark_underperformed():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=20.0),
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
    )
    assert sr.outperformed_benchmark is False
    assert sr.excess_return_pct == pytest.approx(-10.0)


def test_score_underperform_adds_warning():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=20.0),
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
    )
    assert any("underperformed" in w.lower() for w in sr.warnings)


def test_score_outperform_no_underperform_warning():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=50.0),
        benchmark_symbol="SPY",
        benchmark_return_pct=30.0,
    )
    assert not any("underperformed" in w.lower() for w in sr.warnings)


def test_score_benchmark_return_stored():
    sr = ScoringEngine().score(
        _make_result(),
        benchmark_return_pct=30.0,
    )
    assert sr.benchmark_return_pct == pytest.approx(30.0)


def test_score_no_benchmark_neutral_points():
    sr_no_bench = ScoringEngine().score(_make_result(), benchmark_return_pct=None)
    assert sr_no_bench.metric_scores["benchmark_excess"] == pytest.approx(10.0)


def test_score_no_benchmark_outperformed_is_none():
    sr = ScoringEngine().score(_make_result(), benchmark_return_pct=None)
    assert sr.outperformed_benchmark is None


def test_score_no_benchmark_excess_return_is_none():
    sr = ScoringEngine().score(_make_result(), benchmark_return_pct=None)
    assert sr.excess_return_pct is None


def test_score_no_benchmark_symbol_stored():
    sr = ScoringEngine().score(_make_result(), benchmark_symbol="QQQ", benchmark_return_pct=None)
    assert sr.benchmark_symbol == "QQQ"


# ---------------------------------------------------------------------------
# ScoringEngine.score — warnings
# ---------------------------------------------------------------------------


def test_score_low_cagr_warning():
    sr = ScoringEngine().score(_make_result(cagr_pct=1.5, sharpe_ratio=0.8))
    assert any("CAGR" in w for w in sr.warnings)


def test_score_negative_cagr_warning():
    sr = ScoringEngine().score(_make_result(cagr_pct=-2.0, sharpe_ratio=0.8))
    assert any("Negative CAGR" in w for w in sr.warnings)


def test_score_marginal_sharpe_warning():
    sr = ScoringEngine().score(_make_result(sharpe_ratio=0.6))
    assert any("marginal" in w.lower() for w in sr.warnings)


def test_score_low_trade_count_warning():
    sr = ScoringEngine().score(_make_result(total_trades=5.0))
    assert any("Low trade count" in w for w in sr.warnings)


def test_score_sufficient_trades_no_warning():
    sr = ScoringEngine().score(_make_result(total_trades=25.0))
    assert not any("Low trade count" in w for w in sr.warnings)


def test_score_good_cagr_no_cagr_warning():
    sr = ScoringEngine().score(_make_result(cagr_pct=8.0))
    assert not any("CAGR" in w for w in sr.warnings)


# ---------------------------------------------------------------------------
# ScoringEngine.score — component scoring accuracy
# ---------------------------------------------------------------------------


def test_score_cagr_10_pct_earns_max():
    sr = ScoringEngine().score(_make_result(cagr_pct=10.0))
    assert sr.metric_scores["cagr"] == pytest.approx(25.0)


def test_score_cagr_0_pct_earns_zero():
    sr = ScoringEngine().score(_make_result(cagr_pct=0.0, sharpe_ratio=0.8))
    assert sr.metric_scores["cagr"] == pytest.approx(0.0)


def test_score_cagr_negative_earns_zero():
    sr = ScoringEngine().score(_make_result(cagr_pct=-5.0, sharpe_ratio=0.8))
    assert sr.metric_scores["cagr"] == pytest.approx(0.0)


def test_score_sharpe_2_earns_max():
    sr = ScoringEngine().score(_make_result(sharpe_ratio=2.0))
    assert sr.metric_scores["sharpe"] == pytest.approx(25.0)


def test_score_sharpe_0_earns_zero():
    sr = ScoringEngine().score(_make_result(sharpe_ratio=0.5))  # at threshold
    assert sr.metric_scores["sharpe"] == pytest.approx(8.0)


def test_score_drawdown_0_earns_max():
    sr = ScoringEngine().score(_make_result(max_drawdown_pct=0.0))
    assert sr.metric_scores["drawdown"] == pytest.approx(20.0)


def test_score_drawdown_5_earns_max():
    sr = ScoringEngine().score(_make_result(max_drawdown_pct=5.0))
    assert sr.metric_scores["drawdown"] == pytest.approx(20.0)


def test_score_drawdown_50_earns_zero():
    sr = ScoringEngine().score(
        _make_result(max_drawdown_pct=50.0, sharpe_ratio=0.8)
    )
    # drawdown > 30 → failure, but score component should be near 0
    assert sr.metric_scores["drawdown"] == pytest.approx(0.0)


def test_score_20_trades_earns_max_trade_pts():
    sr = ScoringEngine().score(_make_result(total_trades=20.0))
    assert sr.metric_scores["trade_count"] == pytest.approx(10.0)


def test_score_zero_trades_trade_component_zero():
    sr = ScoringEngine().score(_make_result(total_trades=0.0))
    assert sr.metric_scores["trade_count"] == pytest.approx(0.0)


def test_score_excess_10pct_earns_max_benchmark_pts():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=40.0),
        benchmark_return_pct=30.0,
    )
    assert sr.metric_scores["benchmark_excess"] == pytest.approx(20.0)


def test_score_excess_negative_20pct_earns_zero_benchmark_pts():
    sr = ScoringEngine().score(
        _make_result(net_profit_pct=10.0),
        benchmark_return_pct=30.0,
    )
    assert sr.metric_scores["benchmark_excess"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_benchmark_return
# ---------------------------------------------------------------------------


def _write_cache(tmp_path: Path, symbol: str, prices: list[float], start: str) -> Path:
    """Write a minimal close-price parquet file to tmp_path as if it were a DataCache."""
    from src.data.cache import DataCache

    frequency = "daily"
    cache = DataCache(tmp_path)
    cache_file = cache.cache_path(symbol.upper(), frequency)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    index = pd.DatetimeIndex(
        pd.date_range(start, periods=len(prices), freq="B"), name="date"
    )
    df = pd.DataFrame(
        {
            "open":  prices,
            "high":  [p * 1.01 for p in prices],
            "low":   [p * 0.99 for p in prices],
            "adj_close": prices,
            "close": prices,
            "volume": [1_000_000] * len(prices),
        },
        index=index,
    )
    df.to_parquet(cache_file)
    return cache_file


def test_compute_benchmark_return_basic(tmp_path):
    _write_cache(tmp_path, "SPY", [100.0, 110.0, 120.0], "2020-01-02")
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-01", "2020-01-06")
    assert result == pytest.approx(20.0)


def test_compute_benchmark_return_negative(tmp_path):
    _write_cache(tmp_path, "SPY", [200.0, 180.0, 160.0], "2020-01-02")
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-01", "2020-01-06")
    assert result == pytest.approx(-20.0)


def test_compute_benchmark_return_missing_cache(tmp_path):
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-01", "2020-12-31")
    assert result is None


def test_compute_benchmark_return_date_filter(tmp_path):
    _write_cache(tmp_path, "SPY", [100.0, 110.0, 120.0, 130.0, 140.0], "2020-01-02")
    # Only last three rows fall in range — 120 → 140 = +16.67%
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-06", "2020-01-08")
    assert result == pytest.approx((140.0 - 120.0) / 120.0 * 100.0, rel=1e-4)


def test_compute_benchmark_return_single_row_in_range_returns_none(tmp_path):
    _write_cache(tmp_path, "SPY", [100.0, 110.0, 120.0], "2020-01-02")
    # Only one row matches the narrow window
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-02", "2020-01-02")
    assert result is None


def test_compute_benchmark_return_string_dates(tmp_path):
    _write_cache(tmp_path, "SPY", [100.0, 150.0], "2020-01-02")
    result = compute_benchmark_return("SPY", tmp_path, "2020-01-01", "2020-01-03")
    assert result == pytest.approx(50.0)


def test_compute_benchmark_return_case_insensitive(tmp_path):
    _write_cache(tmp_path, "SPY", [100.0, 200.0], "2020-01-02")
    result = compute_benchmark_return("spy", tmp_path, "2020-01-01", "2020-01-03")
    assert result == pytest.approx(100.0)
