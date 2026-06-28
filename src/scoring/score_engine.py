"""ScoringEngine — converts BacktestExecutionResult metrics into a 0–100 score.

Phase 5A: scoring only.  No AI, no online data fetches, no live trading.

Score breakdown (100 pts max with benchmark, 90 pts max without):
  CAGR             25 pts  piecewise linear: 0 % → 10 %+
  Sharpe Ratio     25 pts  piecewise linear: 0   → 2.0+
  Max Drawdown     20 pts  piecewise linear: 0 % → 50 %  (lower is better)
  Benchmark excess 20 pts  piecewise linear: −20 % → +10 %+
                           (neutral 10 pts when no benchmark provided)
  Trade count      10 pts  piecewise linear: 0 → 20+

Hard failures (passed = False, regardless of score):
  • Zero trades executed
  • Sharpe ratio < 0.50
  • Max drawdown > 30 %
  • Required metric missing

Pass condition: no hard failures AND score ≥ 50.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from src.backtesting.results import BacktestExecutionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _piecewise_linear(value: float, breakpoints: list[tuple[float, float]]) -> float:
    """Linearly interpolate *value* through *breakpoints*.

    Args:
        value:       Input value.
        breakpoints: Sorted list of (x, y) pairs with strictly increasing x.

    Returns:
        Interpolated y, clamped to the y of the first/last breakpoint.
    """
    if value <= breakpoints[0][0]:
        return breakpoints[0][1]
    if value >= breakpoints[-1][0]:
        return breakpoints[-1][1]
    for i in range(len(breakpoints) - 1):
        x0, y0 = breakpoints[i]
        x1, y1 = breakpoints[i + 1]
        if x0 <= value <= x1:
            t = (value - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return breakpoints[-1][1]  # unreachable


def compute_benchmark_return(
    symbol: str,
    cache_dir: str | Path,
    start_date: date | str,
    end_date: date | str,
) -> float | None:
    """Compute total return (%) for *symbol* from the local parquet cache.

    Reads the DataCache daily parquet file and computes
    (last_close − first_close) / first_close × 100 over the given date range.

    Args:
        symbol:     Ticker symbol (e.g. "SPY").
        cache_dir:  Root directory of the DataCache.
        start_date: First date of the period (inclusive).
        end_date:   Last date of the period (inclusive).

    Returns:
        Total return as a float percentage, or None if the cache file is
        missing or the date range contains fewer than two rows.
    """
    import pandas as pd

    from src.data.cache import DataCache

    if isinstance(start_date, str):
        start_date = date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)

    cache = DataCache(Path(cache_dir))
    cache_path = cache.cache_path(symbol.upper(), "daily")
    if not cache_path.exists():
        return None

    df = pd.read_parquet(cache_path)
    if "close" not in df.columns:
        return None

    mask = (df.index.date >= start_date) & (df.index.date <= end_date)
    df_range = df.loc[mask]
    if len(df_range) < 2:
        return None

    first_close = float(df_range["close"].iloc[0])
    last_close = float(df_range["close"].iloc[-1])
    if first_close == 0.0:
        return None

    return ((last_close - first_close) / first_close) * 100.0


# ---------------------------------------------------------------------------
# ScoringResult
# ---------------------------------------------------------------------------


@dataclass
class ScoringResult:
    """Output produced by ScoringEngine.score().

    Attributes:
        score:                  Aggregate score 0–100.
        passed:                 True when no hard failures and score ≥ 50.
        failure_reasons:        Hard failures that forced passed = False.
        warnings:               Non-fatal observations worth investigating.
        metric_scores:          Per-component points earned (keys: cagr,
                                sharpe, drawdown, trade_count, benchmark_excess).
        strategy_return_pct:    Net profit % from BacktestExecutionResult metrics.
        benchmark_symbol:       Benchmark ticker used for comparison.
        benchmark_return_pct:   Benchmark total return % over the same period.
        excess_return_pct:      strategy_return_pct − benchmark_return_pct.
        outperformed_benchmark: True when excess_return_pct > 0.
        id:                     UUID for this result.
        created_at:             UTC creation timestamp.
    """

    score: float
    passed: bool
    failure_reasons: list[str]
    warnings: list[str]
    metric_scores: dict[str, float]
    strategy_return_pct: float | None
    benchmark_symbol: str | None
    benchmark_return_pct: float | None
    excess_return_pct: float | None
    outperformed_benchmark: bool | None
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "score": self.score,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "warnings": list(self.warnings),
            "metric_scores": dict(self.metric_scores),
            "strategy_return_pct": self.strategy_return_pct,
            "benchmark_symbol": self.benchmark_symbol,
            "benchmark_return_pct": self.benchmark_return_pct,
            "excess_return_pct": self.excess_return_pct,
            "outperformed_benchmark": self.outperformed_benchmark,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoringResult:
        return cls(
            id=data["id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            score=float(data["score"]),
            passed=bool(data["passed"]),
            failure_reasons=list(data["failure_reasons"]),
            warnings=list(data["warnings"]),
            metric_scores={k: float(v) for k, v in data["metric_scores"].items()},
            strategy_return_pct=(
                float(data["strategy_return_pct"])
                if data.get("strategy_return_pct") is not None
                else None
            ),
            benchmark_symbol=data.get("benchmark_symbol"),
            benchmark_return_pct=(
                float(data["benchmark_return_pct"])
                if data.get("benchmark_return_pct") is not None
                else None
            ),
            excess_return_pct=(
                float(data["excess_return_pct"])
                if data.get("excess_return_pct") is not None
                else None
            ),
            outperformed_benchmark=data.get("outperformed_benchmark"),
        )


# ---------------------------------------------------------------------------
# Score component breakpoints
# ---------------------------------------------------------------------------

_BP_CAGR: list[tuple[float, float]] = [
    (0.0,   0.0),
    (2.0,   8.0),
    (5.0,  16.0),
    (10.0, 25.0),
]

_BP_SHARPE: list[tuple[float, float]] = [
    (0.0,   0.0),
    (0.5,   8.0),
    (1.0,  16.0),
    (2.0,  25.0),
]

_BP_DRAWDOWN: list[tuple[float, float]] = [  # drawdown_pct is positive; lower = better
    ( 0.0, 20.0),
    ( 5.0, 20.0),
    (15.0, 12.0),
    (30.0,  3.0),
    (50.0,  0.0),
]

_BP_TRADES: list[tuple[float, float]] = [
    ( 0.0,  0.0),
    ( 1.0,  2.0),
    ( 5.0,  5.0),
    (20.0, 10.0),
]

_BP_BENCHMARK_EXCESS: list[tuple[float, float]] = [
    (-20.0,  0.0),
    (  0.0,  8.0),
    ( 10.0, 20.0),
]

_BENCHMARK_NEUTRAL = 10.0  # pts awarded when benchmark_return_pct is unavailable
_PASS_THRESHOLD = 50.0


# ---------------------------------------------------------------------------
# ScoringEngine
# ---------------------------------------------------------------------------


class ScoringEngine:
    """Scores a BacktestExecutionResult on a 0–100 scale.

    Usage::

        engine = ScoringEngine()
        sr = engine.score(backtest_result, benchmark_return_pct=46.0)
        print(sr.score, sr.passed)
    """

    PASS_THRESHOLD: float = _PASS_THRESHOLD

    def score(
        self,
        result: BacktestExecutionResult,
        benchmark_symbol: str | None = "SPY",
        benchmark_return_pct: float | None = None,
    ) -> ScoringResult:
        """Convert *result* metrics into a ScoringResult.

        Args:
            result:               Execution result from a BacktestEngine run.
            benchmark_symbol:     Ticker used for labelling (e.g. "SPY").
            benchmark_return_pct: Total benchmark return % over the same period.
                                  Pass None to skip benchmark comparison; the
                                  benchmark component will award a neutral 10 pts.

        Returns:
            ScoringResult with score, passed, failure_reasons, warnings, and
            all benchmark comparison fields populated.
        """
        metrics = result.metrics
        failure_reasons: list[str] = []
        warnings_out: list[str] = []
        metric_scores: dict[str, float] = {}

        # --- Guard: required metrics present ---
        required_keys = {"total_trades", "cagr_pct", "sharpe_ratio", "max_drawdown_pct"}
        missing = required_keys - set(metrics)
        if missing:
            for key in sorted(missing):
                failure_reasons.append(f"Missing required metric: {key}")
            return ScoringResult(
                score=0.0,
                passed=False,
                failure_reasons=failure_reasons,
                warnings=warnings_out,
                metric_scores=metric_scores,
                strategy_return_pct=metrics.get("net_profit_pct"),
                benchmark_symbol=benchmark_symbol,
                benchmark_return_pct=benchmark_return_pct,
                excess_return_pct=None,
                outperformed_benchmark=None,
            )

        total_trades = float(metrics["total_trades"])
        cagr_pct = float(metrics["cagr_pct"])
        sharpe = float(metrics["sharpe_ratio"])
        drawdown_pct = float(metrics["max_drawdown_pct"])  # positive value
        net_profit_pct: float | None = (
            float(metrics["net_profit_pct"]) if "net_profit_pct" in metrics else None
        )

        # --- Hard failures ---
        if total_trades == 0.0:
            failure_reasons.append("Zero trades executed")
        if sharpe < 0.5:
            failure_reasons.append(
                f"Sharpe ratio below threshold (0.50): {sharpe:.3f}"
            )
        if drawdown_pct > 30.0:
            failure_reasons.append(
                f"Max drawdown above threshold (30%): {drawdown_pct:.1f}%"
            )

        # --- Component: CAGR (max 25 pts) ---
        metric_scores["cagr"] = round(_piecewise_linear(cagr_pct, _BP_CAGR), 4)

        # --- Component: Sharpe (max 25 pts) ---
        metric_scores["sharpe"] = round(_piecewise_linear(sharpe, _BP_SHARPE), 4)

        # --- Component: Drawdown (max 20 pts; lower drawdown = higher score) ---
        metric_scores["drawdown"] = round(
            _piecewise_linear(drawdown_pct, _BP_DRAWDOWN), 4
        )

        # --- Component: Trade count (max 10 pts) ---
        metric_scores["trade_count"] = round(
            _piecewise_linear(total_trades, _BP_TRADES), 4
        )

        # --- Component: Benchmark excess return (max 20 pts, or neutral 10) ---
        excess_return_pct: float | None = None
        outperformed: bool | None = None

        if benchmark_return_pct is not None and net_profit_pct is not None:
            excess_return_pct = net_profit_pct - benchmark_return_pct
            outperformed = excess_return_pct > 0.0
            benchmark_score = _piecewise_linear(excess_return_pct, _BP_BENCHMARK_EXCESS)
            if not outperformed:
                warnings_out.append(
                    f"Strategy underperformed benchmark {benchmark_symbol}: "
                    f"excess return = {excess_return_pct:.2f}%"
                )
        else:
            benchmark_score = _BENCHMARK_NEUTRAL

        metric_scores["benchmark_excess"] = round(benchmark_score, 4)

        # --- Non-fatal warnings ---
        if cagr_pct < 0.0:
            warnings_out.append(f"Negative CAGR: {cagr_pct:.2f}%")
        elif cagr_pct < 3.0:
            warnings_out.append(f"CAGR below 3%: {cagr_pct:.2f}%")

        if 0.5 <= sharpe < 0.7:
            warnings_out.append(f"Sharpe ratio marginal (0.50–0.70): {sharpe:.3f}")

        if 0 < total_trades < 10:
            warnings_out.append(
                f"Low trade count ({int(total_trades)}); "
                "results may not be statistically robust"
            )

        # --- Aggregate ---
        total_score = round(sum(metric_scores.values()), 4)
        passed = not failure_reasons and total_score >= _PASS_THRESHOLD

        return ScoringResult(
            score=total_score,
            passed=passed,
            failure_reasons=failure_reasons,
            warnings=warnings_out,
            metric_scores=metric_scores,
            strategy_return_pct=net_profit_pct,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return_pct,
            excess_return_pct=(
                round(excess_return_pct, 4) if excess_return_pct is not None else None
            ),
            outperformed_benchmark=outperformed,
        )
