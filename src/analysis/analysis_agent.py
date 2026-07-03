"""AnalysisAgent — deterministic rule-based backtest analysis.

Phase 5B: fully deterministic, no LLM calls, no online lookups.

Inputs:   StrategySpec (optional), BacktestExecutionResult, ScoringResult
Outputs:  AnalysisReport

All output is reproducible: calling analyze() twice with identical inputs
produces identical text fields (id and generated_at differ as expected).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.backtesting.results import BacktestExecutionResult
from src.scoring.score_engine import ScoringResult

from .analysis_report import GENERATOR, VERSION, AnalysisReport

if TYPE_CHECKING:
    from src.core.models import StrategySpec


class AnalysisAgent:
    """Rule-based backtest analysis agent.

    Converts a (StrategySpec, BacktestExecutionResult, ScoringResult) triple
    into a structured AnalysisReport with human-readable text fields.

    All output is fully deterministic for a given set of inputs; id and
    generated_at are the only non-deterministic fields.

    Class attributes:
        VERSION:   Report schema version produced by this agent (1).
        GENERATOR: Generator identifier embedded in every report ("rule_based_v1").
    """

    VERSION: int = VERSION
    GENERATOR: str = GENERATOR

    def analyze(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
        experiment_id: str | None = None,
    ) -> AnalysisReport:
        """Analyse a completed backtest and return a structured AnalysisReport.

        Args:
            strategy_spec:   StrategySpec used for the backtest. When None the
                             strategy name is taken from backtest_result.
            backtest_result: Execution result from a BacktestEngine run.
            scoring_result:  ScoringResult produced by ScoringEngine.score().
            experiment_id:   Optional experiment UUID to embed in the report.

        Returns:
            AnalysisReport with all fields populated.
        """
        metrics = backtest_result.metrics

        strategy_name = (
            strategy_spec.name
            if strategy_spec is not None
            else backtest_result.strategy_name
        )

        # --- Unpack key values (safe defaults keep rules well-defined) ---
        total_trades = float(metrics.get("total_trades", 0.0))
        cagr_pct = float(metrics.get("cagr_pct", 0.0))
        sharpe = float(metrics.get("sharpe_ratio", 0.0))
        drawdown_pct = float(metrics.get("max_drawdown_pct", 0.0))  # positive
        net_profit_pct: float | None = (
            float(metrics["net_profit_pct"]) if "net_profit_pct" in metrics else None
        )

        score = scoring_result.score
        passed = scoring_result.passed
        excess_return = scoring_result.excess_return_pct
        outperformed = scoring_result.outperformed_benchmark
        benchmark_return = scoring_result.benchmark_return_pct
        benchmark_symbol = (
            scoring_result.benchmark_symbol
            or (strategy_spec.benchmark if strategy_spec is not None else None)
            or "benchmark"
        )

        # --- Build report sections ---
        overall_assessment = self._overall_assessment(score, passed)
        strengths = self._strengths(
            score, cagr_pct, sharpe, drawdown_pct, total_trades,
            excess_return, outperformed, benchmark_symbol,
        )
        weaknesses = self._weaknesses(
            score, passed, cagr_pct, sharpe, drawdown_pct, total_trades,
            excess_return, outperformed, net_profit_pct, benchmark_symbol,
        )
        risk_assessment = self._risk_assessment(drawdown_pct, sharpe)
        benchmark_assessment = self._benchmark_assessment(
            excess_return, outperformed, benchmark_symbol, benchmark_return,
        )
        suggested_improvements = self._suggested_improvements(
            cagr_pct, sharpe, drawdown_pct, total_trades, excess_return, outperformed,
        )

        # Warnings: scoring warnings + analysis-level data-quality notes
        warnings: list[str] = list(scoring_result.warnings)
        if total_trades == 0:
            warnings.append(
                "No trades executed; verify strategy logic, signal parameters, and date range."
            )
        elif total_trades < 10:
            warnings.append(
                f"Low trade count ({int(total_trades)}) reduces statistical confidence in these results."
            )
        required = {"total_trades", "cagr_pct", "sharpe_ratio", "max_drawdown_pct"}
        missing_metrics = required - set(metrics)
        if missing_metrics:
            warnings.append(
                f"Missing metrics ({', '.join(sorted(missing_metrics))}); "
                "some analysis sections may be unreliable."
            )

        confidence_score = self._confidence_score(total_trades, metrics)
        executive_summary = self._executive_summary(
            strategy_name, overall_assessment, score, cagr_pct, sharpe,
            drawdown_pct, excess_return, outperformed, benchmark_symbol,
            strategy_spec=strategy_spec,
        )

        supporting_metrics: dict[str, Any] = {
            "score": score,
            "passed": passed,
            "total_trades": total_trades,
            "cagr_pct": cagr_pct,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": drawdown_pct,
            "net_profit_pct": net_profit_pct,
            "benchmark_return_pct": benchmark_return,
            "excess_return_pct": excess_return,
            "outperformed_benchmark": outperformed,
            "metric_scores": dict(scoring_result.metric_scores),
            # In-sample / out-of-sample date ranges from StrategySpec (when available).
            # Populated so downstream tooling can identify what period was tested and
            # what period remains to be validated out-of-sample.
            "in_sample_start": None,
            "in_sample_end": None,
            "out_of_sample_start": None,
            "out_of_sample_end": None,
            "oos_sharpe": None,   # reserved for future OOS backtest
            "oos_score": None,    # reserved for future OOS backtest
        }
        if strategy_spec is not None:
            supporting_metrics["in_sample_start"] = strategy_spec.in_sample_start.isoformat()
            supporting_metrics["in_sample_end"] = strategy_spec.in_sample_end.isoformat()
            supporting_metrics["out_of_sample_start"] = strategy_spec.out_of_sample_start.isoformat()
            supporting_metrics["out_of_sample_end"] = strategy_spec.out_of_sample_end.isoformat()

        return AnalysisReport(
            strategy_name=strategy_name,
            executive_summary=executive_summary,
            overall_assessment=overall_assessment,
            strengths=strengths,
            weaknesses=weaknesses,
            risk_assessment=risk_assessment,
            benchmark_assessment=benchmark_assessment,
            suggested_improvements=suggested_improvements,
            warnings=warnings,
            confidence_score=confidence_score,
            supporting_metrics=supporting_metrics,
            experiment_id=experiment_id,
            version=self.VERSION,
            generator=self.GENERATOR,
        )

    # -----------------------------------------------------------------------
    # Private helpers — each maps input values to a report section
    # -----------------------------------------------------------------------

    @staticmethod
    def _overall_assessment(score: float, passed: bool) -> str:
        if not passed or score < 50:
            return "weak"
        if score >= 70:
            return "strong"
        if score >= 60:
            return "acceptable"
        return "marginal"

    @staticmethod
    def _strengths(
        score: float,
        cagr_pct: float,
        sharpe: float,
        drawdown_pct: float,
        total_trades: float,
        excess_return: float | None,
        outperformed: bool | None,
        benchmark_symbol: str,
    ) -> list[str]:
        out: list[str] = []

        if score >= 70:
            out.append(f"Strong overall score: {score:.0f}/100")
        elif score >= 60:
            out.append(f"Above-average score: {score:.0f}/100")

        if sharpe >= 1.5:
            out.append(f"Strong risk-adjusted returns (Sharpe: {sharpe:.2f})")
        elif sharpe >= 1.0:
            out.append(f"Acceptable risk-adjusted returns (Sharpe: {sharpe:.2f})")

        if cagr_pct >= 10:
            out.append(f"Strong compounding annual return ({cagr_pct:.1f}%)")
        elif cagr_pct >= 5:
            out.append(f"Positive compounding annual return ({cagr_pct:.1f}%)")

        if drawdown_pct <= 10:
            out.append(f"Controlled maximum drawdown ({drawdown_pct:.1f}%)")

        if total_trades >= 20:
            out.append(
                f"Sufficient trade history for statistical analysis ({int(total_trades)} trades)"
            )

        if outperformed is True and excess_return is not None:
            out.append(f"Outperformed {benchmark_symbol} by {excess_return:.1f}%")

        return out

    @staticmethod
    def _weaknesses(
        score: float,
        passed: bool,
        cagr_pct: float,
        sharpe: float,
        drawdown_pct: float,
        total_trades: float,
        excess_return: float | None,
        outperformed: bool | None,
        net_profit_pct: float | None,
        benchmark_symbol: str,
    ) -> list[str]:
        out: list[str] = []

        if not passed:
            out.append(f"Did not meet passing criteria (score: {score:.0f}/100)")
        elif score < 60:
            out.append(f"Marginal overall score: {score:.0f}/100")

        if total_trades == 0:
            out.append(
                "No trades executed — strategy may have no signals in the tested period"
            )
        elif total_trades < 10:
            out.append(
                f"Insufficient trade count ({int(total_trades)}) for reliable performance estimates"
            )

        if sharpe < 0.5:
            out.append(
                f"Inadequate risk-adjusted returns (Sharpe: {sharpe:.2f})"
            )
        elif sharpe < 0.7:
            out.append(f"Marginal risk-adjusted returns (Sharpe: {sharpe:.2f})")

        if drawdown_pct > 30:
            out.append(
                f"Unacceptable maximum drawdown ({drawdown_pct:.1f}%) — exceeds the 30% threshold"
            )
        elif drawdown_pct > 20:
            out.append(f"Elevated maximum drawdown ({drawdown_pct:.1f}%)")

        if cagr_pct < 0:
            out.append(f"Negative CAGR ({cagr_pct:.1f}%)")
        elif cagr_pct < 3:
            out.append(f"Low CAGR ({cagr_pct:.1f}%)")

        if outperformed is False and excess_return is not None:
            if net_profit_pct is not None and net_profit_pct > 0:
                out.append(
                    f"Profitable but underperformed {benchmark_symbol} by {abs(excess_return):.1f}%"
                )
            else:
                out.append(f"Underperformed {benchmark_symbol} by {abs(excess_return):.1f}%")

        return out

    @staticmethod
    def _risk_assessment(drawdown_pct: float, sharpe: float) -> str:
        if drawdown_pct > 30 or sharpe < 0.5:
            level = "HIGH"
        elif drawdown_pct > 20 or sharpe < 0.7:
            level = "ELEVATED"
        elif drawdown_pct > 10:
            level = "MODERATE"
        else:
            level = "LOW"

        if drawdown_pct > 30:
            dd_desc = (
                f"Maximum drawdown of {drawdown_pct:.1f}% significantly exceeds acceptable bounds."
            )
        elif drawdown_pct > 20:
            dd_desc = f"Maximum drawdown of {drawdown_pct:.1f}% is elevated."
        elif drawdown_pct > 10:
            dd_desc = (
                f"Maximum drawdown of {drawdown_pct:.1f}% is within acceptable bounds "
                "but could be improved."
            )
        else:
            dd_desc = f"Maximum drawdown of {drawdown_pct:.1f}% is well-controlled."

        if sharpe >= 1.0:
            sharpe_desc = (
                f"Sharpe ratio of {sharpe:.2f} reflects adequate return-per-unit-risk."
            )
        elif sharpe >= 0.5:
            sharpe_desc = f"Sharpe ratio of {sharpe:.2f} is marginal."
        else:
            sharpe_desc = (
                f"Sharpe ratio of {sharpe:.2f} indicates poor risk-adjusted returns."
            )

        return f"Risk level: {level}. {dd_desc} {sharpe_desc}"

    @staticmethod
    def _benchmark_assessment(
        excess_return: float | None,
        outperformed: bool | None,
        benchmark_symbol: str,
        benchmark_return: float | None,
    ) -> str:
        if excess_return is None or outperformed is None:
            if benchmark_return is None:
                return (
                    f"No benchmark return data available for {benchmark_symbol}. "
                    "Provide a benchmark return via --benchmark-return to enable comparison."
                )
            return "Benchmark comparison could not be computed."

        if outperformed:
            if excess_return >= 10:
                return (
                    f"Strong benchmark outperformance: strategy exceeded {benchmark_symbol} "
                    f"by {excess_return:.1f}%, representing meaningful alpha over buy-and-hold."
                )
            return (
                f"Strategy outperformed {benchmark_symbol} by {excess_return:.1f}%, "
                "indicating positive alpha over buy-and-hold."
            )

        if abs(excess_return) <= 5:
            return (
                f"Strategy marginally underperformed {benchmark_symbol} by {abs(excess_return):.1f}%. "
                "Risk-adjusted differences or lower volatility may still justify the strategy."
            )
        return (
            f"Strategy underperformed {benchmark_symbol} by {abs(excess_return):.1f}%. "
            "A simple buy-and-hold position would have been more profitable."
        )

    @staticmethod
    def _suggested_improvements(
        cagr_pct: float,
        sharpe: float,
        drawdown_pct: float,
        total_trades: float,
        excess_return: float | None,
        outperformed: bool | None,
    ) -> list[str]:
        out: list[str] = []

        if drawdown_pct > 30:
            out.append(
                "Implement strict stop-loss rules or maximum position sizing constraints "
                "to reduce drawdown below 30%."
            )
        elif drawdown_pct > 20:
            out.append(
                "Consider adding trailing stop-loss rules or volatility-based position sizing "
                "to reduce drawdown."
            )

        if sharpe < 0.5:
            out.append(
                "Redesign entry and exit conditions to improve risk-adjusted returns. "
                "A Sharpe below 0.50 indicates excess volatility relative to returns."
            )
        elif sharpe < 0.8:
            out.append(
                "Refine entry timing or add signal filters to reduce false signals "
                "and improve the Sharpe ratio."
            )

        if total_trades == 0:
            out.append(
                "Verify strategy logic: no trades were generated. "
                "Check signal parameters, universe coverage, and date range."
            )
        elif total_trades < 10:
            out.append(
                "Test over a longer historical period or increase signal frequency "
                "to generate a larger trade sample (target: ≥20 trades)."
            )

        if outperformed is False and excess_return is not None:
            out.append(
                "Reassess the strategy's edge versus buy-and-hold. "
                "Consider adding regime filters or multi-asset diversification."
            )

        if 0 <= cagr_pct < 3:
            out.append(
                "Investigate higher-return signal combinations or apply leverage "
                "(with appropriate risk controls) to improve CAGR."
            )

        if drawdown_pct > 20 and sharpe < 0.8:
            out.append(
                "The combination of elevated drawdown and low Sharpe suggests the strategy "
                "may be over-fit or signal-sparse; consider a regime filter such as "
                "VIX-based or trend-strength gating."
            )

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for item in out:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        return unique

    @staticmethod
    def _confidence_score(total_trades: float, metrics: dict) -> float:
        required = {"total_trades", "cagr_pct", "sharpe_ratio", "max_drawdown_pct"}
        if required - set(metrics):
            return 0.1

        if total_trades == 0:
            return 0.0
        if total_trades < 5:
            return 0.2
        if total_trades < 10:
            return 0.4
        if total_trades < 20:
            return 0.6
        if total_trades < 30:
            return 0.75
        return 0.9

    @staticmethod
    def _executive_summary(
        strategy_name: str,
        overall_assessment: str,
        score: float,
        cagr_pct: float,
        sharpe: float,
        drawdown_pct: float,
        excess_return: float | None,
        outperformed: bool | None,
        benchmark_symbol: str,
        strategy_spec: "StrategySpec | None" = None,
    ) -> str:
        assessment_sentences = {
            "strong":     f"{strategy_name} is a strong candidate with a score of {score:.0f}/100.",
            "acceptable": f"{strategy_name} is an acceptable strategy with a score of {score:.0f}/100.",
            "marginal":   f"{strategy_name} is a marginal strategy with a score of {score:.0f}/100.",
            "weak":       f"{strategy_name} did not meet passing criteria, scoring {score:.0f}/100.",
        }
        s1 = assessment_sentences[overall_assessment]

        if cagr_pct >= 0:
            s2 = (
                f"The strategy produced a CAGR of {cagr_pct:.1f}% "
                f"with a Sharpe ratio of {sharpe:.2f} and a maximum drawdown of {drawdown_pct:.1f}%."
            )
        else:
            s2 = (
                f"The strategy produced a negative CAGR of {cagr_pct:.1f}% "
                f"and a maximum drawdown of {drawdown_pct:.1f}%."
            )

        if excess_return is not None and outperformed is not None:
            if outperformed:
                s3 = f"It outperformed {benchmark_symbol} by {excess_return:.1f}%."
            else:
                s3 = f"It underperformed {benchmark_symbol} by {abs(excess_return):.1f}%."
        else:
            s3 = "No benchmark comparison was available."

        # Append OOS period note when strategy spec provides date ranges.
        oos_note = ""
        if strategy_spec is not None:
            oos_note = (
                f" Evaluated in-sample through {strategy_spec.in_sample_end}; "
                f"out-of-sample period {strategy_spec.out_of_sample_start} to "
                f"{strategy_spec.out_of_sample_end} is pending validation."
            )

        return f"{s1} {s2} {s3}{oos_note}"
