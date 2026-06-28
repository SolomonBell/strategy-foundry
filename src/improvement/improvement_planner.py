"""ImprovementPlanner — deterministic rule-based strategy improvement planner.

Phase 5C: fully deterministic, no LLM calls, no online lookups.

Inputs:   StrategySpec (optional), BacktestExecutionResult, ScoringResult,
          AnalysisReport
Outputs:  ImprovementPlan

Each rule examines a specific metric and proposes structured changes to the
StrategySpec when a threshold is breached. Rules never mutate the spec.
The plan is a proposal-only document.

Rules implemented:
  1. Low trade count   — reduce SMA-style signal lookbacks by ~30% (min 5)
  2. High drawdown     — tighten stop_loss_pct to -0.08
  3. Low Sharpe        — propose trend-strength / volatility entry filter
  4. Benchmark under-  — propose market regime filter based on benchmark MA
     performance
  5. Low CAGR          — propose universe expansion or entry threshold review
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult
from src.scoring.score_engine import ScoringResult

from .improvement_plan import GENERATOR, VERSION, ImprovementChange, ImprovementPlan

if TYPE_CHECKING:
    from src.core.models import SignalDefinition, StrategySpec


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_sma_style(signal: "SignalDefinition") -> bool:
    """Return True if *signal* appears to be a moving-average-based signal."""
    name_l = signal.name.lower()
    desc_l = signal.description.lower()
    keywords = ("sma", "ema", "moving average", "ma_")
    return any(kw in name_l or kw in desc_l for kw in keywords)


# ---------------------------------------------------------------------------
# ImprovementPlanner
# ---------------------------------------------------------------------------


class ImprovementPlanner:
    """Rule-based improvement planner for backtested strategies.

    Converts a (StrategySpec, BacktestExecutionResult, ScoringResult,
    AnalysisReport) quad into an ImprovementPlan with structured change
    proposals.

    No StrategySpec is ever mutated. All changes are advisory only.
    All output is deterministic for a given set of inputs; id and
    generated_at are the only non-deterministic fields.

    Class attributes:
        VERSION:   Plan schema version produced by this planner (1).
        GENERATOR: Generator identifier embedded in every plan ("rule_based_v1").
    """

    VERSION: int = VERSION
    GENERATOR: str = GENERATOR

    def plan(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
        analysis_report: AnalysisReport,
    ) -> ImprovementPlan:
        """Produce a structured ImprovementPlan for the given backtest artifacts.

        Args:
            strategy_spec:   StrategySpec used for the backtest. When None,
                             the strategy name is taken from backtest_result.
            backtest_result: Execution result from a BacktestEngine run.
            scoring_result:  ScoringResult produced by ScoringEngine.score().
            analysis_report: AnalysisReport produced by AnalysisAgent.analyze().

        Returns:
            ImprovementPlan with a list of proposed changes and metadata.
        """
        metrics: dict[str, Any] = backtest_result.metrics

        strategy_name = (
            strategy_spec.name
            if strategy_spec is not None
            else backtest_result.strategy_name
        )
        strategy_id: str | None = (
            strategy_spec.id if strategy_spec is not None else None
        )

        total_trades = float(metrics.get("total_trades", 0.0))
        cagr_pct = float(metrics.get("cagr_pct", 0.0))
        sharpe = float(metrics.get("sharpe_ratio", 0.0))
        drawdown_pct = float(metrics.get("max_drawdown_pct", 0.0))

        excess_return = scoring_result.excess_return_pct
        benchmark_symbol = (
            scoring_result.benchmark_symbol
            or (strategy_spec.benchmark if strategy_spec is not None else None)
            or "benchmark"
        )

        # --- Apply all rules ---
        changes: list[ImprovementChange] = []
        changes.extend(self._rule_low_trade_count(total_trades, strategy_spec))
        changes.extend(self._rule_high_drawdown(drawdown_pct, strategy_spec))
        changes.extend(self._rule_low_sharpe(sharpe, strategy_spec))
        changes.extend(
            self._rule_benchmark_underperformance(
                excess_return, benchmark_symbol, strategy_spec
            )
        )
        changes.extend(self._rule_low_cagr(cagr_pct, strategy_spec))

        # --- Metadata ---
        rationale = self._build_rationale(
            scoring_result.score,
            scoring_result.passed,
            total_trades,
            cagr_pct,
            sharpe,
            drawdown_pct,
            excess_return,
            changes,
        )
        expected_impact = self._expected_overall_impact(changes)
        confidence = self._plan_confidence_score(analysis_report)

        # --- Warnings ---
        warnings: list[str] = []
        if total_trades == 0:
            warnings.append(
                "No trades executed; improvement proposals are speculative "
                "without trade data to anchor them."
            )
        elif total_trades < 5:
            warnings.append(
                f"Very low trade count ({int(total_trades)}); proposals have "
                "limited statistical support."
            )
        if not changes:
            warnings.append(
                "No specific parameter changes identified. "
                "Strategy may require structural redesign rather than parameter tuning."
            )

        return ImprovementPlan(
            source_strategy_id=strategy_id,
            source_strategy_name=strategy_name,
            source_score=scoring_result.score,
            source_passed=scoring_result.passed,
            changes=changes,
            rationale=rationale,
            expected_overall_impact=expected_impact,
            confidence_score=confidence,
            warnings=warnings,
        )

    # -----------------------------------------------------------------------
    # Rules — each returns a (possibly empty) list of ImprovementChanges
    # -----------------------------------------------------------------------

    @staticmethod
    def _rule_low_trade_count(
        total_trades: float,
        spec: "StrategySpec | None",
    ) -> list[ImprovementChange]:
        """Reduce SMA-style signal lookbacks to generate more signals."""
        if total_trades >= 10:
            return []
        if spec is None or not spec.signals:
            return []

        changes: list[ImprovementChange] = []
        for i, signal in enumerate(spec.signals):
            if not _is_sma_style(signal):
                continue
            old_lb = signal.lookback
            new_lb = max(5, round(old_lb * 0.7))
            if new_lb == old_lb:
                continue
            changes.append(
                ImprovementChange(
                    field_path=f"signals[{i}].lookback",
                    old_value=old_lb,
                    proposed_value=new_lb,
                    reason=(
                        f"Low trade count ({int(total_trades)}); reducing "
                        f"lookback from {old_lb} to {new_lb} generates more "
                        "frequent crossover signals and reduces indicator lag"
                    ),
                    expected_impact=(
                        "Increase trade frequency by shortening the moving "
                        "average window, producing signals on shorter cycles"
                    ),
                    confidence=0.5,
                )
            )
        return changes

    @staticmethod
    def _rule_high_drawdown(
        drawdown_pct: float,
        spec: "StrategySpec | None",
    ) -> list[ImprovementChange]:
        """Propose a tighter stop-loss when drawdown exceeds 30%."""
        if drawdown_pct <= 30.0:
            return []

        old_stop = spec.stop_loss_pct if spec is not None else None
        proposed = -0.08

        # No change needed if already at or tighter than proposed
        if old_stop is not None and old_stop >= proposed:
            return []

        return [
            ImprovementChange(
                field_path="stop_loss_pct",
                old_value=old_stop,
                proposed_value=proposed,
                reason=(
                    f"Max drawdown ({drawdown_pct:.1f}%) exceeds the 30% "
                    "threshold; a tighter per-trade stop-loss limits losses "
                    "before they compound into large portfolio drawdowns"
                ),
                expected_impact=(
                    "Reduce maximum drawdown by exiting losing positions "
                    "at -8% per trade rather than allowing larger losses"
                ),
                confidence=0.7,
            )
        ]

    @staticmethod
    def _rule_low_sharpe(
        sharpe: float,
        spec: "StrategySpec | None",
    ) -> list[ImprovementChange]:
        """Propose a trend-strength or volatility filter when Sharpe < 0.5."""
        if sharpe >= 0.5:
            return []

        old_entry = spec.entry_rules if spec is not None else None

        return [
            ImprovementChange(
                field_path="entry_rules",
                old_value=old_entry,
                proposed_value=(
                    "Append a trend-strength or volatility filter to existing "
                    "entry rules: enter only when a momentum indicator "
                    "(e.g., 14-period ADX above 20) or volatility condition "
                    "(e.g., ATR above its 20-day average) confirms directional "
                    "momentum. This reduces false entries in choppy, "
                    "low-momentum markets."
                ),
                reason=(
                    f"Sharpe ratio ({sharpe:.2f}) is below 0.50; filtering "
                    "low-quality signal entries should reduce volatility "
                    "relative to returns"
                ),
                expected_impact=(
                    "Improve risk-adjusted returns (Sharpe) by entering only "
                    "when trend momentum is confirmed, avoiding trades in "
                    "directionless market conditions"
                ),
                confidence=0.5,
            )
        ]

    @staticmethod
    def _rule_benchmark_underperformance(
        excess_return_pct: float | None,
        benchmark_symbol: str,
        spec: "StrategySpec | None",
    ) -> list[ImprovementChange]:
        """Propose a regime filter when strategy underperforms the benchmark."""
        if excess_return_pct is None or excess_return_pct >= 0.0:
            return []

        old_entry = spec.entry_rules if spec is not None else None

        return [
            ImprovementChange(
                field_path="entry_rules",
                old_value=old_entry,
                proposed_value=(
                    f"Append a market regime filter to existing entry rules: "
                    f"initiate new positions only when {benchmark_symbol} "
                    f"price is above its 200-day simple moving average. "
                    f"Avoid opening long positions when the benchmark is "
                    f"in a sustained downtrend."
                ),
                reason=(
                    f"Strategy underperformed {benchmark_symbol} by "
                    f"{abs(excess_return_pct):.1f}%; a regime filter avoids "
                    "taking positions during adverse market conditions"
                ),
                expected_impact=(
                    f"Reduce drawdown and improve benchmark-relative returns "
                    f"by sitting out periods when {benchmark_symbol} is below "
                    "its long-term trend"
                ),
                confidence=0.6,
            )
        ]

    @staticmethod
    def _rule_low_cagr(
        cagr_pct: float,
        spec: "StrategySpec | None",
    ) -> list[ImprovementChange]:
        """Propose universe expansion or entry review when CAGR < 3%."""
        if cagr_pct >= 3.0:
            return []

        old_universe = spec.universe if spec is not None else None

        return [
            ImprovementChange(
                field_path="universe",
                old_value=old_universe,
                proposed_value=(
                    "Review the current universe for higher-return instruments, "
                    "or expand to include additional correlated assets "
                    "(e.g., sector ETFs, growth-oriented equities, or "
                    "international equity ETFs) to increase return potential "
                    "without fundamentally changing the strategy logic"
                ),
                reason=(
                    f"CAGR of {cagr_pct:.1f}% is below 3%; the return is "
                    "insufficient relative to passive buy-and-hold alternatives"
                ),
                expected_impact=(
                    "Increase annual compounding return by accessing "
                    "higher-return instruments while retaining the "
                    "strategy's existing signal logic"
                ),
                confidence=0.4,
            )
        ]

    # -----------------------------------------------------------------------
    # Metadata builders
    # -----------------------------------------------------------------------

    @staticmethod
    def _build_rationale(
        score: float,
        passed: bool,
        total_trades: float,
        cagr_pct: float,
        sharpe: float,
        drawdown_pct: float,
        excess_return_pct: float | None,
        changes: list[ImprovementChange],
    ) -> str:
        issues: list[str] = []
        if total_trades < 10:
            issues.append(f"low trade count ({int(total_trades)})")
        if drawdown_pct > 30:
            issues.append(f"excessive drawdown ({drawdown_pct:.1f}%)")
        if sharpe < 0.5:
            issues.append(f"low Sharpe ratio ({sharpe:.2f})")
        if excess_return_pct is not None and excess_return_pct < 0:
            issues.append(f"benchmark underperformance ({excess_return_pct:.1f}%)")
        if cagr_pct < 3:
            issues.append(f"low CAGR ({cagr_pct:.1f}%)")

        status = "passed" if passed else "failed"
        if not issues:
            return (
                f"Strategy scored {score:.0f}/100 ({status}). "
                "No significant performance issues detected. "
                "Minor parameter tuning may further improve results."
            )

        issue_list = "; ".join(issues)
        return (
            f"Strategy scored {score:.0f}/100 ({status}). "
            f"Primary issues identified: {issue_list}. "
            f"{len(changes)} improvement(s) proposed to address these weaknesses."
        )

    @staticmethod
    def _expected_overall_impact(changes: list[ImprovementChange]) -> str:
        """Classify the expected magnitude of proposed changes.

        Returns:
            "high"   — a change directly addresses a hard scoring failure
                       (e.g., stop-loss for drawdown > 30%).
            "medium" — structural or advisory improvements recommended.
            "low"    — no changes required.
        """
        if not changes:
            return "low"
        hard_fix_paths = {"stop_loss_pct"}
        if any(c.field_path in hard_fix_paths for c in changes):
            return "high"
        return "medium"

    @staticmethod
    def _plan_confidence_score(analysis_report: AnalysisReport) -> float:
        """Inherit confidence from the analysis report.

        The plan is as reliable as the analysis that informed it.
        """
        return round(max(0.0, min(1.0, analysis_report.confidence_score)), 2)
