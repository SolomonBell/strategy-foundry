"""WalkForwardValidator — structured three-period evaluation without LLM calls.

Runs backtest → score for each of three periods (train, validation,
out-of-sample) using an injected execution service, then combines the results
into a single WalkForwardValidationResult that surfaces overfitting risk and
cross-period score consistency.

Design contract:
  - The execution_service is duck-typed (any object with an execute() method
    matching the WindowExecutionService protocol).
  - No LLM is called.  No hypothesis or ResearchCandidate is generated.
  - The same candidate is evaluated as-is across all three periods.
  - Infrastructure failures (non-empty errors) stop the chain: if training
    fails, validation and out-of-sample are not run.

Combined scoring weights:
  out_of_sample  50 %  — primary evidence; not used in optimisation
  validation     30 %  — tuning signal; model selection criterion
  train          20 %  — sanity check; highest expected performance

Classes:
    WindowExecutionResult
    WalkForwardValidationResult
    WalkForwardValidator
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from src.validation.validation_window import ValidationWindow

_PERIOD_TRAIN = "train"
_PERIOD_VALIDATION = "validation"
_PERIOD_OUT_OF_SAMPLE = "out_of_sample"

_RISK_LOW = "low"
_RISK_MODERATE = "moderate"
_RISK_HIGH = "high"

# Score-point drop thresholds for overfitting risk categorisation.
_DEGRADATION_MODERATE_THRESHOLD = 10.0
_DEGRADATION_HIGH_THRESHOLD = 20.0

# Combined-score weights (must sum to 1.0).
_WEIGHT_TRAIN = 0.2
_WEIGHT_VALIDATION = 0.3
_WEIGHT_OOS = 0.5


# ---------------------------------------------------------------------------
# WindowExecutionResult
# ---------------------------------------------------------------------------


@dataclass
class WindowExecutionResult:
    """Backtest and scoring outcome for a single validation period.

    Attributes:
        period:       "train", "validation", or "out_of_sample".
        start_date:   Inclusive start of the evaluated period.
        end_date:     Inclusive end of the evaluated period.
        score:        0–100 score from the scoring engine; None if not run.
        sharpe_ratio: Sharpe ratio from the backtest; None if not run.
        passed:       True when scoring threshold was met.
        errors:       Infrastructure errors that prevented execution.
        warnings:     Non-fatal observations from execution or scoring.
    """

    period: str
    start_date: date
    end_date: date
    score: float | None
    sharpe_ratio: float | None
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when no infrastructure errors occurred."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "score": self.score,
            "sharpe_ratio": self.sharpe_ratio,
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WindowExecutionResult:
        return cls(
            period=str(data["period"]),
            start_date=date.fromisoformat(str(data["start_date"])),
            end_date=date.fromisoformat(str(data["end_date"])),
            score=float(data["score"]) if data.get("score") is not None else None,
            sharpe_ratio=(
                float(data["sharpe_ratio"])
                if data.get("sharpe_ratio") is not None
                else None
            ),
            passed=bool(data["passed"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )

    @classmethod
    def aborted(
        cls,
        period: str,
        start_date: date,
        end_date: date,
        reason: str,
    ) -> WindowExecutionResult:
        """Factory for a result that was not run due to an earlier failure."""
        return cls(
            period=period,
            start_date=start_date,
            end_date=end_date,
            score=None,
            sharpe_ratio=None,
            passed=False,
            errors=[reason],
            warnings=[],
        )


# ---------------------------------------------------------------------------
# WalkForwardValidationResult
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardValidationResult:
    """Combined outcome of walk-forward validation across all three periods.

    Attributes:
        window:                 The ValidationWindow that was evaluated.
        train_result:           Execution result for the training period.
        validation_result:      Execution result for the validation period.
        out_of_sample_result:   Execution result for the out-of-sample period.
        combined_score:         Weighted score: OOS 50%, val 30%, train 20%.
        degradation_tv:         Score-point drop from train to validation.
                                Positive = performance degraded; negative = improved.
        degradation_vos:        Score-point drop from validation to out-of-sample.
        overfitting_risk:       "low", "moderate", or "high".
        errors:                 Accumulated infrastructure errors from any period.
        warnings:               Accumulated warnings from all periods.
    """

    window: ValidationWindow
    train_result: WindowExecutionResult
    validation_result: WindowExecutionResult
    out_of_sample_result: WindowExecutionResult
    combined_score: float
    degradation_tv: float
    degradation_vos: float
    overfitting_risk: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when all three periods completed without infrastructure errors."""
        return (
            not self.errors
            and self.train_result.valid
            and self.validation_result.valid
            and self.out_of_sample_result.valid
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window.to_dict(),
            "train_result": self.train_result.to_dict(),
            "validation_result": self.validation_result.to_dict(),
            "out_of_sample_result": self.out_of_sample_result.to_dict(),
            "combined_score": self.combined_score,
            "degradation_tv": self.degradation_tv,
            "degradation_vos": self.degradation_vos,
            "overfitting_risk": self.overfitting_risk,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WalkForwardValidationResult:
        return cls(
            window=ValidationWindow.from_dict(data["window"]),
            train_result=WindowExecutionResult.from_dict(data["train_result"]),
            validation_result=WindowExecutionResult.from_dict(data["validation_result"]),
            out_of_sample_result=WindowExecutionResult.from_dict(data["out_of_sample_result"]),
            combined_score=float(data["combined_score"]),
            degradation_tv=float(data["degradation_tv"]),
            degradation_vos=float(data["degradation_vos"]),
            overfitting_risk=str(data["overfitting_risk"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# WalkForwardValidator
# ---------------------------------------------------------------------------


class WalkForwardValidator:
    """Orchestrates three-period walk-forward validation for a ResearchCandidate.

    Calls the injected *execution_service* once per period (training,
    validation, out-of-sample) and assembles a WalkForwardValidationResult
    with combined scoring and overfitting risk.

    The execution service is duck-typed: it must implement

        execute(candidate, period: str, start_date: date, end_date: date)
            -> WindowExecutionResult

    No LLM is called.  No ResearchCandidate is generated or mutated.

    Args:
        execution_service: Service that runs a candidate over a date window.
        window:            The ValidationWindow defining the three periods.
    """

    def __init__(
        self,
        execution_service: Any,
        window: ValidationWindow,
    ) -> None:
        self._service = execution_service
        self._window = window

    def evaluate(self, candidate: Any) -> WalkForwardValidationResult:
        """Evaluate *candidate* across all three validation periods.

        Stops immediately on any infrastructure failure (non-empty errors on
        a WindowExecutionResult) and marks subsequent periods as aborted.

        Args:
            candidate: The research candidate to evaluate.  Must be accepted
                       by the injected execution_service.execute().

        Returns:
            WalkForwardValidationResult with all three period results,
            combined score, degradation metrics, and overfitting risk.
        """
        w = self._window
        errors: list[str] = []
        warnings: list[str] = []

        # ── Stage 1: training ──────────────────────────────────────────
        train_result = self._service.execute(
            candidate, _PERIOD_TRAIN, w.train_start, w.train_end
        )
        warnings.extend(train_result.warnings)

        if train_result.errors:
            errors.extend(train_result.errors)
            val_result = WindowExecutionResult.aborted(
                _PERIOD_VALIDATION, w.validation_start, w.validation_end,
                "aborted: training period failed",
            )
            oos_result = WindowExecutionResult.aborted(
                _PERIOD_OUT_OF_SAMPLE, w.out_of_sample_start, w.out_of_sample_end,
                "aborted: training period failed",
            )
            return WalkForwardValidationResult(
                window=w,
                train_result=train_result,
                validation_result=val_result,
                out_of_sample_result=oos_result,
                combined_score=0.0,
                degradation_tv=0.0,
                degradation_vos=0.0,
                overfitting_risk=_RISK_HIGH,
                errors=errors,
                warnings=warnings,
            )

        # ── Stage 2: validation ────────────────────────────────────────
        val_result = self._service.execute(
            candidate, _PERIOD_VALIDATION, w.validation_start, w.validation_end
        )
        warnings.extend(val_result.warnings)

        if val_result.errors:
            errors.extend(val_result.errors)
            oos_result = WindowExecutionResult.aborted(
                _PERIOD_OUT_OF_SAMPLE, w.out_of_sample_start, w.out_of_sample_end,
                "aborted: validation period failed",
            )
            return WalkForwardValidationResult(
                window=w,
                train_result=train_result,
                validation_result=val_result,
                out_of_sample_result=oos_result,
                combined_score=0.0,
                degradation_tv=0.0,
                degradation_vos=0.0,
                overfitting_risk=_RISK_HIGH,
                errors=errors,
                warnings=warnings,
            )

        # ── Stage 3: out-of-sample ─────────────────────────────────────
        oos_result = self._service.execute(
            candidate, _PERIOD_OUT_OF_SAMPLE, w.out_of_sample_start, w.out_of_sample_end
        )
        warnings.extend(oos_result.warnings)

        if oos_result.errors:
            errors.extend(oos_result.errors)

        # ── Combine results ────────────────────────────────────────────
        combined = _compute_combined_score(train_result, val_result, oos_result)
        deg_tv = _compute_degradation(train_result.score, val_result.score)
        deg_vos = _compute_degradation(val_result.score, oos_result.score)
        risk = _assess_overfitting_risk(deg_tv, deg_vos)

        return WalkForwardValidationResult(
            window=w,
            train_result=train_result,
            validation_result=val_result,
            out_of_sample_result=oos_result,
            combined_score=combined,
            degradation_tv=deg_tv,
            degradation_vos=deg_vos,
            overfitting_risk=risk,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _compute_combined_score(
    train: WindowExecutionResult,
    validation: WindowExecutionResult,
    oos: WindowExecutionResult,
) -> float:
    """Weighted combination: OOS 50%, validation 30%, train 20%."""
    total = 0.0
    if train.score is not None:
        total += _WEIGHT_TRAIN * train.score
    if validation.score is not None:
        total += _WEIGHT_VALIDATION * validation.score
    if oos.score is not None:
        total += _WEIGHT_OOS * oos.score
    return round(total, 6)


def _compute_degradation(
    earlier_score: float | None,
    later_score: float | None,
) -> float:
    """Score-point drop from earlier to later period.

    Positive → performance degraded.
    Negative → performance improved.
    Zero → either score is None.
    """
    if earlier_score is None or later_score is None:
        return 0.0
    return round(earlier_score - later_score, 6)


def _assess_overfitting_risk(
    degradation_tv: float,
    degradation_vos: float,
) -> str:
    """Categorise overfitting risk based on the larger of the two degradations."""
    max_deg = max(degradation_tv, degradation_vos)
    if max_deg >= _DEGRADATION_HIGH_THRESHOLD:
        return _RISK_HIGH
    if max_deg >= _DEGRADATION_MODERATE_THRESHOLD:
        return _RISK_MODERATE
    return _RISK_LOW
