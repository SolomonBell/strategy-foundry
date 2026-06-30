"""CandidateWindowExecutionService — adapts ResearchExecutionService to WindowExecutionService.

Bridges the walk-forward validation infrastructure (which expects a duck-typed
service with execute(candidate, period, start_date, end_date)) to the concrete
ResearchExecutionService.execute_candidate() path.

Design contract:
  - Never calls the LLM.
  - Never generates or mutates a ResearchCandidate.
  - Date overrides are passed through to execute_candidate() which applies an
    80/20 in-sample/out-of-sample split satisfying StrategySpec constraints.
  - Converts ResearchExecutionResult → WindowExecutionResult, propagating all
    errors and warnings unchanged.

Classes:
    CandidateWindowExecutionService
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from src.validation.walk_forward_validator import WindowExecutionResult

if TYPE_CHECKING:
    from src.research_candidate.model import ResearchCandidate
    from src.research_pipeline.research_execution_service import (
        ResearchExecutionResult,
        ResearchExecutionService,
    )


class CandidateWindowExecutionService:
    """Adapts ResearchExecutionService to the walk-forward WindowExecutionService protocol.

    Calls execute_candidate() with date overrides for the requested evaluation
    window, then maps the ResearchExecutionResult to a WindowExecutionResult.

    Compatible with WalkForwardValidator's duck-typed execution service contract:
        execute(candidate, period, start_date, end_date) -> WindowExecutionResult

    Args:
        research_execution_service: The no-LLM execution path to delegate to.
    """

    def __init__(
        self,
        research_execution_service: ResearchExecutionService,
    ) -> None:
        self._service = research_execution_service

    def execute(
        self,
        candidate: ResearchCandidate,
        period: str,
        start_date: date,
        end_date: date,
    ) -> WindowExecutionResult:
        """Execute *candidate* over the requested date window and return a WindowExecutionResult.

        Delegates to ResearchExecutionService.execute_candidate() with date
        overrides, then converts the result.

        Args:
            candidate:   The research candidate to evaluate.
            period:      Label for this execution ("train", "validation", "out_of_sample").
            start_date:  Inclusive start of the evaluation window.
            end_date:    Inclusive end of the evaluation window.

        Returns:
            WindowExecutionResult with score, sharpe_ratio, passed, errors, and warnings.
        """
        result = self._service.execute_candidate(
            candidate,
            start_date=start_date,
            end_date=end_date,
        )
        return _to_window_result(result, period, start_date, end_date)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _to_window_result(
    result: ResearchExecutionResult,
    period: str,
    start_date: date,
    end_date: date,
) -> WindowExecutionResult:
    """Map a ResearchExecutionResult to a WindowExecutionResult for one period."""
    score: float | None = None
    sharpe_ratio: float | None = None
    passed = False

    if result.score_result is not None:
        score = result.score_result.score
        passed = result.score_result.passed

    if result.execution_result is not None:
        sharpe_ratio = result.execution_result.metrics.get("sharpe_ratio")

    return WindowExecutionResult(
        period=period,
        start_date=start_date,
        end_date=end_date,
        score=score,
        sharpe_ratio=sharpe_ratio,
        passed=passed,
        errors=list(result.errors),
        warnings=list(result.warnings),
    )
