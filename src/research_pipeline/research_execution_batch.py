"""ResearchExecutionBatchRunner — run ResearchExecutionService N times and rank results.

No autonomous loop, no mutation loop, no provider-specific logic.
Works with any ResearchExecutionService via dependency injection.

Flow:
    StrategyGenerationInput + count
        ↓ ResearchExecutionService.execute() × count (independently; failures become invalid items)
    list[ResearchExecutionResult]
        ↓ extract score, classify valid/invalid
    ResearchExecutionBatchResult (best_item = highest-scoring valid item)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.research_pipeline.research_execution_service import ResearchExecutionResult

if TYPE_CHECKING:
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_execution_service import ResearchExecutionService


def _extract_score(result: ResearchExecutionResult) -> float | None:
    """Return the aggregate score from a valid run, or None for invalid runs."""
    if not result.valid or result.score_result is None:
        return None
    return result.score_result.score


@dataclass
class ResearchExecutionBatchItem:
    """A single item in a batch run.

    Attributes:
        index:       Zero-based run position in the batch (preserved in items list).
        result:      Full ResearchExecutionResult, or None if execute() raised.
        valid:       True when the run produced no errors.
        score:       Aggregate score 0–100 for valid runs with scoring; None otherwise.
        strategy_id: StrategySpec.id for valid runs; None for invalid.
        errors:      Blocking errors from this run.
        warnings:    Non-blocking warnings from this run.
    """

    index: int
    result: ResearchExecutionResult | None
    valid: bool
    score: float | None
    strategy_id: str | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "result": self.result.to_dict() if self.result is not None else None,
            "valid": self.valid,
            "score": self.score,
            "strategy_id": self.strategy_id,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResearchExecutionBatchItem":
        result_data = data.get("result")
        result = ResearchExecutionResult.from_dict(result_data) if result_data is not None else None
        return cls(
            index=int(data["index"]),
            result=result,
            valid=bool(data["valid"]),
            score=float(data["score"]) if data.get("score") is not None else None,
            strategy_id=str(data["strategy_id"]) if data.get("strategy_id") is not None else None,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class ResearchExecutionBatchResult:
    """All results from a batch of ResearchExecutionService runs.

    Attributes:
        items:         All run items in original index order.
        valid_count:   Number of items whose valid flag is True.
        invalid_count: Number of items whose valid flag is False.
        best_item:     Highest-scoring valid item, or None when all items are invalid.
        warnings:      All per-run warnings concatenated in run order.
    """

    items: list[ResearchExecutionBatchItem]
    valid_count: int
    invalid_count: int
    best_item: ResearchExecutionBatchItem | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_type": "ResearchExecutionBatchResult",
            "items": [item.to_dict() for item in self.items],
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "best_item": (
                self.best_item.to_dict() if self.best_item is not None else None
            ),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResearchExecutionBatchResult":
        items = [ResearchExecutionBatchItem.from_dict(d) for d in data.get("items", [])]
        best_data = data.get("best_item")
        best_item = ResearchExecutionBatchItem.from_dict(best_data) if best_data is not None else None
        return cls(
            items=items,
            valid_count=int(data["valid_count"]),
            invalid_count=int(data["invalid_count"]),
            best_item=best_item,
            warnings=list(data.get("warnings", [])),
        )


class ResearchExecutionBatchRunner:
    """Runs ResearchExecutionService N times and identifies the best result by score.

    Each run is independent: if one raises, it is stored as an invalid item and
    the batch continues. The items list is always in original index order.

    Args:
        execution_service: A ResearchExecutionService called for each batch item.

    Usage::

        batch = ResearchExecutionBatchRunner(execution_service=service)
        result = batch.run_batch(input, count=3)
        if result.best_item:
            print(f"Best score: {result.best_item.score}")
    """

    def __init__(self, execution_service: "ResearchExecutionService") -> None:
        self._service = execution_service

    def run_batch(
        self,
        input: "StrategyGenerationInput",
        count: int,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchExecutionBatchResult:
        """Run ResearchExecutionService *count* times and return a ranked batch result.

        Args:
            input:    Research context and universe for each run.
            count:    Number of independent runs (must be ≥ 1).
            metadata: Optional key/value pairs forwarded to each run.

        Returns:
            ResearchExecutionBatchResult with items in original index order,
            valid_count, invalid_count, best_item (highest-scoring valid item),
            and all warnings.

        Raises:
            ValueError: If count < 1.
        """
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")

        items: list[ResearchExecutionBatchItem] = []
        all_warnings: list[str] = []

        for i in range(count):
            try:
                run_result = self._service.execute(input, metadata=metadata)
                score = _extract_score(run_result)
                strategy_spec = run_result.pipeline_run.result.strategy_spec
                item = ResearchExecutionBatchItem(
                    index=i,
                    result=run_result,
                    valid=run_result.valid,
                    score=score,
                    strategy_id=(
                        strategy_spec.id if strategy_spec is not None else None
                    ),
                    errors=list(run_result.errors),
                    warnings=list(run_result.warnings),
                )
            except Exception as exc:  # noqa: BLE001
                item = ResearchExecutionBatchItem(
                    index=i,
                    result=None,
                    valid=False,
                    score=None,
                    strategy_id=None,
                    errors=[f"Run {i} raised an exception: {exc}"],
                    warnings=[],
                )

            items.append(item)
            all_warnings.extend(item.warnings)

        valid_items = [it for it in items if it.valid]
        best_item = (
            max(valid_items, key=lambda it: it.score or 0.0)
            if valid_items
            else None
        )

        return ResearchExecutionBatchResult(
            items=items,
            valid_count=len(valid_items),
            invalid_count=len(items) - len(valid_items),
            best_item=best_item,
            warnings=all_warnings,
        )
