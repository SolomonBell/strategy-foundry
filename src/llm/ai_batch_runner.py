"""Batch run result types for AI experiment batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.llm.ai_experiment_runner import AIExperimentRunResult


@dataclass
class AIBatchRunItem:
    """A single item in a batch run.

    Attributes:
        index:       Zero-based run position in the batch (preserved in items list).
        result:      Full AIExperimentRunResult, or None if the run raised.
        valid:       True when the run produced a validated StrategySpec.
        score:       Aggregate score 0–100 for valid runs; None for invalid.
        strategy_id: StrategySpec.id for valid runs; None for invalid.
        errors:      Blocking errors from this run.
        warnings:    Non-blocking warnings from this run.
    """

    index: int
    result: AIExperimentRunResult | None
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
    def from_dict(cls, data: dict[str, Any]) -> AIBatchRunItem:
        result_data = data.get("result")
        result = (
            AIExperimentRunResult.from_dict(result_data)
            if result_data is not None
            else None
        )
        return cls(
            index=int(data["index"]),
            result=result,
            valid=bool(data["valid"]),
            score=float(data["score"]) if data.get("score") is not None else None,
            strategy_id=data.get("strategy_id"),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class AIBatchRunResult:
    """All results from a batch of AI experiment runs.

    Attributes:
        items:         All run items in original index order.
        valid_count:   Number of items whose valid flag is True.
        invalid_count: Number of items whose valid flag is False.
        best_item:     Highest-scoring valid item, or None when all items are invalid.
        warnings:      All per-run warnings concatenated in run order.
    """

    items: list[AIBatchRunItem]
    valid_count: int
    invalid_count: int
    best_item: AIBatchRunItem | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "best_item": (
                self.best_item.to_dict() if self.best_item is not None else None
            ),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIBatchRunResult:
        items = [AIBatchRunItem.from_dict(d) for d in data["items"]]
        best_data = data.get("best_item")
        best_item = AIBatchRunItem.from_dict(best_data) if best_data is not None else None
        return cls(
            items=items,
            valid_count=int(data["valid_count"]),
            invalid_count=int(data["invalid_count"]),
            best_item=best_item,
            warnings=list(data.get("warnings", [])),
        )
