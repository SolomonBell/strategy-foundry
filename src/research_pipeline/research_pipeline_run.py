"""ResearchPipelineRun — persisted record of a single pipeline execution.

Wraps a StrategyGenerationInput and ResearchPipelineResult into a stamped,
identifiable record suitable for long-term storage and retrieval.

No LLM calls.  No strategy execution.  No validation logic.  Serialization
and factory construction only.

Classes:
    ResearchPipelineRun
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.llm.contracts import StrategyGenerationInput
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


@dataclass
class ResearchPipelineRun:
    """Persisted record of a single ResearchPipelineService execution.

    Attributes:
        id:         Unique identifier for this run.
        created_at: UTC timestamp when the run was created.
        input:      The StrategyGenerationInput that initiated the pipeline.
        result:     The ResearchPipelineResult produced by the pipeline.
        status:     ``"success"`` when valid, ``"failed"`` otherwise.
        errors:     Blocking errors from the pipeline (mirrors result.errors).
        warnings:   Non-blocking concerns (mirrors result.warnings).
        metadata:   Arbitrary caller-supplied key/value pairs.
    """

    id: str
    created_at: datetime
    input: StrategyGenerationInput
    result: ResearchPipelineResult
    status: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """True when no blocking errors occurred in the pipeline."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "input": self.input.to_dict(),
            "result": self.result.to_dict(),
            "status": self.status,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchPipelineRun:
        return cls(
            id=str(data["id"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            input=StrategyGenerationInput.from_dict(data["input"]),
            result=ResearchPipelineResult.from_dict(data["result"]),
            status=str(data["status"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def create(
        cls,
        input: StrategyGenerationInput,
        result: ResearchPipelineResult,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchPipelineRun:
        """Create a new run record from a pipeline input and result.

        Status is derived from ``result.valid``: ``"success"`` when valid,
        ``"failed"`` otherwise.  Errors and warnings are copied from the result.
        """
        return cls(
            id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc),
            input=input,
            result=result,
            status="success" if result.valid else "failed",
            errors=list(result.errors),
            warnings=list(result.warnings),
            metadata=dict(metadata) if metadata is not None else {},
        )
