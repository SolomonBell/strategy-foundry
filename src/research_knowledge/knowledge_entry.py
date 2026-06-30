"""ResearchKnowledgeEntry — one reusable research insight extracted from an experiment.

No LLM calls.  No strategy execution.  Data model and serialization only.

Classes:
    ResearchKnowledgeEntry
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class ResearchKnowledgeEntry:
    """A single reusable research insight extracted from a completed experiment.

    Attributes:
        id:                  Unique identifier for this entry.
        created_at:          UTC timestamp when the entry was created.
        source:              ID of the ResearchExecutionResult this was extracted from.
        title:               Concise label for this insight.
        summary:             Factual description of the finding.
        hypothesis:          The strategy hypothesis that was evaluated.
        supporting_evidence: Key metrics and observations backing the insight.
        confidence:          Evidence confidence (0.0–1.0).
        tags:                Categorical labels for retrieval and filtering.
    """

    id: str
    created_at: datetime
    source: str
    title: str
    summary: str
    hypothesis: str
    supporting_evidence: dict[str, Any]
    confidence: float
    tags: list[str]

    @property
    def valid(self) -> bool:
        """True when the entry has a non-empty title and summary."""
        return bool(self.title.strip()) and bool(self.summary.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "source": self.source,
            "title": self.title,
            "summary": self.summary,
            "hypothesis": self.hypothesis,
            "supporting_evidence": dict(self.supporting_evidence),
            "confidence": self.confidence,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchKnowledgeEntry:
        return cls(
            id=str(data["id"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            source=str(data["source"]),
            title=str(data["title"]),
            summary=str(data["summary"]),
            hypothesis=str(data["hypothesis"]),
            supporting_evidence=dict(data.get("supporting_evidence", {})),
            confidence=float(data["confidence"]),
            tags=list(data.get("tags", [])),
        )

    @classmethod
    def create(
        cls,
        source: str,
        title: str,
        summary: str,
        hypothesis: str,
        supporting_evidence: dict[str, Any] | None = None,
        confidence: float = 0.0,
        tags: list[str] | None = None,
    ) -> ResearchKnowledgeEntry:
        """Create a new entry with auto-generated id and created_at."""
        return cls(
            id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc),
            source=source,
            title=title,
            summary=summary,
            hypothesis=hypothesis,
            supporting_evidence=dict(supporting_evidence) if supporting_evidence else {},
            confidence=confidence,
            tags=list(tags) if tags else [],
        )
