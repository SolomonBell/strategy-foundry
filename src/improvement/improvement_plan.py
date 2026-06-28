"""ImprovementChange and ImprovementPlan — outputs of ImprovementPlanner.

Phase 5C: deterministic, rule-based. No LLM calls, no live data.

ImprovementPlan records structured, actionable changes to a StrategySpec
produced by ImprovementPlanner. Each ImprovementChange points to a specific
field in the spec via a dot-notation field_path, and carries the old value,
proposed value, reason, expected impact, and a confidence estimate.

Important: ImprovementPlanner never mutates the original StrategySpec.
All changes are proposals only.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

VERSION: int = 1
GENERATOR: str = "rule_based_v1"


@dataclass
class ImprovementChange:
    """A single proposed change to a StrategySpec field.

    Attributes:
        field_path:      Dot-notation path to the field being changed
                         (e.g. "stop_loss_pct", "signals[0].lookback").
        old_value:       Current value in the spec; None if the field is absent.
        proposed_value:  Recommended new value or advisory description.
        reason:          Why this change is proposed (metric-driven explanation).
        expected_impact: What improvement this change is expected to deliver.
        confidence:      Planner's confidence that the change will help (0.0–1.0).
    """

    field_path: str
    old_value: Any
    proposed_value: Any
    reason: str
    expected_impact: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_path": self.field_path,
            "old_value": self.old_value,
            "proposed_value": self.proposed_value,
            "reason": self.reason,
            "expected_impact": self.expected_impact,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementChange:
        return cls(
            field_path=data["field_path"],
            old_value=data.get("old_value"),
            proposed_value=data["proposed_value"],
            reason=data["reason"],
            expected_impact=data["expected_impact"],
            confidence=float(data["confidence"]),
        )


@dataclass
class ImprovementPlan:
    """Structured improvement recommendations for a backtested strategy.

    Produced by ImprovementPlanner.plan(). Contains a list of proposed
    ImprovementChanges, an overall rationale, and metadata about the source
    strategy's current performance.

    This object records proposals only — no StrategySpec is ever mutated.

    Attributes:
        source_strategy_name:   Name of the strategy being improved.
        source_score:           Score from ScoringEngine (0–100).
        source_passed:          Whether the source strategy passed scoring.
        changes:                Ordered list of proposed ImprovementChanges.
        rationale:              Prose summary of why improvements are recommended.
        expected_overall_impact: Estimated magnitude of impact: "high" | "medium" | "low".
        confidence_score:       Overall planner confidence (0.0–1.0).
        warnings:               Data-quality or coverage caveats.
        source_strategy_id:     UUID of the source StrategySpec (optional).
        version:                Plan schema version.
        generator:              Generator identifier.
        id:                     UUID for this plan.
        generated_at:           UTC timestamp when the plan was created.
    """

    # Required fields (no defaults)
    source_strategy_name: str
    source_score: float
    source_passed: bool
    changes: list[ImprovementChange]
    rationale: str
    expected_overall_impact: str
    confidence_score: float
    warnings: list[str]

    # Optional / defaulted
    source_strategy_id: str | None = None
    version: int = VERSION
    generator: str = GENERATOR
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    generated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "generated_at": self.generated_at.isoformat(),
            "version": self.version,
            "generator": self.generator,
            "source_strategy_id": self.source_strategy_id,
            "source_strategy_name": self.source_strategy_name,
            "source_score": self.source_score,
            "source_passed": self.source_passed,
            "changes": [c.to_dict() for c in self.changes],
            "rationale": self.rationale,
            "expected_overall_impact": self.expected_overall_impact,
            "confidence_score": self.confidence_score,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementPlan:
        return cls(
            id=data["id"],
            generated_at=datetime.fromisoformat(data["generated_at"]),
            version=data.get("version", VERSION),
            generator=data.get("generator", GENERATOR),
            source_strategy_id=data.get("source_strategy_id"),
            source_strategy_name=data["source_strategy_name"],
            source_score=float(data["source_score"]),
            source_passed=bool(data["source_passed"]),
            changes=[
                ImprovementChange.from_dict(c) for c in data.get("changes", [])
            ],
            rationale=data["rationale"],
            expected_overall_impact=data["expected_overall_impact"],
            confidence_score=float(data["confidence_score"]),
            warnings=list(data.get("warnings", [])),
        )
