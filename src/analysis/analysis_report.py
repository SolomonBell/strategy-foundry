"""AnalysisReport — structured output of a deterministic backtest analysis.

Phase 5B: rule-based only.  No LLM calls, no online lookups.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

VERSION: int = 1
GENERATOR: str = "rule_based_v1"


@dataclass
class AnalysisReport:
    """Structured, human-readable analysis of a backtest result.

    Produced by AnalysisAgent.analyze(). All fields are JSON-serializable.

    Attributes:
        strategy_name:          Name of the strategy being analysed.
        executive_summary:      2–3 sentence high-level summary.
        overall_assessment:     One of "strong", "acceptable", "marginal", "weak".
        strengths:              Identified positive attributes.
        weaknesses:             Identified negative attributes.
        risk_assessment:        Narrative of risk level, drawdown, and Sharpe.
        benchmark_assessment:   Narrative of benchmark comparison.
        suggested_improvements: Ordered, actionable recommendations.
        warnings:               Technical warnings about data quality.
        confidence_score:       0.0–1.0; driven by trade count and data completeness.
        supporting_metrics:     Raw numeric values that generated the report.
        experiment_id:          Optional link to an Experiment record.
        version:                Schema version (current: 1).
        generator:              Generator identifier (current: "rule_based_v1").
        id:                     UUID for this report.
        generated_at:           UTC creation timestamp.
    """

    strategy_name: str
    executive_summary: str
    overall_assessment: str
    strengths: list[str]
    weaknesses: list[str]
    risk_assessment: str
    benchmark_assessment: str
    suggested_improvements: list[str]
    warnings: list[str]
    confidence_score: float
    supporting_metrics: dict[str, Any]
    experiment_id: str | None = None
    version: int = VERSION
    generator: str = GENERATOR
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    generated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "strategy_name": self.strategy_name,
            "experiment_id": self.experiment_id,
            "generated_at": self.generated_at.isoformat(),
            "version": self.version,
            "generator": self.generator,
            "executive_summary": self.executive_summary,
            "overall_assessment": self.overall_assessment,
            "strengths": list(self.strengths),
            "weaknesses": list(self.weaknesses),
            "risk_assessment": self.risk_assessment,
            "benchmark_assessment": self.benchmark_assessment,
            "suggested_improvements": list(self.suggested_improvements),
            "warnings": list(self.warnings),
            "confidence_score": self.confidence_score,
            "supporting_metrics": dict(self.supporting_metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnalysisReport:
        return cls(
            strategy_name=data["strategy_name"],
            executive_summary=data["executive_summary"],
            overall_assessment=data["overall_assessment"],
            strengths=list(data["strengths"]),
            weaknesses=list(data["weaknesses"]),
            risk_assessment=data["risk_assessment"],
            benchmark_assessment=data["benchmark_assessment"],
            suggested_improvements=list(data["suggested_improvements"]),
            warnings=list(data["warnings"]),
            confidence_score=float(data["confidence_score"]),
            supporting_metrics=dict(data["supporting_metrics"]),
            experiment_id=data.get("experiment_id"),
            version=int(data.get("version", VERSION)),
            generator=data.get("generator", GENERATOR),
            id=data["id"],
            generated_at=datetime.fromisoformat(data["generated_at"]),
        )
