"""Structured input/output contracts for LLM-backed pipeline stages.

Defines the data shapes that flow into and out of future LLM calls. No vendor
SDK is imported here; these are plain dataclasses with to_dict / from_dict.

No network calls, no API keys, no autonomous looping.

Contracts defined here:

    HypothesisPromptInput    → HypothesisPromptOutput
    StrategyGenerationInput  → StrategyGenerationOutput
    ResultCritiqueInput      → ResultCritiqueOutput
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


def _require(data: dict[str, Any], key: str) -> Any:
    """Return *data[key]*, raising ValueError with a clear message if absent."""
    if key not in data:
        raise ValueError(f"'{key}' is required")
    return data[key]


# ---------------------------------------------------------------------------
# Hypothesis generation
# ---------------------------------------------------------------------------


@dataclass
class HypothesisPromptInput:
    """Input passed to an LLM when generating a new research hypothesis.

    Attributes:
        research_context: Free-text summary of the research context or theme.
        universe:         Ticker symbols defining the strategy universe.
        constraints:      Hard constraints on the output (e.g. max drawdown).
        prior_failures:   Descriptions of previously rejected hypotheses.
    """

    research_context: str
    universe: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    prior_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "research_context": self.research_context,
            "universe": list(self.universe),
            "constraints": dict(self.constraints),
            "prior_failures": list(self.prior_failures),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisPromptInput:
        return cls(
            research_context=str(_require(data, "research_context")),
            universe=list(data.get("universe", [])),
            constraints=dict(data.get("constraints", {})),
            prior_failures=list(data.get("prior_failures", [])),
        )


@dataclass
class HypothesisPromptOutput:
    """Output returned by an LLM hypothesis-generation call.

    Attributes:
        hypothesis:     The proposed research hypothesis.
        rationale:      Reasoning behind the hypothesis.
        expected_edge:  Description of the anticipated alpha source.
        risks:          Identified risks or failure conditions.
    """

    hypothesis: str
    rationale: str
    expected_edge: str
    risks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.hypothesis,
            "rationale": self.rationale,
            "expected_edge": self.expected_edge,
            "risks": list(self.risks),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisPromptOutput:
        return cls(
            hypothesis=str(_require(data, "hypothesis")),
            rationale=str(_require(data, "rationale")),
            expected_edge=str(_require(data, "expected_edge")),
            risks=list(data.get("risks", [])),
        )


# ---------------------------------------------------------------------------
# Strategy generation
# ---------------------------------------------------------------------------


@dataclass
class StrategyGenerationInput:
    """Input passed to an LLM when translating a hypothesis into a StrategySpec.

    Attributes:
        hypothesis:    The research hypothesis to operationalise.
        universe:      Ticker symbols for the strategy.
        constraints:   Hard constraints on the generated spec (e.g. max position size).
        hypothesis_id: Stable identifier linking the strategy back to its hypothesis.
                       Auto-generated as a UUID if not supplied.
    """

    hypothesis: str
    universe: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    hypothesis_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.hypothesis,
            "universe": list(self.universe),
            "constraints": dict(self.constraints),
            "hypothesis_id": self.hypothesis_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategyGenerationInput:
        return cls(
            hypothesis=str(_require(data, "hypothesis")),
            universe=list(data.get("universe", [])),
            constraints=dict(data.get("constraints", {})),
            hypothesis_id=str(data.get("hypothesis_id") or uuid.uuid4()),
        )


@dataclass
class StrategyGenerationOutput:
    """Output returned by an LLM strategy-generation call.

    Attributes:
        strategy_spec_candidate: Raw dict representation of the proposed StrategySpec.
        assumptions:             Assumptions made during generation.
        risks:                   Known risks or gaps in the proposed spec.
    """

    strategy_spec_candidate: dict[str, Any]
    assumptions: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_spec_candidate": dict(self.strategy_spec_candidate),
            "assumptions": list(self.assumptions),
            "risks": list(self.risks),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategyGenerationOutput:
        return cls(
            strategy_spec_candidate=dict(_require(data, "strategy_spec_candidate")),
            assumptions=list(data.get("assumptions", [])),
            risks=list(data.get("risks", [])),
        )


# ---------------------------------------------------------------------------
# Result critique
# ---------------------------------------------------------------------------


@dataclass
class ResultCritiqueInput:
    """Input passed to an LLM when critiquing a completed experiment result.

    Attributes:
        strategy_spec:    Dict representation of the StrategySpec under review.
        backtest_summary: Key metrics from the BacktestExecutionResult.
        scoring_summary:  Key fields from the ScoringResult.
        analysis_summary: Key fields from the AnalysisReport.
    """

    strategy_spec: dict[str, Any]
    backtest_summary: dict[str, Any]
    scoring_summary: dict[str, Any]
    analysis_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_spec": dict(self.strategy_spec),
            "backtest_summary": dict(self.backtest_summary),
            "scoring_summary": dict(self.scoring_summary),
            "analysis_summary": dict(self.analysis_summary),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResultCritiqueInput:
        return cls(
            strategy_spec=dict(_require(data, "strategy_spec")),
            backtest_summary=dict(_require(data, "backtest_summary")),
            scoring_summary=dict(_require(data, "scoring_summary")),
            analysis_summary=dict(_require(data, "analysis_summary")),
        )


@dataclass
class ResultCritiqueOutput:
    """Output returned by an LLM result-critique call.

    Attributes:
        critique:                      Free-text critical evaluation of the result.
        failure_modes:                 Identified failure modes or design flaws.
        suggested_research_directions: Follow-up research directions to explore.
    """

    critique: str
    failure_modes: list[str] = field(default_factory=list)
    suggested_research_directions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "critique": self.critique,
            "failure_modes": list(self.failure_modes),
            "suggested_research_directions": list(self.suggested_research_directions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResultCritiqueOutput:
        return cls(
            critique=str(_require(data, "critique")),
            failure_modes=list(data.get("failure_modes", [])),
            suggested_research_directions=list(
                data.get("suggested_research_directions", [])
            ),
        )
