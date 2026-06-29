"""Batch inspection and diversity analysis for AIBatchRunResult.

Purely deterministic — no LLM calls, no network, no side effects.

Typical usage::

    result = AIBatchRunResult.from_dict(json.loads(path.read_text()))
    inspection = inspect_batch(result)
    print(inspection.assessment.level.value)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.llm.ai_batch_runner import AIBatchRunItem, AIBatchRunResult


# ---------------------------------------------------------------------------
# Field extractors — gracefully return empty values for invalid / exception items
# ---------------------------------------------------------------------------


def _get_hypothesis(item: AIBatchRunItem) -> str:
    if item.result is None:
        return ""
    try:
        raw = item.result.research_result.hypothesis_result.hypothesis_output.hypothesis
        return raw.strip() if raw else ""
    except AttributeError:
        return ""


def _get_strategy_name(item: AIBatchRunItem) -> str:
    if item.result is None or item.result.strategy_spec is None:
        return ""
    return item.result.strategy_spec.name.strip()


def _get_entry_rules(item: AIBatchRunItem) -> str:
    if item.result is None or item.result.strategy_spec is None:
        return ""
    return item.result.strategy_spec.entry_rules.strip()


def _get_exit_rules(item: AIBatchRunItem) -> str:
    if item.result is None or item.result.strategy_spec is None:
        return ""
    return item.result.strategy_spec.exit_rules.strip()


def _get_universe(item: AIBatchRunItem) -> list[str]:
    if item.result is None or item.result.strategy_spec is None:
        return []
    return list(item.result.strategy_spec.universe)


def _get_signal_key(item: AIBatchRunItem) -> str:
    """Return a canonical string identifying the signal configuration."""
    if item.result is None or item.result.strategy_spec is None:
        return ""
    parts = sorted(
        f"{s.name}:{s.lookback}" for s in item.result.strategy_spec.signals
    )
    return "|".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_duplicates(values: list[str]) -> list[str]:
    """Return non-empty values that appear more than once, in first-seen order."""
    counts: dict[str, int] = {}
    for v in values:
        if v:
            counts[v] = counts.get(v, 0) + 1
    return [v for v, n in counts.items() if n > 1]


def _unique_nonempty(values: list[str]) -> list[str]:
    """Return unique non-empty values preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for v in values:
        if v and v not in seen:
            seen.add(v)
            result.append(v)
    return result


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class StrategyRow:
    """One row in the summary table."""

    index: int
    score: float | None
    name: str
    valid: bool
    hypothesis_short: str  # truncated to 60 chars
    universe: str          # comma-joined tickers


@dataclass
class DiversityStats:
    """Computed diversity statistics over a batch result."""

    total_count: int
    valid_count: int
    invalid_count: int

    # Names (valid runs only)
    all_strategy_names: list[str]
    unique_strategy_names: list[str]
    duplicate_strategy_names: list[str]

    # Hypotheses (all runs that produced one)
    all_hypotheses: list[str]
    unique_hypotheses: list[str]
    duplicate_hypotheses: list[str]

    # Entry / exit rules (valid runs only)
    unique_entry_rules: list[str]
    duplicate_entry_rules: list[str]
    unique_exit_rules: list[str]
    duplicate_exit_rules: list[str]

    # Signal configurations (valid runs only)
    signal_keys: list[str]
    unique_signal_configs: int

    # Score stats (valid runs with a score)
    scores: list[float]
    average_score: float | None
    best_score: float | None
    worst_score: float | None


class DiversityLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class DiversityAssessment:
    level: DiversityLevel
    reasons: list[str] = field(default_factory=list)


@dataclass
class BatchInspectionResult:
    rows: list[StrategyRow]
    stats: DiversityStats
    assessment: DiversityAssessment

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [
                {
                    "index": r.index,
                    "score": r.score,
                    "name": r.name,
                    "valid": r.valid,
                    "hypothesis_short": r.hypothesis_short,
                    "universe": r.universe,
                }
                for r in self.rows
            ],
            "stats": {
                "total_count": self.stats.total_count,
                "valid_count": self.stats.valid_count,
                "invalid_count": self.stats.invalid_count,
                "unique_strategy_names": self.stats.unique_strategy_names,
                "duplicate_strategy_names": self.stats.duplicate_strategy_names,
                "unique_hypotheses": self.stats.unique_hypotheses,
                "duplicate_hypotheses": self.stats.duplicate_hypotheses,
                "unique_entry_rules": self.stats.unique_entry_rules,
                "duplicate_entry_rules": self.stats.duplicate_entry_rules,
                "unique_exit_rules": self.stats.unique_exit_rules,
                "duplicate_exit_rules": self.stats.duplicate_exit_rules,
                "unique_signal_configs": self.stats.unique_signal_configs,
                "scores": self.stats.scores,
                "average_score": self.stats.average_score,
                "best_score": self.stats.best_score,
                "worst_score": self.stats.worst_score,
            },
            "assessment": {
                "level": self.assessment.level.value,
                "reasons": list(self.assessment.reasons),
            },
        }


# ---------------------------------------------------------------------------
# Diversity assessment
# ---------------------------------------------------------------------------


def _assess_diversity(stats: DiversityStats) -> DiversityAssessment:
    reasons: list[str] = []
    total = stats.valid_count

    if total == 0:
        return DiversityAssessment(
            level=DiversityLevel.LOW,
            reasons=["No valid strategies in this batch."],
        )

    # Strategy names
    n_unique = len(stats.unique_strategy_names)
    if stats.duplicate_strategy_names:
        reasons.append(
            f"{n_unique}/{total} unique names — "
            f"duplicates: {', '.join(stats.duplicate_strategy_names)}"
        )
    else:
        reasons.append(f"{n_unique}/{total} unique names")

    # Hypotheses
    n_hyp_total = len(stats.all_hypotheses)
    n_hyp_unique = len(stats.unique_hypotheses)
    if stats.duplicate_hypotheses:
        reasons.append(f"{n_hyp_unique}/{n_hyp_total} unique hypotheses — duplicates detected")
    else:
        reasons.append(f"{n_hyp_unique}/{n_hyp_total} unique hypotheses")

    # Entry rules
    if stats.duplicate_entry_rules:
        if len(stats.unique_entry_rules) == 1:
            reasons.append("Entry rules identical across all strategies")
        else:
            reasons.append(
                f"{len(stats.duplicate_entry_rules)} duplicate entry rule(s)"
            )

    # Exit rules
    if stats.duplicate_exit_rules:
        if len(stats.unique_exit_rules) == 1:
            reasons.append("Exit rules identical across all strategies")
        else:
            reasons.append(
                f"{len(stats.duplicate_exit_rules)} duplicate exit rule(s)"
            )

    # Signals
    if stats.unique_signal_configs < total:
        reasons.append(
            f"Signal configuration duplicated "
            f"({stats.unique_signal_configs} unique / {total} strategies)"
        )
    else:
        reasons.append(f"{stats.unique_signal_configs} unique signal configuration(s)")

    # Scores
    if stats.average_score is not None:
        reasons.append(
            f"Scores: avg={stats.average_score:.1f}, "
            f"best={stats.best_score:.1f}, "
            f"worst={stats.worst_score:.1f}"
        )

    # Level
    problems = sum([
        bool(stats.duplicate_strategy_names),
        bool(stats.duplicate_hypotheses),
        bool(stats.duplicate_entry_rules),
        stats.unique_signal_configs < total,
    ])

    if problems == 0:
        level = DiversityLevel.HIGH
    elif problems == 1:
        level = DiversityLevel.MEDIUM
    else:
        level = DiversityLevel.LOW
        reasons.append("Recommend increasing diversity pressure.")

    return DiversityAssessment(level=level, reasons=reasons)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def inspect_batch(result: AIBatchRunResult) -> BatchInspectionResult:
    """Compute inspection data from a batch result.

    Args:
        result: A fully populated AIBatchRunResult (loaded from JSON or produced
                directly by AIBatchResearchRunner).

    Returns:
        BatchInspectionResult with a summary table, diversity stats, and an
        overall diversity assessment.  No I/O or LLM calls are made.
    """
    # --- Summary rows (all items) ---
    rows: list[StrategyRow] = []
    for item in result.items:
        hyp = _get_hypothesis(item)
        hyp_short = (hyp[:57] + "...") if len(hyp) > 60 else hyp
        uni = _get_universe(item)
        rows.append(
            StrategyRow(
                index=item.index,
                score=item.score,
                name=_get_strategy_name(item) or "(invalid)",
                valid=item.valid,
                hypothesis_short=hyp_short,
                universe=", ".join(uni) if uni else "-",
            )
        )

    # --- Diversity stats ---
    valid_items = [it for it in result.items if it.valid]

    all_names = [_get_strategy_name(it) for it in valid_items]
    all_hyps = [_get_hypothesis(it) for it in result.items if _get_hypothesis(it)]
    all_entry = [_get_entry_rules(it) for it in valid_items]
    all_exit = [_get_exit_rules(it) for it in valid_items]
    all_signal_keys = [_get_signal_key(it) for it in valid_items]
    scores = [it.score for it in valid_items if it.score is not None]

    unique_sigs = {k for k in all_signal_keys if k}

    stats = DiversityStats(
        total_count=len(result.items),
        valid_count=result.valid_count,
        invalid_count=result.invalid_count,
        all_strategy_names=all_names,
        unique_strategy_names=_unique_nonempty(all_names),
        duplicate_strategy_names=_find_duplicates(all_names),
        all_hypotheses=all_hyps,
        unique_hypotheses=_unique_nonempty(all_hyps),
        duplicate_hypotheses=_find_duplicates(all_hyps),
        unique_entry_rules=_unique_nonempty(all_entry),
        duplicate_entry_rules=_find_duplicates(all_entry),
        unique_exit_rules=_unique_nonempty(all_exit),
        duplicate_exit_rules=_find_duplicates(all_exit),
        signal_keys=all_signal_keys,
        unique_signal_configs=len(unique_sigs),
        scores=scores,
        average_score=sum(scores) / len(scores) if scores else None,
        best_score=max(scores) if scores else None,
        worst_score=min(scores) if scores else None,
    )

    assessment = _assess_diversity(stats)

    return BatchInspectionResult(rows=rows, stats=stats, assessment=assessment)
