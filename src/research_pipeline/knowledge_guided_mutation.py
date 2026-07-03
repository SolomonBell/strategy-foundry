"""Knowledge-guided deterministic mutation of ResearchCandidates.

Maps ResearchKnowledgeEntry tags to structural mutations:

  high_volatility  → add HISTORICAL_VOLATILITY (or ATR if HVOL already present)
  negative_cagr    → add RSI (if absent)
  large_drawdown   → reduce max_position_pct ≤ 0.10, enable allow_cash,
                     set weighting_method = volatility_weight
  low_trade_count  → shorten primary factor lookback by one step
  positive_rsi     → informational; no structural change
  positive_hvol    → informational; no structural change

Tags from all entries are merged (union) before rule evaluation.
Rules are applied in a deterministic order.
The original candidate is never modified.

Public API:
    KnowledgeGuidedMutationService   — class
    mutate_with_knowledge            — functional shorthand
"""

from __future__ import annotations

import uuid
from typing import Any

from src.alpha.model import AlphaFactorType
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchCandidateValidator,
)
from src.research_pipeline.research_candidate_mutation_service import (
    ResearchCandidateMutationResult,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_KNOWLEDGE_FACTOR_LOOKBACK: dict[AlphaFactorType, int] = {
    AlphaFactorType.HISTORICAL_VOLATILITY: 20,
    AlphaFactorType.ATR: 14,
    AlphaFactorType.RSI: 14,
}

_KNOWLEDGE_FACTOR_WEIGHT: float = 0.25
_LARGE_DRAWDOWN_MAX_POSITION_PCT: float = 0.10

_LOOKBACK_STEPS: list[int] = [20, 30, 50, 63, 100, 126, 150, 200, 252]

_LOOKBACK_MUTABLE: frozenset[AlphaFactorType] = frozenset({
    AlphaFactorType.MOMENTUM,
    AlphaFactorType.RETURN_LOOKBACK,
    AlphaFactorType.SMA_DISTANCE,
})


# ---------------------------------------------------------------------------
# KnowledgeGuidedMutationService
# ---------------------------------------------------------------------------


class KnowledgeGuidedMutationService:
    """Apply knowledge-guided mutations to a ResearchCandidate.

    Each call to mutate_with_knowledge() collects the union of tags from all
    supplied knowledge entries, applies matching deterministic rules, and
    returns a new candidate.  The original candidate is never modified.
    """

    def __init__(self, validator: object | None = None) -> None:
        self._validator = (
            validator if validator is not None else ResearchCandidateValidator()
        )

    def mutate_with_knowledge(
        self,
        candidate: ResearchCandidate,
        knowledge_entries: list,
    ) -> ResearchCandidateMutationResult:
        """Apply knowledge-guided mutations based on the union of entry tags.

        Args:
            candidate:         Base candidate. Never modified.
            knowledge_entries: ResearchKnowledgeEntry objects from earlier
                               campaign iterations.

        Returns:
            ResearchCandidateMutationResult. Valid when at least one rule fired
            and the resulting candidate passed validation.
        """
        if not knowledge_entries:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason="no knowledge entries supplied",
                errors=["no knowledge entries: nothing to guide mutation"],
            )

        tags = _collect_tags(knowledge_entries)

        candidate_dict = candidate.to_dict()
        alpha_dict: dict[str, Any] = dict(candidate_dict["alpha_model"])
        factors: list[dict[str, Any]] = [dict(f) for f in alpha_dict["factors"]]
        portfolio_dict: dict[str, Any] = dict(candidate_dict["portfolio_model"])
        constraints_dict: dict[str, Any] = dict(portfolio_dict["constraints"])

        applied_rules: list[str] = []

        if "high_volatility" in tags:
            current_types = {AlphaFactorType(f["factor_type"]) for f in factors}
            if AlphaFactorType.HISTORICAL_VOLATILITY not in current_types:
                factors = _add_factor(factors, AlphaFactorType.HISTORICAL_VOLATILITY)
                applied_rules.append("high_volatility")
            elif AlphaFactorType.ATR not in current_types:
                factors = _add_factor(factors, AlphaFactorType.ATR)
                applied_rules.append("high_volatility")

        if "negative_cagr" in tags:
            current_types = {AlphaFactorType(f["factor_type"]) for f in factors}
            if AlphaFactorType.RSI not in current_types:
                factors = _add_factor(factors, AlphaFactorType.RSI)
                applied_rules.append("negative_cagr")

        if "large_drawdown" in tags:
            changed = False
            if constraints_dict["max_position_pct"] > _LARGE_DRAWDOWN_MAX_POSITION_PCT:
                constraints_dict["max_position_pct"] = _LARGE_DRAWDOWN_MAX_POSITION_PCT
                changed = True
            if not constraints_dict["allow_cash"]:
                constraints_dict["allow_cash"] = True
                changed = True
            if portfolio_dict["weighting_method"] != "volatility_weight":
                portfolio_dict["weighting_method"] = "volatility_weight"
                changed = True
            if changed:
                applied_rules.append("large_drawdown")

        if "low_trade_count" in tags:
            primary_idx = _find_primary_mutable_factor_index(factors)
            if primary_idx is not None:
                lb = int(factors[primary_idx]["lookback"])
                new_lb = _step_lookback_down(lb)
                if new_lb is not None:
                    factors = [dict(f) for f in factors]
                    factors[primary_idx]["lookback"] = new_lb
                    applied_rules.append("low_trade_count")

        if not applied_rules:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=f"no rules applied for tags: {sorted(tags)}",
                errors=[f"no matching rules applied for tags: {sorted(tags)}"],
            )

        portfolio_dict["constraints"] = constraints_dict
        alpha_dict["factors"] = factors
        candidate_dict["alpha_model"] = alpha_dict
        candidate_dict["portfolio_model"] = portfolio_dict
        candidate_dict["id"] = str(uuid.uuid4())
        candidate_dict["status"] = CandidateStatus.DRAFT.value

        mutated = ResearchCandidate.from_dict(candidate_dict)

        validation = self._validator.validate(mutated)
        if not validation.valid:
            return ResearchCandidateMutationResult(
                original_candidate=candidate,
                mutated_candidate=None,
                mutation_reason=_build_reason(applied_rules),
                errors=list(validation.errors),
                warnings=list(validation.warnings),
            )

        return ResearchCandidateMutationResult(
            original_candidate=candidate,
            mutated_candidate=mutated,
            mutation_reason=_build_reason(applied_rules),
            warnings=list(validation.warnings),
        )


# ---------------------------------------------------------------------------
# Functional shorthand
# ---------------------------------------------------------------------------


def mutate_with_knowledge(
    candidate: ResearchCandidate,
    knowledge_entries: list,
) -> ResearchCandidateMutationResult:
    """Functional shorthand for KnowledgeGuidedMutationService().mutate_with_knowledge()."""
    return KnowledgeGuidedMutationService().mutate_with_knowledge(
        candidate, knowledge_entries
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _collect_tags(entries: list) -> set[str]:
    tags: set[str] = set()
    for entry in entries:
        tags.update(getattr(entry, "tags", []))
    return tags


def _add_factor(
    factors: list[dict[str, Any]],
    factor_type: AlphaFactorType,
) -> list[dict[str, Any]]:
    """Return a new list with factor_type appended at _KNOWLEDGE_FACTOR_WEIGHT.

    Existing weights are scaled by (1 - _KNOWLEDGE_FACTOR_WEIGHT) so the
    total remains 1.0.
    """
    scale = 1.0 - _KNOWLEDGE_FACTOR_WEIGHT
    new_factors = [{**f, "weight": round(f["weight"] * scale, 10)} for f in factors]
    lb = _KNOWLEDGE_FACTOR_LOOKBACK[factor_type]
    new_factors.append({
        "name": f"{factor_type.value}-{lb}",
        "factor_type": factor_type.value,
        "lookback": lb,
        "weight": _KNOWLEDGE_FACTOR_WEIGHT,
        "direction": "positive",
        "parameters": {},
    })
    return new_factors


def _find_primary_mutable_factor_index(factors: list[dict[str, Any]]) -> int | None:
    """Return the index of the highest-weight factor eligible for lookback mutation."""
    best_idx: int | None = None
    best_weight: float = -1.0
    for i, f in enumerate(factors):
        try:
            ft = AlphaFactorType(f["factor_type"])
        except ValueError:
            continue
        if ft in _LOOKBACK_MUTABLE and abs(f["weight"]) > best_weight:
            best_weight = abs(f["weight"])
            best_idx = i
    return best_idx


def _step_lookback_down(current: int) -> int | None:
    """Return the next shorter lookback step, or None if already at minimum."""
    if current <= _LOOKBACK_STEPS[0]:
        return None
    for i, step in enumerate(_LOOKBACK_STEPS):
        if step >= current:
            target_idx = i - 1
            if target_idx < 0:
                return None
            return _LOOKBACK_STEPS[target_idx]
    # current is beyond the table maximum — snap to the second-to-last step.
    return _LOOKBACK_STEPS[-2]


def _build_reason(applied_rules: list[str]) -> str:
    rules_str = ", ".join(applied_rules)
    return f"knowledge-guided mutation applied rules: [{rules_str}]"
