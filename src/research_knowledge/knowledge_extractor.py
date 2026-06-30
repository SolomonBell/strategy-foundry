"""ResearchKnowledgeExtractor — deterministic extraction of research insights.

Extracts a ResearchKnowledgeEntry from a completed ResearchExecutionResult
without calling an LLM, making network requests, or running backtests.
All extraction rules are deterministic: identical inputs produce identical
title, summary, supporting_evidence, confidence, and tags.

Classes:
    ResearchKnowledgeExtractor
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.alpha.families import FACTOR_FAMILY
from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry

if TYPE_CHECKING:
    from src.research_pipeline.research_execution_service import ResearchExecutionResult


class ResearchKnowledgeExtractor:
    """Deterministically extracts a ResearchKnowledgeEntry from a ResearchExecutionResult.

    No LLM.  No network.  No backtest.  Evidence extraction only.

    Usage::

        extractor = ResearchKnowledgeExtractor()
        entry = extractor.extract(execution_result)
    """

    def extract(self, result: ResearchExecutionResult) -> ResearchKnowledgeEntry:
        """Extract a knowledge entry from *result*.

        The id and created_at of the returned entry are freshly generated.
        All other fields (title, summary, hypothesis, supporting_evidence,
        confidence, tags) are deterministic functions of *result*.

        Args:
            result: A completed ResearchExecutionResult (valid or failed).

        Returns:
            ResearchKnowledgeEntry capturing the key findings of the experiment.
        """
        return ResearchKnowledgeEntry.create(
            source=result.id,
            title=_build_title(result),
            summary=_build_summary(result),
            hypothesis=result.pipeline_run.input.hypothesis,
            supporting_evidence=_build_evidence(result),
            confidence=_extract_confidence(result),
            tags=_extract_tags(result),
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _get_strategy_name(result: ResearchExecutionResult) -> str:
    """Return the strategy name from the most specific available source."""
    if result.analysis_report is not None:
        return result.analysis_report.strategy_name
    candidate = result.pipeline_run.result.research_candidate
    if candidate is not None:
        return candidate.name
    spec = result.pipeline_run.result.strategy_spec
    if spec is not None:
        return spec.name
    return "unknown"


def _build_title(result: ResearchExecutionResult) -> str:
    """Build a concise, deterministic title from *result*."""
    strategy_name = _get_strategy_name(result)

    if not result.valid:
        first_error = result.errors[0] if result.errors else "unknown error"
        truncated = first_error[:80] if len(first_error) > 80 else first_error
        return f"Failed: {truncated}"

    if result.analysis_report is not None:
        return f"{strategy_name} — {result.analysis_report.overall_assessment}"

    if result.score_result is not None:
        status = "passed" if result.score_result.passed else "below threshold"
        return f"{strategy_name} — {status}"

    return f"{strategy_name} — execution complete"


def _build_summary(result: ResearchExecutionResult) -> str:
    """Build a factual, deterministic summary from *result*."""
    parts: list[str] = []
    strategy_name = _get_strategy_name(result)

    if not result.valid:
        error_text = "; ".join(result.errors)
        parts.append(f"Execution of '{strategy_name}' failed: {error_text}.")
        return " ".join(parts)

    parts.append(f"Strategy '{strategy_name}' completed execution.")

    if result.execution_result is not None:
        m = result.execution_result.metrics
        metric_parts: list[str] = []
        sharpe = m.get("sharpe_ratio")
        cagr = m.get("cagr_pct")
        dd = m.get("max_drawdown_pct")
        trades = m.get("total_trades")

        if sharpe is not None:
            metric_parts.append(f"Sharpe {float(sharpe):.2f}")
        if cagr is not None:
            metric_parts.append(f"CAGR {float(cagr):.1f}%")
        if dd is not None:
            metric_parts.append(f"max drawdown {float(dd):.1f}%")
        if trades is not None:
            metric_parts.append(f"{int(float(trades))} trades")

        if metric_parts:
            parts.append(f"Metrics: {', '.join(metric_parts)}.")

    if result.score_result is not None:
        sr = result.score_result
        status = "passed" if sr.passed else "failed"
        parts.append(f"Scored {sr.score:.0f}/100 ({status}).")
        if sr.failure_reasons:
            parts.append(f"Failures: {'; '.join(sr.failure_reasons)}.")

    if result.analysis_report is not None:
        ar = result.analysis_report
        parts.append(f"Assessment: {ar.overall_assessment}.")
        if ar.strengths:
            parts.append(f"Strengths: {', '.join(ar.strengths)}.")
        if ar.weaknesses:
            parts.append(f"Weaknesses: {', '.join(ar.weaknesses)}.")

    return " ".join(parts)


def _build_evidence(result: ResearchExecutionResult) -> dict[str, Any]:
    """Collect all key metrics and observations into a flat evidence dict."""
    evidence: dict[str, Any] = {}

    if result.execution_result is not None:
        evidence.update(result.execution_result.metrics)

    if result.score_result is not None:
        sr = result.score_result
        evidence["score"] = sr.score
        evidence["passed"] = sr.passed
        if sr.failure_reasons:
            evidence["failure_reasons"] = list(sr.failure_reasons)
        if sr.excess_return_pct is not None:
            evidence["excess_return_pct"] = sr.excess_return_pct

    if result.analysis_report is not None:
        ar = result.analysis_report
        evidence["overall_assessment"] = ar.overall_assessment
        evidence["confidence_score"] = ar.confidence_score

    if result.errors:
        evidence["errors"] = list(result.errors)

    # Factor weights for multi-factor models
    candidate = result.pipeline_run.result.research_candidate
    if candidate is not None and len(candidate.alpha_model.factors) > 1:
        for f in candidate.alpha_model.factors:
            evidence[f"weight_{f.factor_type.value}_{f.lookback}"] = f.weight

    return evidence


def _extract_confidence(result: ResearchExecutionResult) -> float:
    """Derive confidence from analysis_report when available, else from trade count."""
    if result.analysis_report is not None:
        return float(result.analysis_report.confidence_score)

    if result.execution_result is not None:
        trades = float(result.execution_result.metrics.get("total_trades", 0))
        return min(trades / 20.0, 0.5)

    return 0.0


def _extract_tags(result: ResearchExecutionResult) -> list[str]:
    """Derive a sorted, deterministic set of categorical tags from *result*."""
    tags: set[str] = set()

    if not result.valid:
        tags.add("execution_failed")

    # Factor type tags from research candidate's alpha model
    candidate = result.pipeline_run.result.research_candidate
    if candidate is not None:
        factors = candidate.alpha_model.factors
        for factor in factors:
            tags.add(factor.factor_type.value)

        if len(factors) > 1:
            tags.add("multi_factor")
            # Strongest factor (highest abs weight)
            strongest = max(factors, key=lambda f: abs(f.weight))
            tags.add(f"strongest_factor_{strongest.factor_type.value}")
            # Deterministic combination tag (sorted type names)
            unique_types = sorted({f.factor_type.value for f in factors})
            if len(unique_types) >= 2:
                tags.add(f"factor_combo_{'_'.join(unique_types)}")

        # Factor family tags
        families = {FACTOR_FAMILY.get(f.factor_type) for f in factors}
        families.discard(None)
        for fam in families:
            tags.add(f"family_{fam.value}")  # type: ignore[union-attr]

        if len(families) >= 2:
            combo = "_".join(sorted(f.value for f in families))  # type: ignore[union-attr]
            tags.add(f"family_combo_{combo}")

        if factors:
            strongest_f = max(factors, key=lambda f: abs(f.weight))
            strongest_fam = FACTOR_FAMILY.get(strongest_f.factor_type)
            if strongest_fam is not None:
                tags.add(f"strongest_family_{strongest_fam.value}")

    # Performance tags from backtest metrics
    if result.execution_result is not None:
        metrics = result.execution_result.metrics

        sharpe = metrics.get("sharpe_ratio")
        if sharpe is not None:
            s = float(sharpe)
            if s >= 1.5:
                tags.add("high_sharpe")
            elif s >= 0.7:
                tags.add("acceptable_sharpe")
            elif s >= 0.5:
                tags.add("marginal_sharpe")
            else:
                tags.add("low_sharpe")

        trades = metrics.get("total_trades")
        if trades is not None:
            t = float(trades)
            if t < 10:
                tags.add("low_trades")
            elif t >= 50:
                tags.add("high_trades")

        dd = metrics.get("max_drawdown_pct")
        if dd is not None:
            d = float(dd)
            if d > 30:
                tags.add("high_drawdown")
            elif d <= 15:
                tags.add("low_drawdown")

    # Score/pass/fail tags
    if result.score_result is not None:
        sr = result.score_result
        tags.add("passed" if sr.passed else "failed")

        if sr.outperformed_benchmark is True:
            tags.add("outperforms_benchmark")
        elif sr.outperformed_benchmark is False:
            tags.add("underperforms_benchmark")

    # Assessment tag from analysis report
    if result.analysis_report is not None:
        tags.add(result.analysis_report.overall_assessment)

    return sorted(tags)
