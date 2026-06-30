"""Tests for ResearchKnowledgeExtractor — Phase 16A.

Coverage:
  - extract() returns a ResearchKnowledgeEntry.
  - source field equals result.id.
  - hypothesis field equals pipeline_run.input.hypothesis.
  - supporting_evidence populated from backtest metrics for valid run.
  - supporting_evidence includes score and passed for scored runs.
  - supporting_evidence includes errors for failed runs.
  - confidence derived from analysis_report.confidence_score when available.
  - confidence 0.0 for runs with no backtest (failed early).
  - confidence derived from trade count when no analysis report.
  - tags populated: factor type tags from alpha_model.
  - tags populated: performance tags (high_sharpe, low_trades, etc.).
  - tags populated: passed/failed from scoring result.
  - tags populated: execution_failed for invalid runs.
  - tags populated: assessment tag from analysis_report.
  - tags are sorted (deterministic order).
  - Repeated extraction of same result gives same title, summary, evidence, confidence, tags.
  - No LLM dependency on the extractor class.
  - No network calls.
  - title is non-empty for all result types.
  - summary is non-empty for all result types.
  - Package-level imports.
"""

from __future__ import annotations

import socket
import uuid
from typing import Any

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


_HYP = HypothesisPromptOutput(
    hypothesis="High past-12-month return securities continue to outperform.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=[],
)
_INPUT = StrategyGenerationInput(
    hypothesis="High past-12-month return securities continue to outperform.",
    universe=["SPY"],
)


def _base_candidate_dict(*, candidate_id: str | None = None, lookback: int = 252) -> dict:
    return {
        "id": candidate_id or str(uuid.uuid4()),
        "name": "momentum-252-v1",
        "description": "12-month price momentum strategy.",
        "status": "draft",
        "tags": [],
        "notes": [],
        "hypothesis": {
            "title": "Price Momentum",
            "statement": "Past winners outperform.",
            "rationale": "Academic literature.",
            "expected_edge": "Momentum premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "momentum-alpha",
            "description": f"Single {lookback}-day momentum factor.",
            "factors": [
                {
                    "name": f"{lookback}d-momentum",
                    "factor_type": "momentum",
                    "lookback": lookback,
                    "weight": 1.0,
                    "direction": "positive",
                }
            ],
            "score_method": "weighted_sum",
            "entry_threshold": 0.5,
            "exit_threshold": 0.0,
        },
        "portfolio_model": {
            "name": "top-20-equal-weight",
            "description": "Top 20 equal weight.",
            "selection_method": "top_n",
            "selection_value": 20,
            "weighting_method": "equal_weight",
            "constraints": {
                "max_positions": 20,
                "max_position_pct": 0.10,
                "min_position_pct": 0.02,
                "allow_cash": True,
                "long_only": True,
            },
            "rebalance_frequency": "monthly",
        },
        "risk_model": {
            "name": "basic-risk",
            "description": "20% max drawdown.",
            "constraints": [
                {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
            ],
            "allow_margin": False,
            "allow_shorting": False,
        },
        "execution_model": {
            "name": "daily-close",
            "description": "Daily market close.",
            "style": "market_close",
            "frequency": "daily",
            "cost": {"model": "fixed_bps", "value": 5.0},
            "allow_partial_fills": True,
            "minimum_holding_days": 1,
        },
    }


def _make_candidate(*, lookback: int = 252) -> ResearchCandidate:
    return ResearchCandidate.from_dict(_base_candidate_dict(lookback=lookback))


def _make_pipeline_run(candidate: ResearchCandidate | None = None) -> ResearchPipelineRun:
    cand = candidate or _make_candidate()
    result = ResearchPipelineResult(
        hypothesis=_HYP,
        research_candidate=cand,
        strategy_spec=None,
        errors=[],
    )
    return ResearchPipelineRun.create(input=_INPUT, result=result)


def _make_failed_pipeline_run(errors: list[str] | None = None) -> ResearchPipelineRun:
    result = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=errors or ["hypothesis stage failed"],
    )
    return ResearchPipelineRun.create(input=_INPUT, result=result)


def _make_backtest_result(
    *,
    sharpe: float = 1.5,
    cagr: float = 10.0,
    drawdown: float = 12.0,
    trades: float = 40.0,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake-engine",
        strategy_name="momentum-252-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": sharpe,
            "cagr_pct": cagr,
            "max_drawdown_pct": drawdown,
            "total_trades": trades,
        },
    )


def _make_score_result(*, passed: bool = True, score: float = 78.0) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=[] if passed else ["Sharpe ratio below threshold (0.50): 0.450"],
        warnings=[],
        metric_scores={"sharpe": 22.0, "cagr": 18.0, "drawdown": 16.0, "trade_count": 10.0},
        strategy_return_pct=10.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=8.0,
        excess_return_pct=2.0,
        outperformed_benchmark=True,
    )


def _make_analysis_report(
    *,
    overall_assessment: str = "acceptable",
    confidence_score: float = 0.8,
    strengths: list[str] | None = None,
    weaknesses: list[str] | None = None,
) -> AnalysisReport:
    return AnalysisReport(
        strategy_name="momentum-252-v1",
        executive_summary="Solid momentum strategy with acceptable risk-adjusted returns.",
        overall_assessment=overall_assessment,
        strengths=strengths or ["positive Sharpe ratio"],
        weaknesses=weaknesses or ["moderate drawdown"],
        risk_assessment="moderate",
        benchmark_assessment="outperforms SPY by 2%",
        suggested_improvements=["reduce leverage"],
        warnings=[],
        confidence_score=confidence_score,
        supporting_metrics={"sharpe_ratio": 1.5},
    )


def _make_full_result(
    *,
    sharpe: float = 1.5,
    trades: float = 40.0,
    passed: bool = True,
    score: float = 78.0,
    overall_assessment: str = "acceptable",
    confidence_score: float = 0.8,
    candidate: ResearchCandidate | None = None,
) -> ResearchExecutionResult:
    """A complete, valid execution result."""
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(candidate),
        execution_result=_make_backtest_result(sharpe=sharpe, trades=trades),
        score_result=_make_score_result(passed=passed, score=score),
        analysis_report=_make_analysis_report(
            overall_assessment=overall_assessment,
            confidence_score=confidence_score,
        ),
        errors=[],
        warnings=[],
    )


def _make_failed_result(errors: list[str] | None = None) -> ResearchExecutionResult:
    """A failed result with no backtest/score/analysis."""
    errs = errors or ["pipeline stage failed: hypothesis rejected"]
    return ResearchExecutionResult(
        pipeline_run=_make_failed_pipeline_run(errors=errs),
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=errs,
        warnings=[],
    )


def _make_partial_result(*, sharpe: float = 1.2, trades: float = 15.0) -> ResearchExecutionResult:
    """A result with backtest + score but no analysis report."""
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(sharpe=sharpe, trades=trades),
        score_result=_make_score_result(passed=True, score=72.0),
        analysis_report=None,
        errors=[],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Basic contract
# ---------------------------------------------------------------------------


def test_extract_returns_knowledge_entry() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    entry = extractor.extract(result)
    assert isinstance(entry, ResearchKnowledgeEntry)


def test_extract_source_equals_result_id() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    entry = extractor.extract(result)
    assert entry.source == result.id


def test_extract_hypothesis_from_pipeline_input() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    entry = extractor.extract(result)
    assert entry.hypothesis == _INPUT.hypothesis


def test_extract_entry_is_valid() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    entry = extractor.extract(result)
    assert entry.valid is True


# ---------------------------------------------------------------------------
# title
# ---------------------------------------------------------------------------


def test_title_nonempty_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert len(entry.title.strip()) > 0


def test_title_nonempty_for_failed_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    assert len(entry.title.strip()) > 0


def test_title_contains_strategy_name_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert "momentum-252-v1" in entry.title


def test_title_contains_assessment_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(overall_assessment="strong"))
    assert "strong" in entry.title


def test_title_contains_failed_for_invalid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    assert "Failed" in entry.title or "failed" in entry.title


def test_title_for_partial_result_nonempty() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_partial_result())
    assert len(entry.title.strip()) > 0


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def test_summary_nonempty_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert len(entry.summary.strip()) > 0


def test_summary_nonempty_for_failed_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    assert len(entry.summary.strip()) > 0


def test_summary_mentions_sharpe_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(sharpe=1.5))
    assert "1.50" in entry.summary or "Sharpe" in entry.summary


def test_summary_mentions_assessment_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(overall_assessment="strong"))
    assert "strong" in entry.summary


def test_summary_mentions_error_for_failed_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    err = "pipeline stage failed: hypothesis rejected"
    entry = extractor.extract(_make_failed_result(errors=[err]))
    assert "failed" in entry.summary.lower() or err[:30] in entry.summary


# ---------------------------------------------------------------------------
# supporting_evidence
# ---------------------------------------------------------------------------


def test_evidence_contains_sharpe_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(sharpe=1.5))
    assert "sharpe_ratio" in entry.supporting_evidence
    assert entry.supporting_evidence["sharpe_ratio"] == 1.5


def test_evidence_contains_cagr_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert "cagr_pct" in entry.supporting_evidence


def test_evidence_contains_drawdown_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert "max_drawdown_pct" in entry.supporting_evidence


def test_evidence_contains_total_trades_for_valid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(trades=40.0))
    assert "total_trades" in entry.supporting_evidence
    assert entry.supporting_evidence["total_trades"] == 40.0


def test_evidence_contains_score_when_scored() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(score=78.0))
    assert "score" in entry.supporting_evidence
    assert entry.supporting_evidence["score"] == 78.0


def test_evidence_contains_passed_when_scored() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(passed=True))
    assert "passed" in entry.supporting_evidence
    assert entry.supporting_evidence["passed"] is True


def test_evidence_contains_errors_for_failed_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    err = "hypothesis rejected"
    entry = extractor.extract(_make_failed_result(errors=[err]))
    assert "errors" in entry.supporting_evidence
    assert err in entry.supporting_evidence["errors"]


def test_evidence_empty_for_failed_early_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    # sharpe_ratio should not be present since backtest never ran
    assert "sharpe_ratio" not in entry.supporting_evidence


def test_evidence_contains_overall_assessment_when_analysis_present() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(overall_assessment="strong"))
    assert entry.supporting_evidence.get("overall_assessment") == "strong"


# ---------------------------------------------------------------------------
# confidence
# ---------------------------------------------------------------------------


def test_confidence_from_analysis_report_when_available() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(confidence_score=0.85))
    assert entry.confidence == 0.85


def test_confidence_zero_for_failed_early_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    assert entry.confidence == 0.0


def test_confidence_derived_from_trades_when_no_analysis() -> None:
    extractor = ResearchKnowledgeExtractor()
    # 10 trades → confidence = min(10/20, 0.5) = 0.5
    entry = extractor.extract(_make_partial_result(trades=10.0))
    assert entry.confidence == pytest.approx(0.5)


def test_confidence_caps_at_0_5_without_analysis_report() -> None:
    extractor = ResearchKnowledgeExtractor()
    # 100 trades → capped at 0.5
    entry = extractor.extract(_make_partial_result(trades=100.0))
    assert entry.confidence == pytest.approx(0.5)


def test_confidence_between_0_and_1() -> None:
    extractor = ResearchKnowledgeExtractor()
    for result in [_make_full_result(), _make_failed_result(), _make_partial_result()]:
        entry = extractor.extract(result)
        assert 0.0 <= entry.confidence <= 1.0


# ---------------------------------------------------------------------------
# tags
# ---------------------------------------------------------------------------


def test_tags_contain_momentum_for_momentum_strategy() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert "momentum" in entry.tags


def test_tags_contain_passed_when_scoring_passed() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(passed=True))
    assert "passed" in entry.tags


def test_tags_contain_failed_when_scoring_failed() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(sharpe=0.3),
        score_result=_make_score_result(passed=False, score=30.0),
        analysis_report=None,
        errors=[],
        warnings=[],
    )
    entry = extractor.extract(result)
    assert "failed" in entry.tags


def test_tags_contain_high_sharpe_for_high_sharpe() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(sharpe=2.0))
    assert "high_sharpe" in entry.tags


def test_tags_contain_low_sharpe_for_very_low_sharpe() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(sharpe=0.3),
        score_result=_make_score_result(passed=False, score=20.0),
        analysis_report=None,
        errors=[],
        warnings=[],
    )
    entry = extractor.extract(result)
    assert "low_sharpe" in entry.tags


def test_tags_contain_low_trades_for_few_trades() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(trades=5.0),
        score_result=None,
        analysis_report=None,
        errors=[],
        warnings=[],
    )
    entry = extractor.extract(result)
    assert "low_trades" in entry.tags


def test_tags_contain_high_trades_for_many_trades() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(trades=80.0),
        score_result=None,
        analysis_report=None,
        errors=[],
        warnings=[],
    )
    entry = extractor.extract(result)
    assert "high_trades" in entry.tags


def test_tags_contain_execution_failed_for_invalid_result() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_failed_result())
    assert "execution_failed" in entry.tags


def test_tags_contain_assessment_when_analysis_present() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result(overall_assessment="strong"))
    assert "strong" in entry.tags


def test_tags_contain_outperforms_benchmark() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert "outperforms_benchmark" in entry.tags


def test_tags_are_sorted() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert entry.tags == sorted(entry.tags)


def test_tags_are_list() -> None:
    extractor = ResearchKnowledgeExtractor()
    entry = extractor.extract(_make_full_result())
    assert isinstance(entry.tags, list)


# ---------------------------------------------------------------------------
# Determinism: identical inputs → identical content
# ---------------------------------------------------------------------------


def test_deterministic_title_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.title == e2.title


def test_deterministic_summary_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.summary == e2.summary


def test_deterministic_evidence_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.supporting_evidence == e2.supporting_evidence


def test_deterministic_confidence_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.confidence == e2.confidence


def test_deterministic_tags_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.tags == e2.tags


def test_deterministic_source_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.source == e2.source


def test_deterministic_hypothesis_on_repeated_extraction() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    assert e1.hypothesis == e2.hypothesis


# ---------------------------------------------------------------------------
# No LLM
# ---------------------------------------------------------------------------


def test_extractor_has_no_llm_dependency() -> None:
    import inspect
    import src.research_knowledge.knowledge_extractor as mod

    src_text = inspect.getsource(mod)
    assert "claude" not in src_text.lower() or "import" not in src_text.lower()
    assert "anthropic" not in src_text.lower()
    # Extractor should not import from src.llm
    assert "from src.llm" not in src_text


def test_extractor_init_requires_no_arguments() -> None:
    extractor = ResearchKnowledgeExtractor()
    assert extractor is not None


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls_during_extraction() -> None:
    original_getaddrinfo = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call during extraction: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        extractor = ResearchKnowledgeExtractor()
        result = _make_full_result()
        entry = extractor.extract(result)
        assert entry.source == result.id
    finally:
        socket.getaddrinfo = original_getaddrinfo


# ---------------------------------------------------------------------------
# Multi-factor extraction (Phase 18A)
# ---------------------------------------------------------------------------


def _make_multi_factor_candidate(factors: list[dict]) -> ResearchCandidate:
    """Return a ResearchCandidate with the given factors list."""
    d = _base_candidate_dict()
    d["alpha_model"]["factors"] = factors
    return ResearchCandidate.from_dict(d)


def _two_factor_candidate() -> ResearchCandidate:
    return _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.4, "direction": "positive"},
    ])


def _three_factor_candidate() -> ResearchCandidate:
    return _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.25, "direction": "positive"},
        {"name": "f3-return", "factor_type": "return_lookback", "lookback": 126,
         "weight": 0.15, "direction": "positive"},
    ])


def test_multi_factor_tag_added_for_two_factor_candidate() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    assert "multi_factor" in entry.tags


def test_multi_factor_tag_not_added_for_single_factor() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()  # default single-factor candidate
    entry = extractor.extract(result)
    assert "multi_factor" not in entry.tags


def test_multi_factor_all_type_tags_present() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    assert "momentum" in entry.tags
    assert "sma_distance" in entry.tags


def test_strongest_factor_tag_identifies_heaviest() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    # f1-momentum has weight 0.6 (heaviest)
    assert "strongest_factor_momentum" in entry.tags


def test_factor_combo_tag_contains_both_types_sorted() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    # "momentum" < "sma_distance" alphabetically → factor_combo_momentum_sma_distance
    assert "factor_combo_momentum_sma_distance" in entry.tags


def test_factor_combo_tag_three_factors() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_three_factor_candidate())
    entry = extractor.extract(result)
    assert "factor_combo_momentum_return_lookback_sma_distance" in entry.tags


def test_multi_factor_evidence_contains_weight_keys() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    weight_keys = [k for k in entry.supporting_evidence if k.startswith("weight_")]
    assert len(weight_keys) == 2


def test_multi_factor_evidence_weight_key_format() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    assert "weight_momentum_252" in entry.supporting_evidence
    assert "weight_sma_distance_50" in entry.supporting_evidence


def test_multi_factor_evidence_weight_values_correct() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry = extractor.extract(result)
    assert entry.supporting_evidence["weight_momentum_252"] == 0.6
    assert entry.supporting_evidence["weight_sma_distance_50"] == 0.4


def test_single_factor_evidence_has_no_weight_keys() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()  # single-factor
    entry = extractor.extract(result)
    weight_keys = [k for k in entry.supporting_evidence if k.startswith("weight_")]
    assert len(weight_keys) == 0


def test_multi_factor_extraction_is_deterministic() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result(candidate=_two_factor_candidate())
    entry1 = extractor.extract(result)
    entry2 = extractor.extract(result)
    assert entry1.tags == entry2.tags
    assert entry1.supporting_evidence == entry2.supporting_evidence


def test_multi_factor_strongest_tag_reflects_actual_heaviest() -> None:
    extractor = ResearchKnowledgeExtractor()
    # Make sma_distance the heaviest
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.3, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.7, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "strongest_factor_sma_distance" in entry.tags
    assert "strongest_factor_momentum" not in entry.tags


# ---------------------------------------------------------------------------
# Factor family tags (Phase 18B)
# ---------------------------------------------------------------------------


def test_single_trend_factor_produces_family_trend_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()  # default: single MOMENTUM factor
    entry = extractor.extract(result)
    assert "family_trend" in entry.tags


def test_rsi_factor_produces_family_mean_reversion_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([{
        "name": "rsi-14", "factor_type": "rsi", "lookback": 14,
        "weight": 1.0, "direction": "positive",
    }])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "family_mean_reversion" in entry.tags


def test_historical_volatility_factor_produces_family_volatility_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([{
        "name": "hvol-20", "factor_type": "historical_volatility", "lookback": 20,
        "weight": 1.0, "direction": "positive",
    }])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "family_volatility" in entry.tags


def test_atr_factor_produces_family_volatility_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([{
        "name": "atr-14", "factor_type": "atr", "lookback": 14,
        "weight": 1.0, "direction": "positive",
    }])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "family_volatility" in entry.tags


def test_strongest_family_tag_for_single_factor() -> None:
    extractor = ResearchKnowledgeExtractor()
    result = _make_full_result()  # MOMENTUM → TREND
    entry = extractor.extract(result)
    assert "strongest_family_trend" in entry.tags


def test_mixed_family_produces_family_combo_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-rsi", "factor_type": "rsi", "lookback": 14,
         "weight": 0.4, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "family_combo_mean_reversion_trend" in entry.tags


def test_mixed_family_produces_both_family_tags() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-rsi", "factor_type": "rsi", "lookback": 14,
         "weight": 0.4, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    assert "family_trend" in entry.tags
    assert "family_mean_reversion" in entry.tags


def test_three_family_combo_tag_is_sorted() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.5, "direction": "positive"},
        {"name": "f2-rsi", "factor_type": "rsi", "lookback": 14,
         "weight": 0.3, "direction": "positive"},
        {"name": "f3-atr", "factor_type": "atr", "lookback": 14,
         "weight": 0.2, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    # Three distinct families: trend, mean_reversion, volatility
    # sorted: mean_reversion < trend < volatility
    assert "family_combo_mean_reversion_trend_volatility" in entry.tags


def test_strongest_family_reflects_heaviest_factor() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.3, "direction": "positive"},
        {"name": "f2-rsi", "factor_type": "rsi", "lookback": 14,
         "weight": 0.7, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    # RSI (0.7) is heaviest → mean_reversion family
    assert "strongest_family_mean_reversion" in entry.tags
    assert "strongest_family_trend" not in entry.tags


def test_same_family_no_combo_tag() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.4, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    entry = extractor.extract(result)
    # Both are TREND — no combo tag (only one distinct family)
    family_combo_tags = [t for t in entry.tags if t.startswith("family_combo_")]
    assert len(family_combo_tags) == 0


def test_family_tags_are_deterministic() -> None:
    extractor = ResearchKnowledgeExtractor()
    candidate = _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-rsi", "factor_type": "rsi", "lookback": 14,
         "weight": 0.4, "direction": "positive"},
    ])
    result = _make_full_result(candidate=candidate)
    e1 = extractor.extract(result)
    e2 = extractor.extract(result)
    family_tags1 = sorted(t for t in e1.tags if t.startswith("family"))
    family_tags2 = sorted(t for t in e2.tags if t.startswith("family"))
    assert family_tags1 == family_tags2


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_extractor() -> None:
    from src.research_knowledge import ResearchKnowledgeExtractor as E
    assert E is ResearchKnowledgeExtractor
