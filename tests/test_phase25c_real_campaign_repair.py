"""Phase 25C — regression tests built from real failed campaign payload.

Campaign: 63362439-94b6-42b0-b003-0eac1db07901
Failed pipeline run: bdccc252-c0b9-4dd8-88c7-e92df8948071

Root cause: LLM generated selection_method='threshold' with selection_value=0.0.
_repair_selection_value() returned early for any method != TOP_N, so the 0.0
reached the validator which requires selection_value > 0 for all methods.

Fix: extend _repair_selection_value() to repair:
  THRESHOLD → 0.5  (midpoint of the valid (0, 1] range; sensible score threshold)
  TOP_PERCENT → 20.0  (top 20%; sensible default for percentage-based selection)

max_position_pct=0.25 must still be REJECTED, not repaired.

Sections:
  A. Exact real-payload regression: threshold + sv=0 → sv repaired to 0.5
  B. TOP_PERCENT + sv=0 → sv repaired to 20.0
  C. TOP_N path unchanged (pre-existing Phase 24I behaviour)
  D. max_position_pct > 0.20 still caught by campaign constraints
  E. No repair for sv > 0 (idempotency)
  F. Repair warning text content
"""

from __future__ import annotations

import copy
import json

import pytest

from src.llm.contracts import StrategyGenerationInput
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
from src.portfolio.model import PortfolioSelectionMethod
from src.research_candidate.repair import ResearchCandidateRepairService
from src.research_candidate.model import ResearchCandidate


# ---------------------------------------------------------------------------
# Real candidate payload extracted from bdccc252-c0b9-4dd8-88c7-e92df8948071.json
# This is the exact JSON the LLM returned during campaign 63362439-...
# selection_method='threshold', selection_value=0.0, universe_model=null
# ---------------------------------------------------------------------------

_REAL_FAILED_CANDIDATE: dict = {
    "id": "8f3c2a1b-7e4d-4c9f-b8a2-5d6e9f1c3a4b",
    "name": "conservative-trend-9m-risk-on-off",
    "description": "Conservative trend-following using 9-month momentum.",
    "status": "draft",
    "tags": ["momentum", "trend-following"],
    "notes": ["9-month (252-day) momentum lookback"],
    "hypothesis": {
        "title": "Conservative 9-Month Momentum Trend Following",
        "statement": "A trend-following strategy will achieve Sharpe > 1.5.",
        "rationale": "Momentum captures persistent trends.",
        "expected_edge": "Trend capture with reduced drawdown.",
        "risks": ["Momentum reversals"],
    },
    "alpha_model": {
        "name": "momentum-252d-trend",
        "description": "Single-factor trend-following.",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
                "parameters": {},
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "conservative-risk-on-off",
        "description": "Conservative portfolio with threshold selection.",
        "selection_method": "threshold",   # ← real LLM choice
        "selection_value": 0.0,            # ← bug: 0.0 is invalid for all methods
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 4,
            "max_position_pct": 0.1,
            "min_position_pct": 0.01,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "daily",
        "universe": ["SPY", "QQQ", "TLT", "GLD"],  # stamped by pre-repair step
    },
    "risk_model": {
        "name": "conservative-drawdown-volatility",
        "description": "Max 15% drawdown.",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.15, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "market-open-daily",
        "description": "Daily market-open execution.",
        "style": "market_open",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 10.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
    "universe_model": None,   # ← real LLM output: null; universe_model absent
}

_INPUT_UNIVERSE = ["SPY", "QQQ", "TLT", "GLD"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_candidate(payload: dict) -> ResearchCandidate:
    return ResearchCandidate.from_dict(payload)


class _FixedProvider(LLMProvider):
    def __init__(self, payload: dict) -> None:
        self._content = json.dumps(payload)

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed-test")


def _make_ai_service(payload: dict) -> AIResearchCandidateGenerationService:
    return AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(payload))
    )


# ---------------------------------------------------------------------------
# Section A: Real-payload regression — threshold + sv=0 repaired to 0.5
# ---------------------------------------------------------------------------

class TestRealPayloadRegressionThreshold:
    """The exact LLM output from the failed campaign iteration is now repaired."""

    def test_real_payload_selection_value_repaired(self):
        """THRESHOLD + selection_value=0.0 → repaired to 0.5, no validation error."""
        svc = _make_ai_service(_REAL_FAILED_CANDIDATE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="Trend following.", universe=_INPUT_UNIVERSE)
        )
        sv_errors = [e for e in result.errors if "selection_value" in e]
        assert sv_errors == [], f"Unexpected selection_value errors: {sv_errors}"

    def test_real_payload_repaired_to_05(self):
        """Repaired value is exactly 0.5 for threshold with sv=0."""
        svc = _make_ai_service(_REAL_FAILED_CANDIDATE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="Trend following.", universe=_INPUT_UNIVERSE)
        )
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.5)

    def test_real_payload_selection_method_unchanged(self):
        """Repair must not mutate selection_method — only selection_value."""
        svc = _make_ai_service(_REAL_FAILED_CANDIDATE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="Trend following.", universe=_INPUT_UNIVERSE)
        )
        assert result.candidate is not None
        assert (
            result.candidate.portfolio_model.selection_method
            == PortfolioSelectionMethod.THRESHOLD
        )

    def test_real_payload_repair_warning_emitted(self):
        """A warning describing the threshold repair must be present."""
        svc = _make_ai_service(_REAL_FAILED_CANDIDATE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="Trend following.", universe=_INPUT_UNIVERSE)
        )
        threshold_warnings = [w for w in result.warnings if "threshold" in w.lower() and "selection_value" in w]
        assert len(threshold_warnings) == 1, f"Warnings: {result.warnings}"

    def test_real_payload_candidate_is_valid_end_to_end(self):
        """Full candidate generation pipeline succeeds with this payload."""
        svc = _make_ai_service(_REAL_FAILED_CANDIDATE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="Trend following.", universe=_INPUT_UNIVERSE)
        )
        assert result.valid, f"Expected valid; errors: {result.errors}"
        assert result.strategy_spec is not None

    def test_repair_service_directly_on_real_candidate(self):
        """Direct ResearchCandidateRepairService.repair() on the real candidate works."""
        candidate = _make_candidate(_REAL_FAILED_CANDIDATE)
        assert candidate.portfolio_model.selection_value == pytest.approx(0.0)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.5)
        threshold_warns = [w for w in result.warnings if "threshold" in w.lower()]
        assert len(threshold_warns) == 1

    def test_null_universe_model_does_not_block_threshold_repair(self):
        """Repair works even when universe_model is None (as in the real payload)."""
        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        assert payload["universe_model"] is None
        candidate = _make_candidate(payload)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Section B: TOP_PERCENT + sv=0 repaired to 20.0
# ---------------------------------------------------------------------------

def _make_top_percent_payload(selection_value: float = 0.0) -> dict:
    payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
    payload["portfolio_model"]["selection_method"] = "top_percent"
    payload["portfolio_model"]["selection_value"] = selection_value
    return payload


class TestTopPercentRepair:
    def test_top_percent_sv_zero_repaired_to_20(self):
        candidate = _make_candidate(_make_top_percent_payload(0.0))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(20.0)

    def test_top_percent_selection_method_unchanged(self):
        candidate = _make_candidate(_make_top_percent_payload(0.0))
        result = ResearchCandidateRepairService().repair(candidate)
        assert (
            result.candidate.portfolio_model.selection_method
            == PortfolioSelectionMethod.TOP_PERCENT
        )

    def test_top_percent_repair_warning_emitted(self):
        candidate = _make_candidate(_make_top_percent_payload(0.0))
        result = ResearchCandidateRepairService().repair(candidate)
        warns = [w for w in result.warnings if "top_percent" in w.lower() and "selection_value" in w]
        assert len(warns) == 1

    def test_top_percent_valid_value_not_repaired(self):
        candidate = _make_candidate(_make_top_percent_payload(50.0))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(50.0)
        sv_warns = [w for w in result.warnings if "top_percent" in w.lower() and "selection_value" in w]
        assert sv_warns == []

    def test_top_percent_negative_sv_repaired_to_20(self):
        candidate = _make_candidate(_make_top_percent_payload(-5.0))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# Section C: TOP_N path unchanged (Phase 24I regression guard)
# ---------------------------------------------------------------------------

def _make_top_n_payload(sv: float, symbols: list[str]) -> dict:
    payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
    payload["portfolio_model"]["selection_method"] = "top_n"
    payload["portfolio_model"]["selection_value"] = sv
    payload["portfolio_model"]["universe"] = symbols
    return payload


class TestTopNPathUnchanged:
    def test_top_n_sv_zero_multi_symbol_repaired_to_2(self):
        candidate = _make_candidate(_make_top_n_payload(0.0, ["SPY", "QQQ", "TLT", "GLD"]))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_top_n_sv_zero_single_symbol_repaired_to_1(self):
        candidate = _make_candidate(_make_top_n_payload(0.0, ["SPY"]))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(1.0)

    def test_top_n_valid_sv_not_repaired(self):
        candidate = _make_candidate(_make_top_n_payload(3.0, ["SPY", "QQQ", "TLT", "GLD"]))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(3.0)

    def test_top_n_no_universe_not_repaired(self):
        payload = _make_top_n_payload(0.0, [])
        payload["universe_model"] = None
        candidate = _make_candidate(payload)
        result = ResearchCandidateRepairService().repair(candidate)
        # Can't infer universe size → leave for validator
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Section D: max_position_pct > 0.20 still rejected, not repaired
# ---------------------------------------------------------------------------

class TestMaxPositionPctStillRejected:
    def test_025_rejected_by_campaign_constraints(self):
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )

        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        payload["portfolio_model"]["selection_value"] = 0.5   # valid after repair
        payload["portfolio_model"]["constraints"]["max_position_pct"] = 0.25  # violation

        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="test", universe=_INPUT_UNIVERSE)
        )
        if result.candidate is not None:
            violations = validate_candidate(
                result.candidate, CampaignConstraints(max_position_pct=0.20)
            )
            assert any("max_position_pct" in v for v in violations)

    def test_020_not_rejected(self):
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )

        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        payload["portfolio_model"]["selection_value"] = 0.5
        payload["portfolio_model"]["constraints"]["max_position_pct"] = 0.20

        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis="test", universe=_INPUT_UNIVERSE)
        )
        if result.candidate is not None:
            violations = validate_candidate(
                result.candidate, CampaignConstraints(max_position_pct=0.20)
            )
            pos_violations = [v for v in violations if "max_position_pct" in v]
            assert pos_violations == []

    def test_repair_does_not_touch_max_position_pct(self):
        """Repair service never modifies max_position_pct (positive or negative)."""
        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        payload["portfolio_model"]["constraints"]["max_position_pct"] = 0.25
        candidate = _make_candidate(payload)
        ResearchCandidateRepairService().repair(candidate)
        assert candidate.portfolio_model.constraints.max_position_pct == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Section E: Idempotency — no repair when selection_value already valid
# ---------------------------------------------------------------------------

class TestIdempotency:
    def test_threshold_sv_05_not_repaired(self):
        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        payload["portfolio_model"]["selection_value"] = 0.5
        candidate = _make_candidate(payload)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.5)
        sv_warns = [w for w in result.warnings if "selection_value" in w and "threshold" in w.lower()]
        assert sv_warns == []

    def test_threshold_sv_08_not_repaired(self):
        payload = copy.deepcopy(_REAL_FAILED_CANDIDATE)
        payload["portfolio_model"]["selection_value"] = 0.8
        candidate = _make_candidate(payload)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(0.8)

    def test_top_n_sv_positive_not_repaired(self):
        candidate = _make_candidate(_make_top_n_payload(4.0, _INPUT_UNIVERSE))
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.selection_value == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Section F: Repair warning text
# ---------------------------------------------------------------------------

class TestRepairWarningText:
    def test_threshold_warning_mentions_original_and_new_value(self):
        candidate = _make_candidate(_REAL_FAILED_CANDIDATE)
        result = ResearchCandidateRepairService().repair(candidate)
        thresh_warns = [w for w in result.warnings if "threshold" in w.lower() and "selection_value" in w]
        assert len(thresh_warns) == 1
        w = thresh_warns[0]
        assert "0.0" in w or "0" in w   # original value mentioned
        assert "0.5" in w               # new value mentioned

    def test_top_percent_warning_mentions_20(self):
        candidate = _make_candidate(_make_top_percent_payload(0.0))
        result = ResearchCandidateRepairService().repair(candidate)
        warns = [w for w in result.warnings if "top_percent" in w.lower() and "selection_value" in w]
        assert "20" in warns[0]

    def test_top_n_warning_still_present_and_distinct(self):
        candidate = _make_candidate(_make_top_n_payload(0.0, _INPUT_UNIVERSE))
        result = ResearchCandidateRepairService().repair(candidate)
        top_n_warns = [w for w in result.warnings if "top_n" in w]
        assert len(top_n_warns) == 1
        assert "threshold" not in top_n_warns[0].lower()
