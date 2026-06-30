"""Tests for Phase 13D: AIResearchCandidateGenerationService and
AIResearchCandidateGenerationResult.

All tests use _FixedProvider — a fake LLMProvider that returns canned JSON
without any network call.  No real Claude/Anthropic calls are made.

Coverage:
  - Result dataclass: valid property, to_dict, from_dict, mutable defaults.
  - Service: happy-path for MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE.
  - Service: malformed JSON → structured errors.
  - Service: invalid candidate (empty name) → structured errors with candidate set.
  - Service: unsupported alpha factor (VOLATILITY) → structured errors with candidate set.
  - Service: multiple alpha factors → structured errors.
  - Warnings: validator warnings preserved on success and on adapter failure.
  - Prompt: all model sections, all v1 constraints present in system prompt.
  - Task service: generate_research_candidate parses ResearchCandidate correctly.
  - Injection: adapter and validator injection are used.
  - Determinism: fixed provider yields consistent candidate fields.
  - Package-level imports from src.llm.
"""

from __future__ import annotations

import json

import pytest

from src.llm.ai_research_candidate_service import (
    AIResearchCandidateGenerationResult,
    AIResearchCandidateGenerationService,
)
from src.llm.contracts import StrategyGenerationInput
from src.llm.prompt_builder import LLMPromptBuilder
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.research_candidate.adapter import (
    ResearchCandidateToStrategySpecAdapter,
)
from src.research_candidate.model import (
    ResearchCandidate,
    ResearchCandidateValidator,
)


# ---------------------------------------------------------------------------
# Fake provider
# ---------------------------------------------------------------------------


class _FixedProvider(LLMProvider):
    """Returns the same canned content for every call — no network."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="test-model")


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_service(
    content: str,
    adapter: ResearchCandidateToStrategySpecAdapter | None = None,
    validator: ResearchCandidateValidator | None = None,
) -> AIResearchCandidateGenerationService:
    task_service = LLMTaskService(provider=_FixedProvider(content))
    return AIResearchCandidateGenerationService(
        task_service=task_service,
        adapter=adapter,
        validator=validator,
    )


def _make_input(**overrides) -> StrategyGenerationInput:
    defaults: dict = {
        "hypothesis": "Momentum in SPY persists over 252-bar lookback windows.",
        "universe": ["SPY"],
        "constraints": {},
        "hypothesis_id": "hyp-test-001",
    }
    defaults.update(overrides)
    return StrategyGenerationInput(**defaults)


# ---------------------------------------------------------------------------
# Canned JSON fixtures
# ---------------------------------------------------------------------------

_BASE_RC: dict = {
    "id": "ai-gen-momentum-001",
    "name": "momentum-252-v1",
    "description": "12-month price momentum strategy",
    "status": "draft",
    "tags": ["momentum"],
    "notes": ["AI generated"],
    "hypothesis": {
        "title": "Price Momentum",
        "statement": "High past-12-month return securities continue to outperform",
        "rationale": "Jegadeesh and Titman (1993) and subsequent replications",
        "expected_edge": "Systematic momentum premium of ~1% per month",
        "risks": ["Crowding risk", "Mean reversion after large drawdowns"],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single 12-month momentum factor",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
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
        "description": "Top 20 assets by score, equal weight",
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
        "description": "20% max drawdown, no shorting or margin",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-close",
        "description": "Daily market close execution",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
}

_MOMENTUM_RC_JSON: str = json.dumps(_BASE_RC)

_RETURN_LOOKBACK_RC_JSON: str = json.dumps({
    **_BASE_RC,
    "name": "return-lookback-252-v1",
    "alpha_model": {
        **_BASE_RC["alpha_model"],
        "factors": [
            {
                "name": "252d-return",
                "factor_type": "return_lookback",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
            }
        ],
    },
})

_SMA_DISTANCE_RC_JSON: str = json.dumps({
    **_BASE_RC,
    "name": "sma-distance-50-v1",
    "alpha_model": {
        **_BASE_RC["alpha_model"],
        "factors": [
            {
                "name": "sma-50-distance",
                "factor_type": "sma_distance",
                "lookback": 50,
                "weight": 1.0,
                "direction": "positive",
            }
        ],
    },
})

_INVALID_NAME_RC_JSON: str = json.dumps({**_BASE_RC, "name": ""})

_VOLATILITY_RC_JSON: str = json.dumps({
    **_BASE_RC,
    "alpha_model": {
        **_BASE_RC["alpha_model"],
        "factors": [
            {
                "name": "volatility-21d",
                "factor_type": "volatility",
                "lookback": 21,
                "weight": 1.0,
                "direction": "negative",
            }
        ],
    },
})

_MULTIPLE_FACTORS_RC_JSON: str = json.dumps({
    **_BASE_RC,
    "alpha_model": {
        **_BASE_RC["alpha_model"],
        "factors": [
            {
                "name": "mom-252",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 0.5,
                "direction": "positive",
            },
            {
                "name": "mom-126",
                "factor_type": "momentum",
                "lookback": 126,
                "weight": 0.5,
                "direction": "positive",
            },
        ],
    },
})

_MALFORMED_JSON: str = "this is definitely not json {"


# ---------------------------------------------------------------------------
# AIResearchCandidateGenerationResult — valid property
# ---------------------------------------------------------------------------


def test_result_valid_when_no_errors():
    r = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    assert r.valid is True


def test_result_invalid_when_errors_present():
    r = AIResearchCandidateGenerationResult(
        candidate=None, strategy_spec=None, errors=["something went wrong"]
    )
    assert r.valid is False


# ---------------------------------------------------------------------------
# AIResearchCandidateGenerationResult — to_dict
# ---------------------------------------------------------------------------


def test_result_to_dict_candidate_none_when_not_set():
    r = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    assert r.to_dict()["candidate"] is None


def test_result_to_dict_strategy_spec_none_when_not_set():
    r = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    assert r.to_dict()["strategy_spec"] is None


def test_result_to_dict_includes_errors():
    r = AIResearchCandidateGenerationResult(
        candidate=None, strategy_spec=None, errors=["err1"]
    )
    assert r.to_dict()["errors"] == ["err1"]


def test_result_to_dict_includes_warnings():
    r = AIResearchCandidateGenerationResult(
        candidate=None, strategy_spec=None, warnings=["w1"]
    )
    assert r.to_dict()["warnings"] == ["w1"]


# ---------------------------------------------------------------------------
# AIResearchCandidateGenerationResult — from_dict
# ---------------------------------------------------------------------------


def test_result_from_dict_strategy_spec_always_none():
    data = {"candidate": None, "strategy_spec": None, "errors": [], "warnings": []}
    r = AIResearchCandidateGenerationResult.from_dict(data)
    assert r.strategy_spec is None


def test_result_from_dict_restores_errors():
    data = {"candidate": None, "strategy_spec": None, "errors": ["e1"], "warnings": []}
    r = AIResearchCandidateGenerationResult.from_dict(data)
    assert r.errors == ["e1"]


def test_result_from_dict_restores_warnings():
    data = {"candidate": None, "strategy_spec": None, "errors": [], "warnings": ["w1"]}
    r = AIResearchCandidateGenerationResult.from_dict(data)
    assert r.warnings == ["w1"]


def test_result_from_dict_restores_candidate():
    result = _make_service(_MOMENTUM_RC_JSON).generate_research_candidate(_make_input())
    assert result.valid
    round_trip = AIResearchCandidateGenerationResult.from_dict(result.to_dict())
    assert round_trip.candidate is not None
    assert round_trip.candidate.name == result.candidate.name


def test_result_from_dict_candidate_none_when_absent():
    data = {"candidate": None, "strategy_spec": None, "errors": [], "warnings": []}
    r = AIResearchCandidateGenerationResult.from_dict(data)
    assert r.candidate is None


# ---------------------------------------------------------------------------
# AIResearchCandidateGenerationResult — mutable defaults
# ---------------------------------------------------------------------------


def test_result_errors_default_not_shared():
    r1 = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    r2 = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    r1.errors.append("e")
    assert r2.errors == []


def test_result_warnings_default_not_shared():
    r1 = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    r2 = AIResearchCandidateGenerationResult(candidate=None, strategy_spec=None)
    r1.warnings.append("w")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# Service — happy-path conversions
# ---------------------------------------------------------------------------


def test_momentum_candidate_returns_valid_result():
    result = _make_service(_MOMENTUM_RC_JSON).generate_research_candidate(_make_input())
    assert result.valid is True


def test_momentum_result_has_strategy_spec():
    result = _make_service(_MOMENTUM_RC_JSON).generate_research_candidate(_make_input())
    assert result.strategy_spec is not None


def test_momentum_result_has_candidate():
    result = _make_service(_MOMENTUM_RC_JSON).generate_research_candidate(_make_input())
    assert result.candidate is not None
    assert result.candidate.name == "momentum-252-v1"


def test_return_lookback_returns_valid_result():
    result = _make_service(_RETURN_LOOKBACK_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.valid is True


def test_return_lookback_result_has_strategy_spec():
    result = _make_service(_RETURN_LOOKBACK_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.strategy_spec is not None


def test_sma_distance_returns_valid_result():
    result = _make_service(_SMA_DISTANCE_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.valid is True


def test_sma_distance_result_has_strategy_spec():
    result = _make_service(_SMA_DISTANCE_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.strategy_spec is not None


# ---------------------------------------------------------------------------
# Service — malformed JSON
# ---------------------------------------------------------------------------


def test_malformed_json_returns_invalid_result():
    result = _make_service(_MALFORMED_JSON).generate_research_candidate(_make_input())
    assert result.valid is False


def test_malformed_json_result_has_no_candidate():
    result = _make_service(_MALFORMED_JSON).generate_research_candidate(_make_input())
    assert result.candidate is None


def test_malformed_json_result_has_errors():
    result = _make_service(_MALFORMED_JSON).generate_research_candidate(_make_input())
    assert len(result.errors) > 0


# ---------------------------------------------------------------------------
# Service — invalid candidate (empty name)
# ---------------------------------------------------------------------------


def test_invalid_candidate_name_returns_invalid_result():
    result = _make_service(_INVALID_NAME_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.valid is False


def test_invalid_candidate_result_has_candidate_set():
    result = _make_service(_INVALID_NAME_RC_JSON).generate_research_candidate(
        _make_input()
    )
    # Candidate is set (parsed successfully) even though validation fails.
    assert result.candidate is not None


def test_invalid_candidate_result_has_errors():
    result = _make_service(_INVALID_NAME_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert len(result.errors) > 0


def test_invalid_candidate_no_strategy_spec():
    result = _make_service(_INVALID_NAME_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.strategy_spec is None


# ---------------------------------------------------------------------------
# Service — unsupported alpha factor (VOLATILITY)
# ---------------------------------------------------------------------------


def test_unsupported_factor_returns_invalid_result():
    result = _make_service(_VOLATILITY_RC_JSON).generate_research_candidate(_make_input())
    assert result.valid is False


def test_unsupported_factor_result_has_candidate():
    result = _make_service(_VOLATILITY_RC_JSON).generate_research_candidate(_make_input())
    assert result.candidate is not None


def test_unsupported_factor_result_has_errors():
    result = _make_service(_VOLATILITY_RC_JSON).generate_research_candidate(_make_input())
    assert len(result.errors) > 0


def test_unsupported_factor_no_strategy_spec():
    result = _make_service(_VOLATILITY_RC_JSON).generate_research_candidate(_make_input())
    assert result.strategy_spec is None


# ---------------------------------------------------------------------------
# Service — multiple alpha factors (Phase 18A: multi-factor is now supported)
# ---------------------------------------------------------------------------


def test_multiple_factors_returns_valid_result():
    result = _make_service(_MULTIPLE_FACTORS_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.valid is True


def test_multiple_factors_result_has_candidate():
    result = _make_service(_MULTIPLE_FACTORS_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.candidate is not None


def test_multiple_factors_result_has_strategy_spec():
    result = _make_service(_MULTIPLE_FACTORS_RC_JSON).generate_research_candidate(
        _make_input()
    )
    assert result.strategy_spec is not None


# ---------------------------------------------------------------------------
# Service — warnings preserved
# ---------------------------------------------------------------------------


def test_draft_warning_preserved_on_valid_result():
    # All fixtures use status="draft" which triggers a DRAFT warning.
    result = _make_service(_MOMENTUM_RC_JSON).generate_research_candidate(_make_input())
    assert result.valid is True
    assert any("DRAFT" in w for w in result.warnings)


def test_warnings_preserved_when_adapter_fails():
    # VOLATILITY candidate: validation passes with warnings, adapter raises.
    result = _make_service(_VOLATILITY_RC_JSON).generate_research_candidate(_make_input())
    assert result.valid is False
    # Validator warnings (e.g. non-executable type, DRAFT) are still included.
    assert len(result.warnings) > 0


# ---------------------------------------------------------------------------
# Prompt — all model sections present
# ---------------------------------------------------------------------------


def _system_prompt() -> str:
    builder = LLMPromptBuilder()
    request = builder.build_research_candidate_generation_request(_make_input())
    return request.messages[0].content


def test_prompt_includes_hypothesis_section():
    assert "hypothesis" in _system_prompt().lower()


def test_prompt_includes_alpha_model_section():
    assert "alpha_model" in _system_prompt()


def test_prompt_includes_portfolio_model_section():
    assert "portfolio_model" in _system_prompt()


def test_prompt_includes_risk_model_section():
    assert "risk_model" in _system_prompt()


def test_prompt_includes_execution_model_section():
    assert "execution_model" in _system_prompt()


# ---------------------------------------------------------------------------
# Prompt — v1 constraints present
# ---------------------------------------------------------------------------


def test_prompt_includes_momentum_constraint():
    assert "momentum" in _system_prompt()


def test_prompt_includes_return_lookback_constraint():
    assert "return_lookback" in _system_prompt()


def test_prompt_includes_sma_distance_constraint():
    assert "sma_distance" in _system_prompt()


def test_prompt_excludes_volatility_as_unsupported():
    prompt = _system_prompt()
    assert "volatility" in prompt.lower()
    assert "not supported" in prompt.lower() or "DO NOT use" in prompt


def test_prompt_includes_daily_frequency_constraint():
    assert "daily" in _system_prompt()


def test_prompt_includes_long_only_constraint():
    assert "long_only" in _system_prompt()


def test_prompt_type_is_research_candidate_generation():
    builder = LLMPromptBuilder()
    request = builder.build_research_candidate_generation_request(_make_input())
    assert request.metadata["prompt_type"] == "research_candidate_generation"


# ---------------------------------------------------------------------------
# Task service — generate_research_candidate
# ---------------------------------------------------------------------------


def test_task_service_parses_research_candidate():
    task_service = LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON))
    candidate = task_service.generate_research_candidate(_make_input())
    assert isinstance(candidate, ResearchCandidate)


def test_task_service_candidate_name_correct():
    task_service = LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON))
    candidate = task_service.generate_research_candidate(_make_input())
    assert candidate.name == "momentum-252-v1"


def test_task_service_malformed_json_raises_value_error():
    task_service = LLMTaskService(provider=_FixedProvider(_MALFORMED_JSON))
    with pytest.raises(ValueError):
        task_service.generate_research_candidate(_make_input())


# ---------------------------------------------------------------------------
# Injection — adapter and validator
# ---------------------------------------------------------------------------


class _TrackingAdapter(ResearchCandidateToStrategySpecAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.call_count = 0

    def to_strategy_spec(self, candidate: ResearchCandidate):  # type: ignore[override]
        self.call_count += 1
        return super().to_strategy_spec(candidate)


class _TrackingValidator(ResearchCandidateValidator):
    def __init__(self) -> None:
        self.call_count = 0

    def validate(self, candidate: ResearchCandidate):  # type: ignore[override]
        self.call_count += 1
        return super().validate(candidate)


def test_injected_adapter_is_used():
    tracker = _TrackingAdapter()
    service = AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON)),
        adapter=tracker,
    )
    service.generate_research_candidate(_make_input())
    assert tracker.call_count == 1


def test_injected_validator_is_used():
    tracker = _TrackingValidator()
    service = AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON)),
        validator=tracker,
    )
    service.generate_research_candidate(_make_input())
    assert tracker.call_count == 1


def test_default_adapter_created_when_not_injected():
    service = AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON))
    )
    assert isinstance(service._adapter, ResearchCandidateToStrategySpecAdapter)


def test_default_validator_created_when_not_injected():
    service = AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(_MOMENTUM_RC_JSON))
    )
    assert isinstance(service._validator, ResearchCandidateValidator)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_candidate_name():
    service = _make_service(_MOMENTUM_RC_JSON)
    r1 = service.generate_research_candidate(_make_input())
    r2 = service.generate_research_candidate(_make_input())
    assert r1.candidate.name == r2.candidate.name


def test_deterministic_strategy_spec_entry_rules():
    service = _make_service(_MOMENTUM_RC_JSON)
    r1 = service.generate_research_candidate(_make_input())
    r2 = service.generate_research_candidate(_make_input())
    assert r1.strategy_spec.entry_rules == r2.strategy_spec.entry_rules


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_result_class():
    from src.llm import AIResearchCandidateGenerationResult  # noqa: F401

    assert AIResearchCandidateGenerationResult is not None


def test_package_exports_service_class():
    from src.llm import AIResearchCandidateGenerationService  # noqa: F401

    assert AIResearchCandidateGenerationService is not None
