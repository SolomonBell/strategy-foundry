"""Tests for src/llm/ai_strategy_service.py.

AIStrategyGenerationService orchestrates LLMTaskService → StrategyCandidateValidator.
Raw LLM output must always pass through the validator before a StrategySpec is exposed.

Test doubles:
  _FixedProvider       — returns a fixed JSON string for any request
  _SpyValidator        — records validate() calls, delegates to the real validator

Two pre-built JSON fixtures:
  _VALID_SPEC_JSON     — complete candidate that passes StrategyCandidateValidator
  _WARNINGS_SPEC_JSON  — complete candidate that passes but carries warnings
                         (no signals, no stop_loss_pct)
"""

from __future__ import annotations

import json

from src.core.models import StrategySpec
from src.llm.ai_strategy_service import (
    AIStrategyGenerationResult,
    AIStrategyGenerationService,
)
from src.llm.contracts import StrategyGenerationInput, StrategyGenerationOutput
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.strategy_candidate_validator import (
    StrategyCandidateValidationResult,
    StrategyCandidateValidator,
)
from src.llm.task_service import LLMTaskService


# ---------------------------------------------------------------------------
# JSON fixtures
# ---------------------------------------------------------------------------

_VALID_SPEC_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "momentum-v1",
        "description": "A momentum strategy based on 12-month returns.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight, max 5% per position.",
        "max_position_pct": 0.05,
        "stop_loss_pct": -0.10,
        "signals": [{"name": "momentum", "description": "12-month return", "lookback": 252}],
        "benchmark": "SPY",
    },
    "assumptions": ["daily data available"],
    "risks": ["regime change may affect results"],
})

_WARNINGS_SPEC_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "no-signals-v1",
        "description": "A strategy with no signals and no stop loss.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy on the open.",
        "exit_rules": "Sell at end of month.",
        "position_sizing": "100% cash.",
        "max_position_pct": 0.10,
        # No stop_loss_pct, no signals → StrategyCandidateValidator adds warnings
    },
    "assumptions": [],
    "risks": [],
})


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _FixedProvider(LLMProvider):
    """Returns a pre-set content string regardless of the request."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


class _SpyValidator(StrategyCandidateValidator):
    """Records every validate() call; delegates to the real implementation."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[StrategyGenerationOutput] = []

    def validate(
        self, candidate: StrategyGenerationOutput
    ) -> StrategyCandidateValidationResult:
        self.calls.append(candidate)
        return super().validate(candidate)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_service(
    validator: StrategyCandidateValidator | None = None,
) -> AIStrategyGenerationService:
    """Service wired to a provider that always returns a valid spec."""
    provider = _FixedProvider(_VALID_SPEC_JSON)
    task_service = LLMTaskService(provider=provider)
    return AIStrategyGenerationService(task_service=task_service, validator=validator)


def _warnings_service() -> AIStrategyGenerationService:
    """Service wired to a provider that returns a valid-but-warned spec."""
    provider = _FixedProvider(_WARNINGS_SPEC_JSON)
    task_service = LLMTaskService(provider=provider)
    return AIStrategyGenerationService(task_service=task_service)


def _mock_service(
    validator: StrategyCandidateValidator | None = None,
) -> AIStrategyGenerationService:
    """Service wired to MockLLMProvider (returns incomplete candidate → invalid)."""
    provider = MockLLMProvider()
    task_service = LLMTaskService(provider=provider)
    return AIStrategyGenerationService(task_service=task_service, validator=validator)


def _simple_input() -> StrategyGenerationInput:
    return StrategyGenerationInput(hypothesis="momentum predicts returns")


# ---------------------------------------------------------------------------
# AIStrategyGenerationResult — construction
# ---------------------------------------------------------------------------


def test_result_stores_llm_output():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.llm_output, StrategyGenerationOutput)


def test_result_stores_validation_result():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.validation_result, StrategyCandidateValidationResult)


def test_result_errors_default_empty_on_valid():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.errors == []


def test_result_warnings_is_list():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# AIStrategyGenerationResult — valid property
# ---------------------------------------------------------------------------


def test_valid_property_true_when_valid():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.valid is True


def test_valid_property_false_when_invalid():
    result = _mock_service().generate_strategy(_simple_input())
    assert result.valid is False


def test_valid_property_matches_validation_result():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.valid == result.validation_result.valid


# ---------------------------------------------------------------------------
# AIStrategyGenerationResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_expected_keys():
    result = _valid_service().generate_strategy(_simple_input())
    d = result.to_dict()
    for key in ("llm_output", "validation_result", "strategy_spec", "errors", "warnings"):
        assert key in d, f"Missing key: {key}"


def test_to_dict_llm_output_is_dict():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.to_dict()["llm_output"], dict)


def test_to_dict_validation_result_is_dict():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.to_dict()["validation_result"], dict)


def test_to_dict_strategy_spec_is_dict_when_valid():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.to_dict()["strategy_spec"], dict)


def test_to_dict_strategy_spec_is_none_when_invalid():
    result = _mock_service().generate_strategy(_simple_input())
    assert result.to_dict()["strategy_spec"] is None


def test_to_dict_errors_is_list():
    result = _mock_service().generate_strategy(_simple_input())
    assert isinstance(result.to_dict()["errors"], list)


# ---------------------------------------------------------------------------
# AIStrategyGenerationResult — from_dict round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_valid():
    original = _valid_service().generate_strategy(_simple_input())
    restored = AIStrategyGenerationResult.from_dict(original.to_dict())
    assert restored.valid is True
    assert restored.strategy_spec is not None
    assert restored.errors == []


def test_from_dict_round_trip_invalid():
    original = _mock_service().generate_strategy(_simple_input())
    restored = AIStrategyGenerationResult.from_dict(original.to_dict())
    assert restored.valid is False
    assert restored.strategy_spec is None
    assert len(restored.errors) > 0


def test_from_dict_round_trip_preserves_llm_output_name():
    original = _valid_service().generate_strategy(_simple_input())
    restored = AIStrategyGenerationResult.from_dict(original.to_dict())
    assert (
        restored.llm_output.strategy_spec_candidate["name"]
        == original.llm_output.strategy_spec_candidate["name"]
    )


def test_from_dict_round_trip_preserves_warnings():
    original = _warnings_service().generate_strategy(_simple_input())
    assert original.warnings, "fixture should produce warnings"
    restored = AIStrategyGenerationResult.from_dict(original.to_dict())
    assert restored.warnings == original.warnings


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — construction
# ---------------------------------------------------------------------------


def test_service_can_be_constructed():
    svc = _valid_service()
    assert svc is not None


def test_service_creates_default_validator_when_none():
    svc = _valid_service(validator=None)
    result = svc.generate_strategy(_simple_input())
    assert isinstance(result.validation_result, StrategyCandidateValidationResult)


def test_service_uses_injected_validator():
    spy = _SpyValidator()
    svc = _valid_service(validator=spy)
    svc.generate_strategy(_simple_input())
    assert len(spy.calls) == 1


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — valid candidate path
# ---------------------------------------------------------------------------


def test_valid_candidate_result_has_strategy_spec():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.strategy_spec, StrategySpec)


def test_valid_candidate_strategy_spec_name_matches():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.strategy_spec.name == "momentum-v1"


def test_valid_candidate_strategy_spec_universe_matches():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.strategy_spec.universe == ["SPY"]


def test_valid_candidate_result_no_errors():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.errors == []


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — invalid candidate path (MockLLMProvider)
# ---------------------------------------------------------------------------


def test_invalid_candidate_strategy_spec_is_none():
    result = _mock_service().generate_strategy(_simple_input())
    assert result.strategy_spec is None


def test_invalid_candidate_has_errors():
    result = _mock_service().generate_strategy(_simple_input())
    assert len(result.errors) > 0


def test_invalid_candidate_errors_are_strings():
    result = _mock_service().generate_strategy(_simple_input())
    assert all(isinstance(e, str) for e in result.errors)


def test_invalid_candidate_llm_output_is_still_accessible():
    result = _mock_service().generate_strategy(_simple_input())
    assert isinstance(result.llm_output, StrategyGenerationOutput)
    assert isinstance(result.llm_output.strategy_spec_candidate, dict)


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — validator always called
# ---------------------------------------------------------------------------


def test_validator_called_exactly_once_per_generate():
    spy = _SpyValidator()
    svc = _valid_service(validator=spy)
    svc.generate_strategy(_simple_input())
    assert len(spy.calls) == 1


def test_validator_receives_llm_output():
    spy = _SpyValidator()
    svc = _valid_service(validator=spy)
    svc.generate_strategy(_simple_input())
    assert isinstance(spy.calls[0], StrategyGenerationOutput)


def test_raw_candidate_always_validated_even_when_plausible():
    spy = _SpyValidator()
    svc = _valid_service(validator=spy)
    result = svc.generate_strategy(_simple_input())
    # The spec was valid, but the validator was still called
    assert result.valid is True
    assert len(spy.calls) == 1


def test_validation_result_embedded_in_result():
    result = _valid_service().generate_strategy(_simple_input())
    assert isinstance(result.validation_result, StrategyCandidateValidationResult)
    assert result.validation_result.valid is True


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — warnings preserved
# ---------------------------------------------------------------------------


def test_warnings_preserved_when_valid_but_warned():
    result = _warnings_service().generate_strategy(_simple_input())
    assert result.valid is True
    assert len(result.warnings) > 0


def test_warnings_match_validation_result():
    result = _warnings_service().generate_strategy(_simple_input())
    assert result.warnings == result.validation_result.warnings


def test_no_warnings_when_complete_spec():
    result = _valid_service().generate_strategy(_simple_input())
    assert result.warnings == []


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — determinism
# ---------------------------------------------------------------------------


def test_deterministic_valid_candidate():
    svc = _valid_service()
    inp = _simple_input()
    r1 = svc.generate_strategy(inp)
    r2 = svc.generate_strategy(inp)
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors
    assert r1.warnings == r2.warnings
    assert r1.strategy_spec.name == r2.strategy_spec.name


def test_deterministic_invalid_candidate():
    svc = _mock_service()
    inp = _simple_input()
    r1 = svc.generate_strategy(inp)
    r2 = svc.generate_strategy(inp)
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors


# ---------------------------------------------------------------------------
# AIStrategyGenerationService — provider agnosticism
# ---------------------------------------------------------------------------


def test_works_with_mock_provider():
    svc = _mock_service()
    result = svc.generate_strategy(_simple_input())
    assert isinstance(result, AIStrategyGenerationResult)


def test_works_with_fixed_provider():
    svc = _valid_service()
    result = svc.generate_strategy(_simple_input())
    assert isinstance(result, AIStrategyGenerationResult)


def test_works_with_different_hypotheses():
    svc = _valid_service()
    r1 = svc.generate_strategy(StrategyGenerationInput(hypothesis="momentum"))
    r2 = svc.generate_strategy(StrategyGenerationInput(hypothesis="value"))
    assert r1.valid is True
    assert r2.valid is True
