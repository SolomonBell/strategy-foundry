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
from src.strategy.executability_validator import (
    ExecutabilityValidationResult,
    StrategyExecutabilityValidator,
)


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


# ---------------------------------------------------------------------------
# Phase 10H fixtures — executability retry
#
# _VALID_SPEC_JSON uses signal name "momentum" (no integer suffix) which passes
# StrategyCandidateValidator (structural) but fails StrategyExecutabilityValidator
# (no supported pattern match).  This makes it the natural "non-executable"
# fixture for retry tests.
#
# _EXECUTABLE_SMA_JSON uses sma_50 + sma_200 — structurally valid AND executable
# (golden-cross crossover).  Used as the successful retry response.
#
# _MIXED_SIGNALS_JSON uses momentum_252 + sma_200 — structurally valid but fails
# executability with the "Mixed SMA and return/momentum signals" error.
# ---------------------------------------------------------------------------

_EXECUTABLE_SMA_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "sma-crossover-v1",
        "description": "SMA 50/200 golden cross strategy.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when the 50-day SMA crosses above the 200-day SMA.",
        "exit_rules": "Sell when the 50-day SMA crosses below the 200-day SMA.",
        "position_sizing": "Full position, 100%.",
        "max_position_pct": 1.0,
        "stop_loss_pct": None,
        "signals": [
            {"name": "sma_50", "description": "50-day SMA", "lookback": 50},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": ["SPY data available"],
    "risks": ["whipsaw in ranging markets"],
})

_MIXED_SIGNALS_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "mixed-signals-v1",
        "description": "Mixed family strategy.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": (
            "Enter long when the 252-day return is positive "
            "and price is above sma_200."
        ),
        "exit_rules": (
            "Exit when the 252-day return is non-positive "
            "or price is below sma_200."
        ),
        "position_sizing": "Full position, 100%.",
        "max_position_pct": 1.0,
        "stop_loss_pct": None,
        "signals": [
            {"name": "momentum_252", "description": "252-day momentum", "lookback": 252},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": [],
    "risks": [],
})


# ---------------------------------------------------------------------------
# Phase 10H test doubles
# ---------------------------------------------------------------------------


class _SequenceProvider(LLMProvider):
    """Returns responses from a fixed list; the last entry repeats."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._call_count = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return LLMResponse(content=self._responses[idx], model="sequence")

    @property
    def call_count(self) -> int:
        return self._call_count


class _RequestCapturingProvider(LLMProvider):
    """Records every LLMRequest and returns responses from a fixed sequence."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._call_count = 0
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return LLMResponse(content=self._responses[idx], model="capturing")


class _SpyExecutabilityValidator(StrategyExecutabilityValidator):
    """Delegates to the real validator and records each call."""

    def __init__(self) -> None:
        self.calls: list[StrategySpec] = []

    def validate(self, spec: StrategySpec) -> ExecutabilityValidationResult:
        self.calls.append(spec)
        return super().validate(spec)


# ---------------------------------------------------------------------------
# Phase 10H helpers
# ---------------------------------------------------------------------------


def _exec_service(
    provider: LLMProvider,
    executability_validator: StrategyExecutabilityValidator | None = None,
    max_executability_retries: int = 1,
) -> AIStrategyGenerationService:
    task_service = LLMTaskService(provider=provider)
    return AIStrategyGenerationService(
        task_service=task_service,
        executability_validator=executability_validator,
        max_executability_retries=max_executability_retries,
    )


# ---------------------------------------------------------------------------
# Phase 10H — no executability validator: existing behaviour preserved
# ---------------------------------------------------------------------------


def test_10h_no_exec_validator_valid_spec_passes():
    svc = _exec_service(_FixedProvider(_VALID_SPEC_JSON), executability_validator=None)
    result = svc.generate_strategy(_simple_input())
    assert result.valid is True
    assert result.strategy_spec is not None


def test_10h_no_exec_validator_structural_fail_invalid():
    svc = _exec_service(MockLLMProvider(), executability_validator=None)
    result = svc.generate_strategy(_simple_input())
    assert result.valid is False


# ---------------------------------------------------------------------------
# Phase 10H — exec validator + executable spec: no retry
# ---------------------------------------------------------------------------


def test_10h_exec_validator_executable_spec_is_valid():
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(_FixedProvider(_EXECUTABLE_SMA_JSON), executability_validator=spy_ev)
    result = svc.generate_strategy(_simple_input())
    assert result.valid is True
    assert result.strategy_spec is not None


def test_10h_exec_validator_executable_spec_no_errors():
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(_FixedProvider(_EXECUTABLE_SMA_JSON), executability_validator=spy_ev)
    result = svc.generate_strategy(_simple_input())
    assert result.errors == []


def test_10h_exec_validator_called_once_for_executable_spec():
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(_FixedProvider(_EXECUTABLE_SMA_JSON), executability_validator=spy_ev)
    svc.generate_strategy(_simple_input())
    assert len(spy_ev.calls) == 1


# ---------------------------------------------------------------------------
# Phase 10H — structural failure: exec validator never called, no retry
# ---------------------------------------------------------------------------


def test_10h_structural_failure_exec_validator_not_called():
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(MockLLMProvider(), executability_validator=spy_ev)
    result = svc.generate_strategy(_simple_input())
    assert result.valid is False
    assert len(spy_ev.calls) == 0


def test_10h_structural_failure_returns_structural_errors():
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(MockLLMProvider(), executability_validator=spy_ev)
    result = svc.generate_strategy(_simple_input())
    assert len(result.errors) > 0


# ---------------------------------------------------------------------------
# Phase 10H — non-executable spec triggers retry
# ---------------------------------------------------------------------------


def test_10h_non_executable_triggers_retry_two_llm_calls():
    # _VALID_SPEC_JSON signal name "momentum" fails executability; retry returns
    # _EXECUTABLE_SMA_JSON which is executable.
    provider = _SequenceProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(provider, executability_validator=spy_ev)
    svc.generate_strategy(_simple_input())
    assert provider.call_count == 2


def test_10h_non_executable_exec_validator_called_twice():
    provider = _SequenceProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(provider, executability_validator=spy_ev)
    svc.generate_strategy(_simple_input())
    # Called once for initial attempt, once for retry
    assert len(spy_ev.calls) == 2


# ---------------------------------------------------------------------------
# Phase 10H — retry receives executability error feedback in constraints
# ---------------------------------------------------------------------------


def test_10h_retry_constraints_contain_feedback_key():
    provider = _RequestCapturingProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    svc.generate_strategy(_simple_input())
    assert len(provider.requests) == 2
    retry_user_content = provider.requests[1].messages[-1].content
    retry_data = json.loads(retry_user_content)
    assert "executability_retry_feedback" in retry_data.get("constraints", {})


def test_10h_retry_feedback_mentions_rejection():
    provider = _RequestCapturingProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    svc.generate_strategy(_simple_input())
    retry_user_content = provider.requests[1].messages[-1].content
    retry_data = json.loads(retry_user_content)
    feedback = retry_data["constraints"]["executability_retry_feedback"]
    assert "rejected" in feedback.lower()


def test_10h_retry_feedback_contains_executability_error():
    provider = _RequestCapturingProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    svc.generate_strategy(_simple_input())
    retry_user_content = provider.requests[1].messages[-1].content
    retry_data = json.loads(retry_user_content)
    feedback = retry_data["constraints"]["executability_retry_feedback"]
    # _VALID_SPEC_JSON has signal "momentum" which fails executability
    assert "momentum" in feedback


# ---------------------------------------------------------------------------
# Phase 10H — retry success
# ---------------------------------------------------------------------------


def test_10h_retry_success_result_is_valid():
    provider = _SequenceProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert result.valid is True
    assert result.errors == []


def test_10h_retry_success_strategy_spec_from_retry_output():
    provider = _SequenceProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    # _EXECUTABLE_SMA_JSON names the spec "sma-crossover-v1"
    assert result.strategy_spec is not None
    assert result.strategy_spec.name == "sma-crossover-v1"


# ---------------------------------------------------------------------------
# Phase 10H — retry structural failure
# ---------------------------------------------------------------------------


def test_10h_retry_structural_failure_result_is_invalid():
    invalid_json = json.dumps({"strategy_spec_candidate": {}, "assumptions": [], "risks": []})
    provider = _SequenceProvider([_VALID_SPEC_JSON, invalid_json])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert result.valid is False
    assert result.strategy_spec is None


def test_10h_retry_structural_failure_errors_prefixed():
    invalid_json = json.dumps({"strategy_spec_candidate": {}, "assumptions": [], "risks": []})
    provider = _SequenceProvider([_VALID_SPEC_JSON, invalid_json])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert any("Initial candidate:" in e for e in result.errors)
    assert any("Retry candidate:" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Phase 10H — retry executability failure (both remain non-executable)
# ---------------------------------------------------------------------------


def test_10h_retry_exec_failure_result_is_invalid():
    # Both attempts return _VALID_SPEC_JSON (non-executable)
    provider = _SequenceProvider([_VALID_SPEC_JSON, _VALID_SPEC_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert result.valid is False
    assert result.strategy_spec is None


def test_10h_retry_exec_failure_errors_from_both_attempts():
    provider = _SequenceProvider([_VALID_SPEC_JSON, _VALID_SPEC_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert any("Initial candidate:" in e for e in result.errors)
    assert any("Retry candidate:" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Phase 10H — max_executability_retries respected
# ---------------------------------------------------------------------------


def test_10h_max_retries_zero_no_retry():
    provider = _SequenceProvider([_VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(
        provider,
        executability_validator=StrategyExecutabilityValidator(),
        max_executability_retries=0,
    )
    result = svc.generate_strategy(_simple_input())
    assert result.valid is False
    assert provider.call_count == 1  # no retry


def test_10h_max_retries_zero_errors_are_exec_errors():
    provider = _SequenceProvider([_VALID_SPEC_JSON])
    svc = _exec_service(
        provider,
        executability_validator=StrategyExecutabilityValidator(),
        max_executability_retries=0,
    )
    result = svc.generate_strategy(_simple_input())
    assert len(result.errors) > 0
    # Errors come directly from executability validator, no "Initial candidate:" prefix
    assert all("Initial candidate:" not in e for e in result.errors)


def test_10h_max_retries_one_only_one_retry_attempted():
    # Three responses available; with max_retries=1 only two calls should occur
    provider = _SequenceProvider([_VALID_SPEC_JSON, _VALID_SPEC_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(
        provider,
        executability_validator=StrategyExecutabilityValidator(),
        max_executability_retries=1,
    )
    svc.generate_strategy(_simple_input())
    assert provider.call_count == 2  # initial + exactly one retry


# ---------------------------------------------------------------------------
# Phase 10H — mixed-family candidate triggers retry
# ---------------------------------------------------------------------------


def test_10h_mixed_family_candidate_triggers_retry():
    provider = _SequenceProvider([_MIXED_SIGNALS_JSON, _EXECUTABLE_SMA_JSON])
    spy_ev = _SpyExecutabilityValidator()
    svc = _exec_service(provider, executability_validator=spy_ev)
    svc.generate_strategy(_simple_input())
    assert provider.call_count == 2


def test_10h_mixed_family_error_in_retry_feedback():
    provider = _RequestCapturingProvider([_MIXED_SIGNALS_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    svc.generate_strategy(_simple_input())
    retry_user_content = provider.requests[1].messages[-1].content
    retry_data = json.loads(retry_user_content)
    feedback = retry_data["constraints"]["executability_retry_feedback"]
    assert "mixed" in feedback.lower() or "Mixed" in feedback


def test_10h_mixed_family_retry_success_valid():
    provider = _SequenceProvider([_MIXED_SIGNALS_JSON, _EXECUTABLE_SMA_JSON])
    svc = _exec_service(provider, executability_validator=StrategyExecutabilityValidator())
    result = svc.generate_strategy(_simple_input())
    assert result.valid is True
    assert result.strategy_spec is not None


# ---------------------------------------------------------------------------
# Phase 10H — executability warnings merged into valid result
# ---------------------------------------------------------------------------


def test_10h_exec_warnings_present_in_valid_result():
    # _EXECUTABLE_SMA_JSON has no stop_loss_pct → no exec warnings; build a
    # spec with stop_loss_pct to get a warning from the executability validator.
    sma_with_stop = json.dumps({
        "strategy_spec_candidate": {
            "hypothesis_id": "hyp-abc-123",
            "name": "sma-with-stop-v1",
            "description": "SMA crossover with stop loss.",
            "universe": ["SPY"],
            "in_sample_start": "2015-01-05",
            "in_sample_end": "2020-12-31",
            "out_of_sample_start": "2021-01-01",
            "out_of_sample_end": "2023-12-31",
            "entry_rules": "Buy when the 50-day SMA crosses above the 200-day SMA.",
            "exit_rules": "Sell when the 50-day SMA crosses below the 200-day SMA.",
            "position_sizing": "Full position, 100%.",
            "max_position_pct": 1.0,
            "stop_loss_pct": -0.10,
            "signals": [
                {"name": "sma_50", "description": "50-day SMA", "lookback": 50},
                {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
            ],
            "benchmark": "SPY",
            "rebalance_frequency": "event-driven",
        },
        "assumptions": [],
        "risks": [],
    })
    svc = _exec_service(
        _FixedProvider(sma_with_stop),
        executability_validator=StrategyExecutabilityValidator(),
    )
    result = svc.generate_strategy(_simple_input())
    assert result.valid is True
    assert any("stop" in w.lower() or "Stop" in w for w in result.warnings)
