"""Tests for src/llm/task_service.py — LLMTaskService."""

from __future__ import annotations

import json
import socket

import pytest

from src.llm.contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    ResultCritiqueInput,
    ResultCritiqueOutput,
    StrategyGenerationInput,
    StrategyGenerationOutput,
)
from src.llm.mock_provider import MockLLMProvider
from src.llm.prompt_builder import LLMPromptBuilder
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _SpyProvider(LLMProvider):
    """Records received requests and delegates to a backing provider."""

    def __init__(self, backing: LLMProvider) -> None:
        self._backing = backing
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        return self._backing.complete(request)


class _FixedProvider(LLMProvider):
    """Returns a fixed content string regardless of the request."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


class _MarkerBuilder(LLMPromptBuilder):
    """Adds a 'marker' key to every hypothesis request's metadata."""

    def build_hypothesis_request(self, inp: HypothesisPromptInput) -> LLMRequest:
        req = super().build_hypothesis_request(inp)
        req.metadata["marker"] = "injected-builder"
        return req


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_provider() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def service(mock_provider: MockLLMProvider) -> LLMTaskService:
    return LLMTaskService(provider=mock_provider)


@pytest.fixture
def hypothesis_input() -> HypothesisPromptInput:
    return HypothesisPromptInput(research_context="momentum research")


@pytest.fixture
def strategy_input() -> StrategyGenerationInput:
    return StrategyGenerationInput(hypothesis="momentum predicts returns")


@pytest.fixture
def critique_input() -> ResultCritiqueInput:
    return ResultCritiqueInput(
        strategy_spec={"name": "sma-v1"},
        backtest_summary={"cagr_pct": 5.0},
        scoring_summary={"score": 55.0, "passed": True},
        analysis_summary={"overall_assessment": "neutral"},
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_service_can_be_constructed(mock_provider):
    assert LLMTaskService(provider=mock_provider) is not None


def test_service_uses_default_builder_when_none_injected(mock_provider, hypothesis_input):
    service = LLMTaskService(provider=mock_provider)
    assert isinstance(service.generate_hypothesis(hypothesis_input), HypothesisPromptOutput)


def test_service_accepts_injected_builder(mock_provider, hypothesis_input):
    service = LLMTaskService(provider=mock_provider, prompt_builder=LLMPromptBuilder())
    assert isinstance(service.generate_hypothesis(hypothesis_input), HypothesisPromptOutput)


# ---------------------------------------------------------------------------
# generate_hypothesis
# ---------------------------------------------------------------------------


def test_generate_hypothesis_returns_correct_type(service, hypothesis_input):
    assert isinstance(service.generate_hypothesis(hypothesis_input), HypothesisPromptOutput)


def test_generate_hypothesis_hypothesis_is_non_empty_string(service, hypothesis_input):
    result = service.generate_hypothesis(hypothesis_input)
    assert isinstance(result.hypothesis, str) and result.hypothesis


def test_generate_hypothesis_rationale_is_non_empty_string(service, hypothesis_input):
    result = service.generate_hypothesis(hypothesis_input)
    assert isinstance(result.rationale, str) and result.rationale


def test_generate_hypothesis_expected_edge_is_non_empty_string(service, hypothesis_input):
    result = service.generate_hypothesis(hypothesis_input)
    assert isinstance(result.expected_edge, str) and result.expected_edge


def test_generate_hypothesis_risks_is_list(service, hypothesis_input):
    assert isinstance(service.generate_hypothesis(hypothesis_input).risks, list)


def test_generate_hypothesis_is_deterministic(service, hypothesis_input):
    r1 = service.generate_hypothesis(hypothesis_input)
    r2 = service.generate_hypothesis(hypothesis_input)
    assert r1.hypothesis == r2.hypothesis
    assert r1.rationale == r2.rationale
    assert r1.expected_edge == r2.expected_edge


def test_generate_hypothesis_provider_receives_request(mock_provider, hypothesis_input):
    spy = _SpyProvider(mock_provider)
    LLMTaskService(provider=spy).generate_hypothesis(hypothesis_input)
    assert len(spy.calls) == 1
    assert spy.calls[0].metadata["prompt_type"] == "hypothesis_generation"


# ---------------------------------------------------------------------------
# generate_strategy
# ---------------------------------------------------------------------------


def test_generate_strategy_returns_correct_type(service, strategy_input):
    assert isinstance(service.generate_strategy(strategy_input), StrategyGenerationOutput)


def test_generate_strategy_candidate_is_non_empty_dict(service, strategy_input):
    result = service.generate_strategy(strategy_input)
    assert isinstance(result.strategy_spec_candidate, dict)
    assert result.strategy_spec_candidate


def test_generate_strategy_assumptions_is_list(service, strategy_input):
    assert isinstance(service.generate_strategy(strategy_input).assumptions, list)


def test_generate_strategy_risks_is_list(service, strategy_input):
    assert isinstance(service.generate_strategy(strategy_input).risks, list)


def test_generate_strategy_is_deterministic(service, strategy_input):
    r1 = service.generate_strategy(strategy_input)
    r2 = service.generate_strategy(strategy_input)
    assert r1.strategy_spec_candidate == r2.strategy_spec_candidate


def test_generate_strategy_provider_receives_request(mock_provider, strategy_input):
    spy = _SpyProvider(mock_provider)
    LLMTaskService(provider=spy).generate_strategy(strategy_input)
    assert len(spy.calls) == 1
    assert spy.calls[0].metadata["prompt_type"] == "strategy_generation"


# ---------------------------------------------------------------------------
# critique_results
# ---------------------------------------------------------------------------


def test_critique_results_returns_correct_type(service, critique_input):
    assert isinstance(service.critique_results(critique_input), ResultCritiqueOutput)


def test_critique_results_critique_is_non_empty_string(service, critique_input):
    result = service.critique_results(critique_input)
    assert isinstance(result.critique, str) and result.critique


def test_critique_results_failure_modes_is_list(service, critique_input):
    assert isinstance(service.critique_results(critique_input).failure_modes, list)


def test_critique_results_directions_is_list(service, critique_input):
    result = service.critique_results(critique_input)
    assert isinstance(result.suggested_research_directions, list)


def test_critique_results_is_deterministic(service, critique_input):
    r1 = service.critique_results(critique_input)
    r2 = service.critique_results(critique_input)
    assert r1.critique == r2.critique


def test_critique_results_provider_receives_request(mock_provider, critique_input):
    spy = _SpyProvider(mock_provider)
    LLMTaskService(provider=spy).critique_results(critique_input)
    assert len(spy.calls) == 1
    assert spy.calls[0].metadata["prompt_type"] == "result_critique"


# ---------------------------------------------------------------------------
# Builder injection
# ---------------------------------------------------------------------------


def test_injected_builder_is_used_for_hypothesis(mock_provider, hypothesis_input):
    spy = _SpyProvider(mock_provider)
    LLMTaskService(provider=spy, prompt_builder=_MarkerBuilder()).generate_hypothesis(
        hypothesis_input
    )
    assert spy.calls[0].metadata.get("marker") == "injected-builder"


# ---------------------------------------------------------------------------
# Error handling — invalid JSON
# ---------------------------------------------------------------------------


def test_invalid_json_hypothesis_raises_value_error(hypothesis_input):
    svc = LLMTaskService(provider=_FixedProvider("not json at all"))
    with pytest.raises(ValueError, match="invalid JSON"):
        svc.generate_hypothesis(hypothesis_input)


def test_invalid_json_strategy_raises_value_error(strategy_input):
    svc = LLMTaskService(provider=_FixedProvider("{broken"))
    with pytest.raises(ValueError, match="invalid JSON"):
        svc.generate_strategy(strategy_input)


def test_invalid_json_critique_raises_value_error(critique_input):
    svc = LLMTaskService(provider=_FixedProvider("{broken"))
    with pytest.raises(ValueError, match="invalid JSON"):
        svc.critique_results(critique_input)


def test_json_array_raises_value_error(hypothesis_input):
    svc = LLMTaskService(provider=_FixedProvider("[]"))
    with pytest.raises(ValueError):
        svc.generate_hypothesis(hypothesis_input)


def test_invalid_json_error_mentions_context(hypothesis_input):
    svc = LLMTaskService(provider=_FixedProvider("not json"))
    with pytest.raises(ValueError, match="hypothesis_generation"):
        svc.generate_hypothesis(hypothesis_input)


# ---------------------------------------------------------------------------
# Error handling — missing required fields
# ---------------------------------------------------------------------------


def test_missing_fields_hypothesis_raises_value_error(hypothesis_input):
    svc = LLMTaskService(provider=_FixedProvider("{}"))
    with pytest.raises(ValueError):
        svc.generate_hypothesis(hypothesis_input)


def test_missing_fields_strategy_raises_value_error(strategy_input):
    svc = LLMTaskService(provider=_FixedProvider("{}"))
    with pytest.raises(ValueError):
        svc.generate_strategy(strategy_input)


def test_missing_fields_critique_raises_value_error(critique_input):
    svc = LLMTaskService(provider=_FixedProvider("{}"))
    with pytest.raises(ValueError):
        svc.critique_results(critique_input)


def test_missing_fields_error_mentions_context(hypothesis_input):
    svc = LLMTaskService(provider=_FixedProvider("{}"))
    with pytest.raises(ValueError, match="hypothesis_generation"):
        svc.generate_hypothesis(hypothesis_input)


# ---------------------------------------------------------------------------
# _parse_json — raw JSON
# ---------------------------------------------------------------------------


def test_parse_json_raw_object():
    data = LLMTaskService._parse_json('{"key": "value"}', "ctx")
    assert data == {"key": "value"}


def test_parse_json_leading_whitespace():
    data = LLMTaskService._parse_json('   {"key": "value"}', "ctx")
    assert data["key"] == "value"


def test_parse_json_trailing_whitespace():
    data = LLMTaskService._parse_json('{"key": "value"}   \n', "ctx")
    assert data["key"] == "value"


def test_parse_json_surrounding_whitespace():
    data = LLMTaskService._parse_json('\n  {"key": "value"}  \n', "ctx")
    assert data["key"] == "value"


def test_parse_json_multiline_raw():
    raw = '{\n  "key": "value"\n}'
    data = LLMTaskService._parse_json(raw, "ctx")
    assert data["key"] == "value"


# ---------------------------------------------------------------------------
# _parse_json — fenced ```json ... ```
# ---------------------------------------------------------------------------


def test_parse_json_fenced_json_tag():
    fenced = '```json\n{"key": "value"}\n```'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


def test_parse_json_fenced_json_tag_with_outer_whitespace():
    fenced = '  ```json\n{"key": "value"}\n```  '
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


def test_parse_json_fenced_json_multiline():
    fenced = '```json\n{\n  "key": "value",\n  "num": 42\n}\n```'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"
    assert data["num"] == 42


def test_parse_json_fenced_json_inner_whitespace_preserved():
    fenced = '```json\n  {"key": "value"}  \n```'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


# ---------------------------------------------------------------------------
# _parse_json — unfenced ``` ... ``` (no language tag)
# ---------------------------------------------------------------------------


def test_parse_json_fenced_no_lang_tag():
    fenced = '```\n{"key": "value"}\n```'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


def test_parse_json_fenced_no_lang_multiline():
    fenced = '```\n{\n  "key": "value"\n}\n```'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


def test_parse_json_fenced_no_lang_with_outer_whitespace():
    fenced = '\n```\n{"key": "value"}\n```\n'
    data = LLMTaskService._parse_json(fenced, "ctx")
    assert data["key"] == "value"


# ---------------------------------------------------------------------------
# _parse_json — malformed content: error includes snippet and context
# ---------------------------------------------------------------------------


def test_parse_json_malformed_raises_value_error():
    with pytest.raises(ValueError):
        LLMTaskService._parse_json("not json at all", "ctx")


def test_parse_json_malformed_error_contains_context():
    with pytest.raises(ValueError, match="my_context"):
        LLMTaskService._parse_json("not json", "my_context")


def test_parse_json_malformed_error_contains_invalid_json_phrase():
    with pytest.raises(ValueError, match="invalid JSON"):
        LLMTaskService._parse_json("not json", "ctx")


def test_parse_json_malformed_error_contains_content_snippet():
    bad = "totally broken content here"
    with pytest.raises(ValueError) as exc_info:
        LLMTaskService._parse_json(bad, "ctx")
    assert "totally broken" in str(exc_info.value)


def test_parse_json_malformed_snippet_truncated_at_300_chars():
    long_bad = "x" * 500
    with pytest.raises(ValueError) as exc_info:
        LLMTaskService._parse_json(long_bad, "ctx")
    msg = str(exc_info.value)
    assert "x" * 301 not in msg
    assert "x" in msg


def test_parse_json_malformed_chains_json_decode_error():
    with pytest.raises(ValueError) as exc_info:
        LLMTaskService._parse_json("{bad json}", "ctx")
    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_parse_json_fenced_malformed_content_raises():
    fenced = '```json\nnot valid json\n```'
    with pytest.raises(ValueError, match="invalid JSON"):
        LLMTaskService._parse_json(fenced, "ctx")


# ---------------------------------------------------------------------------
# No network behavior
# ---------------------------------------------------------------------------


def test_no_network_call(service, hypothesis_input):
    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        result = service.generate_hypothesis(hypothesis_input)
        assert isinstance(result, HypothesisPromptOutput)
    finally:
        socket.socket = original_socket
