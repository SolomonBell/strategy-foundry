"""Tests for src/llm/mock_provider.py — MockLLMProvider."""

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
from src.llm.provider import LLMMessage, LLMProvider, LLMRequest, LLMResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def provider() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def builder() -> LLMPromptBuilder:
    return LLMPromptBuilder()


@pytest.fixture
def hypothesis_request(builder) -> LLMRequest:
    return builder.build_hypothesis_request(
        HypothesisPromptInput(research_context="momentum research")
    )


@pytest.fixture
def strategy_request(builder) -> LLMRequest:
    return builder.build_strategy_generation_request(
        StrategyGenerationInput(hypothesis="momentum predicts returns")
    )


@pytest.fixture
def critique_request(builder) -> LLMRequest:
    return builder.build_result_critique_request(
        ResultCritiqueInput(
            strategy_spec={"name": "sma-v1"},
            backtest_summary={"cagr_pct": 5.0},
            scoring_summary={"score": 55.0, "passed": True},
            analysis_summary={"overall_assessment": "neutral"},
        )
    )


# ---------------------------------------------------------------------------
# Interface compliance
# ---------------------------------------------------------------------------


def test_mock_provider_is_llm_provider():
    assert issubclass(MockLLMProvider, LLMProvider)


def test_mock_provider_can_be_instantiated():
    assert MockLLMProvider() is not None


# ---------------------------------------------------------------------------
# hypothesis_generation
# ---------------------------------------------------------------------------


def test_hypothesis_complete_returns_llm_response(provider, hypothesis_request):
    assert isinstance(provider.complete(hypothesis_request), LLMResponse)


def test_hypothesis_response_content_is_valid_json(provider, hypothesis_request):
    resp = provider.complete(hypothesis_request)
    assert isinstance(json.loads(resp.content), dict)


def test_hypothesis_response_content_matches_contract(provider, hypothesis_request):
    resp = provider.complete(hypothesis_request)
    output = HypothesisPromptOutput.from_dict(json.loads(resp.content))
    assert isinstance(output.hypothesis, str) and output.hypothesis
    assert isinstance(output.rationale, str) and output.rationale
    assert isinstance(output.expected_edge, str) and output.expected_edge
    assert isinstance(output.risks, list)


def test_hypothesis_response_model(provider, hypothesis_request):
    assert provider.complete(hypothesis_request).model == "mock-llm"


def test_hypothesis_response_metadata_provider(provider, hypothesis_request):
    assert provider.complete(hypothesis_request).metadata["provider"] == "mock"


def test_hypothesis_response_metadata_prompt_type(provider, hypothesis_request):
    resp = provider.complete(hypothesis_request)
    assert resp.metadata["prompt_type"] == "hypothesis_generation"


def test_hypothesis_response_metadata_deterministic_flag(provider, hypothesis_request):
    assert provider.complete(hypothesis_request).metadata["deterministic"] is True


def test_hypothesis_response_is_deterministic(provider, hypothesis_request):
    r1 = provider.complete(hypothesis_request)
    r2 = provider.complete(hypothesis_request)
    assert r1.content == r2.content


def test_hypothesis_usage_has_input_chars(provider, hypothesis_request):
    assert "input_chars" in provider.complete(hypothesis_request).usage


def test_hypothesis_usage_has_output_chars(provider, hypothesis_request):
    assert "output_chars" in provider.complete(hypothesis_request).usage


def test_hypothesis_usage_total_equals_sum(provider, hypothesis_request):
    resp = provider.complete(hypothesis_request)
    assert resp.usage["total_chars"] == resp.usage["input_chars"] + resp.usage["output_chars"]


def test_hypothesis_usage_input_chars_matches_messages(provider, hypothesis_request):
    resp = provider.complete(hypothesis_request)
    expected = sum(len(m.content) for m in hypothesis_request.messages)
    assert resp.usage["input_chars"] == expected


def test_hypothesis_usage_is_deterministic(provider, hypothesis_request):
    r1 = provider.complete(hypothesis_request)
    r2 = provider.complete(hypothesis_request)
    assert r1.usage == r2.usage


# ---------------------------------------------------------------------------
# strategy_generation
# ---------------------------------------------------------------------------


def test_strategy_complete_returns_llm_response(provider, strategy_request):
    assert isinstance(provider.complete(strategy_request), LLMResponse)


def test_strategy_response_content_is_valid_json(provider, strategy_request):
    assert isinstance(json.loads(provider.complete(strategy_request).content), dict)


def test_strategy_response_content_matches_contract(provider, strategy_request):
    resp = provider.complete(strategy_request)
    output = StrategyGenerationOutput.from_dict(json.loads(resp.content))
    assert isinstance(output.strategy_spec_candidate, dict)
    assert output.strategy_spec_candidate  # non-empty
    assert isinstance(output.assumptions, list)
    assert isinstance(output.risks, list)


def test_strategy_response_model(provider, strategy_request):
    assert provider.complete(strategy_request).model == "mock-llm"


def test_strategy_response_metadata_provider(provider, strategy_request):
    assert provider.complete(strategy_request).metadata["provider"] == "mock"


def test_strategy_response_metadata_prompt_type(provider, strategy_request):
    assert provider.complete(strategy_request).metadata["prompt_type"] == "strategy_generation"


def test_strategy_response_metadata_deterministic_flag(provider, strategy_request):
    assert provider.complete(strategy_request).metadata["deterministic"] is True


def test_strategy_response_is_deterministic(provider, strategy_request):
    r1 = provider.complete(strategy_request)
    r2 = provider.complete(strategy_request)
    assert r1.content == r2.content


def test_strategy_usage_total_equals_sum(provider, strategy_request):
    resp = provider.complete(strategy_request)
    assert resp.usage["total_chars"] == resp.usage["input_chars"] + resp.usage["output_chars"]


# ---------------------------------------------------------------------------
# result_critique
# ---------------------------------------------------------------------------


def test_critique_complete_returns_llm_response(provider, critique_request):
    assert isinstance(provider.complete(critique_request), LLMResponse)


def test_critique_response_content_is_valid_json(provider, critique_request):
    assert isinstance(json.loads(provider.complete(critique_request).content), dict)


def test_critique_response_content_matches_contract(provider, critique_request):
    resp = provider.complete(critique_request)
    output = ResultCritiqueOutput.from_dict(json.loads(resp.content))
    assert isinstance(output.critique, str) and output.critique
    assert isinstance(output.failure_modes, list)
    assert isinstance(output.suggested_research_directions, list)


def test_critique_response_model(provider, critique_request):
    assert provider.complete(critique_request).model == "mock-llm"


def test_critique_response_metadata_provider(provider, critique_request):
    assert provider.complete(critique_request).metadata["provider"] == "mock"


def test_critique_response_metadata_prompt_type(provider, critique_request):
    assert provider.complete(critique_request).metadata["prompt_type"] == "result_critique"


def test_critique_response_metadata_deterministic_flag(provider, critique_request):
    assert provider.complete(critique_request).metadata["deterministic"] is True


def test_critique_response_is_deterministic(provider, critique_request):
    r1 = provider.complete(critique_request)
    r2 = provider.complete(critique_request)
    assert r1.content == r2.content


def test_critique_usage_total_equals_sum(provider, critique_request):
    resp = provider.complete(critique_request)
    assert resp.usage["total_chars"] == resp.usage["input_chars"] + resp.usage["output_chars"]


# ---------------------------------------------------------------------------
# Validation — messages
# ---------------------------------------------------------------------------


def test_empty_messages_raises(provider):
    req = LLMRequest(messages=[], metadata={"prompt_type": "hypothesis_generation"})
    with pytest.raises(ValueError, match="message"):
        provider.complete(req)


def test_invalid_role_raises(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="invalid_role", content="hello")],
        metadata={"prompt_type": "hypothesis_generation"},
    )
    with pytest.raises(ValueError, match="role"):
        provider.complete(req)


def test_invalid_role_error_names_the_bad_role(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="super_user", content="x")],
        metadata={"prompt_type": "hypothesis_generation"},
    )
    with pytest.raises(ValueError, match="super_user"):
        provider.complete(req)


def test_system_role_is_valid(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="system", content="x")],
        metadata={"prompt_type": "hypothesis_generation"},
    )
    assert isinstance(provider.complete(req), LLMResponse)


def test_user_role_is_valid(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="x")],
        metadata={"prompt_type": "hypothesis_generation"},
    )
    assert isinstance(provider.complete(req), LLMResponse)


def test_assistant_role_is_valid(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="assistant", content="x")],
        metadata={"prompt_type": "hypothesis_generation"},
    )
    assert isinstance(provider.complete(req), LLMResponse)


# ---------------------------------------------------------------------------
# Validation — prompt_type
# ---------------------------------------------------------------------------


def test_missing_prompt_type_raises(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="hello")],
        metadata={},
    )
    with pytest.raises(ValueError, match="prompt_type"):
        provider.complete(req)


def test_unknown_prompt_type_raises(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="hello")],
        metadata={"prompt_type": "not_a_real_type"},
    )
    with pytest.raises(ValueError, match="not_a_real_type"):
        provider.complete(req)


def test_unknown_prompt_type_error_lists_supported(provider):
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="hello")],
        metadata={"prompt_type": "bad_type"},
    )
    with pytest.raises(ValueError) as exc_info:
        provider.complete(req)
    msg = str(exc_info.value)
    assert "hypothesis_generation" in msg or "strategy_generation" in msg


# ---------------------------------------------------------------------------
# No network behavior
# ---------------------------------------------------------------------------


def test_no_network_call(provider, hypothesis_request):
    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        resp = provider.complete(hypothesis_request)
        assert isinstance(resp, LLMResponse)
    finally:
        socket.socket = original_socket
