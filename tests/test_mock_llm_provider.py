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
from src.research_candidate.model import ResearchCandidate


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


@pytest.fixture
def rc_request(builder) -> LLMRequest:
    return builder.build_research_candidate_generation_request(
        StrategyGenerationInput(hypothesis="momentum predicts returns")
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


# ---------------------------------------------------------------------------
# research_candidate_generation
# ---------------------------------------------------------------------------


def test_rc_complete_returns_llm_response(provider, rc_request):
    assert isinstance(provider.complete(rc_request), LLMResponse)


def test_rc_response_content_is_valid_json(provider, rc_request):
    resp = provider.complete(rc_request)
    assert isinstance(json.loads(resp.content), dict)


def test_rc_response_content_parses_as_research_candidate(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    assert isinstance(candidate, ResearchCandidate)
    assert candidate.name == "mock-momentum-rsi-atr-v1"


def test_rc_response_has_three_factors(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    assert len(candidate.alpha_model.factors) == 3


def test_rc_response_execution_frequency_is_daily(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    assert candidate.execution_model.frequency.value == "daily"


def test_rc_response_no_margin_no_shorting(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    assert candidate.risk_model.allow_margin is False
    assert candidate.risk_model.allow_shorting is False


def test_rc_response_model(provider, rc_request):
    assert provider.complete(rc_request).model == "mock-llm"


def test_rc_response_metadata_prompt_type(provider, rc_request):
    resp = provider.complete(rc_request)
    assert resp.metadata["prompt_type"] == "research_candidate_generation"


def test_rc_response_metadata_deterministic_flag(provider, rc_request):
    assert provider.complete(rc_request).metadata["deterministic"] is True


def test_rc_response_is_deterministic(provider, rc_request):
    r1 = provider.complete(rc_request)
    r2 = provider.complete(rc_request)
    assert r1.content == r2.content


def test_rc_usage_total_equals_sum(provider, rc_request):
    resp = provider.complete(rc_request)
    assert resp.usage["total_chars"] == resp.usage["input_chars"] + resp.usage["output_chars"]


# ---------------------------------------------------------------------------
# End-to-end: LLMTaskService + AIResearchCandidateGenerationService
# ---------------------------------------------------------------------------


def test_task_service_generate_research_candidate_with_mock():
    from src.llm.task_service import LLMTaskService
    from src.llm.contracts import StrategyGenerationInput

    provider = MockLLMProvider()
    svc = LLMTaskService(provider=provider)
    inp = StrategyGenerationInput(hypothesis="momentum predicts returns", universe=["SPY"])
    candidate = svc.generate_research_candidate(inp)
    assert isinstance(candidate, ResearchCandidate)
    assert candidate.name == "mock-momentum-rsi-atr-v1"


def test_ai_research_candidate_service_succeeds_with_mock():
    from src.llm.task_service import LLMTaskService
    from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
    from src.llm.contracts import StrategyGenerationInput

    provider = MockLLMProvider()
    task_svc = LLMTaskService(provider=provider)
    svc = AIResearchCandidateGenerationService(task_service=task_svc)
    inp = StrategyGenerationInput(hypothesis="momentum predicts returns", universe=["SPY"])
    result = svc.generate_research_candidate(inp)
    assert result.valid, result.errors
    assert result.candidate is not None
    assert result.candidate.name == "mock-momentum-rsi-atr-v1"


def test_ai_research_candidate_service_produces_strategy_spec_with_mock():
    from src.llm.task_service import LLMTaskService
    from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
    from src.llm.contracts import StrategyGenerationInput

    provider = MockLLMProvider()
    task_svc = LLMTaskService(provider=provider)
    svc = AIResearchCandidateGenerationService(task_service=task_svc)
    inp = StrategyGenerationInput(hypothesis="momentum predicts returns", universe=["SPY"])
    result = svc.generate_research_candidate(inp)
    assert result.strategy_spec is not None


# ---------------------------------------------------------------------------
# Phase 18C: Multi-factor mock candidate — factor content and validation
# ---------------------------------------------------------------------------


def test_rc_mock_has_momentum_factor(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    types = [f.factor_type.value for f in candidate.alpha_model.factors]
    assert "momentum" in types


def test_rc_mock_has_rsi_factor(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    types = [f.factor_type.value for f in candidate.alpha_model.factors]
    assert "rsi" in types


def test_rc_mock_has_atr_factor(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    types = [f.factor_type.value for f in candidate.alpha_model.factors]
    assert "atr" in types


def test_rc_mock_weights_sum_to_1(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    total = sum(abs(f.weight) for f in candidate.alpha_model.factors)
    assert abs(total - 1.0) < 0.01


def test_rc_mock_candidate_validates_successfully(provider, rc_request):
    from src.alpha.model import AlphaModelValidator

    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    result = AlphaModelValidator().validate(candidate.alpha_model)
    assert result.valid, result.errors


def test_rc_mock_candidate_compiles_to_strategy_spec(provider, rc_request):
    from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter

    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
    assert spec is not None


def test_rc_mock_candidate_has_multiple_factor_families(provider, rc_request):
    from src.alpha.families import factor_family

    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    families = {factor_family(f.factor_type) for f in candidate.alpha_model.factors}
    families.discard(None)
    assert len(families) >= 2


def test_rc_mock_rsi_factor_has_overbought_parameter(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    rsi_factors = [f for f in candidate.alpha_model.factors if f.factor_type.value == "rsi"]
    assert rsi_factors
    assert "overbought" in rsi_factors[0].parameters


def test_rc_mock_rsi_factor_has_oversold_parameter(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    rsi_factors = [f for f in candidate.alpha_model.factors if f.factor_type.value == "rsi"]
    assert rsi_factors
    assert "oversold" in rsi_factors[0].parameters


def test_rc_mock_atr_factor_has_multiplier_parameter(provider, rc_request):
    resp = provider.complete(rc_request)
    candidate = ResearchCandidate.from_dict(json.loads(resp.content))
    atr_factors = [f for f in candidate.alpha_model.factors if f.factor_type.value == "atr"]
    assert atr_factors
    assert "multiplier" in atr_factors[0].parameters
