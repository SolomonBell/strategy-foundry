"""Tests for src/llm/prompt_builder.py — LLMPromptBuilder."""

from __future__ import annotations

import json
import socket

import pytest

from src.llm.contracts import (
    HypothesisPromptInput,
    ResultCritiqueInput,
    StrategyGenerationInput,
)
from src.llm.prompt_builder import LLMPromptBuilder
from src.llm.provider import LLMRequest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def builder() -> LLMPromptBuilder:
    return LLMPromptBuilder()


@pytest.fixture
def hypothesis_input() -> HypothesisPromptInput:
    return HypothesisPromptInput(
        research_context="Momentum in large-cap equities",
        universe=["SPY", "QQQ"],
        constraints={"max_drawdown": 0.2},
        prior_failures=["Simple MACD crossover"],
    )


@pytest.fixture
def strategy_input() -> StrategyGenerationInput:
    return StrategyGenerationInput(
        hypothesis="12-month momentum predicts next-month returns",
        universe=["SPY"],
        constraints={"stop_loss_pct": -0.05},
    )


@pytest.fixture
def critique_input() -> ResultCritiqueInput:
    return ResultCritiqueInput(
        strategy_spec={"name": "sma-v1"},
        backtest_summary={"cagr_pct": 5.0, "sharpe_ratio": 0.4},
        scoring_summary={"score": 55.0, "passed": True},
        analysis_summary={"overall_assessment": "neutral"},
    )


# ---------------------------------------------------------------------------
# build_hypothesis_request
# ---------------------------------------------------------------------------


def test_hypothesis_request_returns_llm_request(builder, hypothesis_input):
    assert isinstance(builder.build_hypothesis_request(hypothesis_input), LLMRequest)


def test_hypothesis_request_has_two_messages(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert len(req.messages) == 2


def test_hypothesis_request_first_message_is_system(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert req.messages[0].role == "system"


def test_hypothesis_request_second_message_is_user(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert req.messages[1].role == "user"


def test_hypothesis_request_temperature_is_zero(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert req.temperature == 0.0


def test_hypothesis_request_metadata_has_prompt_type(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert "prompt_type" in req.metadata


def test_hypothesis_request_metadata_prompt_type_value(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert req.metadata["prompt_type"] == "hypothesis_generation"


def test_hypothesis_request_metadata_has_output_contract(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert "expected_output_contract" in req.metadata


def test_hypothesis_request_metadata_output_contract_value(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert req.metadata["expected_output_contract"] == "HypothesisPromptOutput"


def test_hypothesis_request_metadata_has_version(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert "version" in req.metadata


def test_hypothesis_request_system_mentions_json(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    assert "JSON" in req.messages[0].content


def test_hypothesis_request_user_message_is_valid_json(builder, hypothesis_input):
    req = builder.build_hypothesis_request(hypothesis_input)
    parsed = json.loads(req.messages[1].content)
    assert isinstance(parsed, dict)


def test_hypothesis_request_user_message_contains_research_context(
    builder, hypothesis_input
):
    req = builder.build_hypothesis_request(hypothesis_input)
    parsed = json.loads(req.messages[1].content)
    assert parsed["research_context"] == hypothesis_input.research_context


def test_hypothesis_request_is_deterministic(builder, hypothesis_input):
    req1 = builder.build_hypothesis_request(hypothesis_input)
    req2 = builder.build_hypothesis_request(hypothesis_input)
    assert req1.to_dict() == req2.to_dict()


# ---------------------------------------------------------------------------
# build_strategy_generation_request
# ---------------------------------------------------------------------------


def test_strategy_request_returns_llm_request(builder, strategy_input):
    assert isinstance(
        builder.build_strategy_generation_request(strategy_input), LLMRequest
    )


def test_strategy_request_has_two_messages(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert len(req.messages) == 2


def test_strategy_request_first_message_is_system(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert req.messages[0].role == "system"


def test_strategy_request_second_message_is_user(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert req.messages[1].role == "user"


def test_strategy_request_temperature_is_zero(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert req.temperature == 0.0


def test_strategy_request_metadata_prompt_type_value(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert req.metadata["prompt_type"] == "strategy_generation"


def test_strategy_request_metadata_output_contract_value(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert req.metadata["expected_output_contract"] == "StrategyGenerationOutput"


def test_strategy_request_metadata_has_version(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert "version" in req.metadata


def test_strategy_request_system_mentions_json(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert "JSON" in req.messages[0].content


def test_strategy_request_user_message_is_valid_json(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    assert isinstance(json.loads(req.messages[1].content), dict)


def test_strategy_request_user_message_contains_hypothesis(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    parsed = json.loads(req.messages[1].content)
    assert parsed["hypothesis"] == strategy_input.hypothesis


def test_strategy_request_is_deterministic(builder, strategy_input):
    req1 = builder.build_strategy_generation_request(strategy_input)
    req2 = builder.build_strategy_generation_request(strategy_input)
    assert req1.to_dict() == req2.to_dict()


# ---------------------------------------------------------------------------
# Strategy generation system prompt — required StrategySpec field coverage
# ---------------------------------------------------------------------------


@pytest.fixture
def strategy_system(builder, strategy_input) -> str:
    return builder.build_strategy_generation_request(strategy_input).messages[0].content


def test_strategy_system_mentions_hypothesis_id(strategy_system):
    assert "hypothesis_id" in strategy_system


def test_strategy_system_mentions_entry_rules(strategy_system):
    assert "entry_rules" in strategy_system


def test_strategy_system_mentions_exit_rules(strategy_system):
    assert "exit_rules" in strategy_system


def test_strategy_system_mentions_position_sizing(strategy_system):
    assert "position_sizing" in strategy_system


def test_strategy_system_mentions_max_position_pct(strategy_system):
    assert "max_position_pct" in strategy_system


def test_strategy_system_mentions_in_sample_start(strategy_system):
    assert "in_sample_start" in strategy_system


def test_strategy_system_mentions_in_sample_end(strategy_system):
    assert "in_sample_end" in strategy_system


def test_strategy_system_mentions_out_of_sample_start(strategy_system):
    assert "out_of_sample_start" in strategy_system


def test_strategy_system_mentions_out_of_sample_end(strategy_system):
    assert "out_of_sample_end" in strategy_system


def test_strategy_system_mentions_stop_loss_pct(strategy_system):
    assert "stop_loss_pct" in strategy_system


def test_strategy_system_mentions_signals(strategy_system):
    assert "signals" in strategy_system


def test_strategy_system_mentions_universe(strategy_system):
    assert "universe" in strategy_system


def test_strategy_system_mentions_benchmark(strategy_system):
    assert "benchmark" in strategy_system


def test_strategy_system_mentions_rebalance_frequency(strategy_system):
    assert "rebalance_frequency" in strategy_system


def test_strategy_system_includes_default_in_sample_start(strategy_system):
    assert "2015-01-05" in strategy_system


def test_strategy_system_includes_default_in_sample_end(strategy_system):
    assert "2020-12-31" in strategy_system


def test_strategy_system_includes_default_oos_start(strategy_system):
    assert "2021-01-01" in strategy_system


def test_strategy_system_includes_default_oos_end(strategy_system):
    assert "2023-12-31" in strategy_system


def test_strategy_system_mentions_no_overlap_constraint(strategy_system):
    assert "overlap" in strategy_system or "strictly after" in strategy_system


def test_strategy_system_mentions_max_position_range(strategy_system):
    # Prompt must state the (0, 1] constraint on max_position_pct
    assert "1.0" in strategy_system or "<= 1" in strategy_system


def test_strategy_system_mentions_stop_loss_must_be_negative(strategy_system):
    assert "negative" in strategy_system


# ---------------------------------------------------------------------------
# Strategy generation user message — hypothesis_id forwarding
# ---------------------------------------------------------------------------


def test_strategy_user_message_contains_hypothesis_id(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    parsed = json.loads(req.messages[1].content)
    assert "hypothesis_id" in parsed


def test_strategy_user_message_hypothesis_id_is_nonempty_string(builder, strategy_input):
    req = builder.build_strategy_generation_request(strategy_input)
    parsed = json.loads(req.messages[1].content)
    assert isinstance(parsed["hypothesis_id"], str) and parsed["hypothesis_id"]


def test_strategy_user_message_hypothesis_id_stable_across_calls(builder, strategy_input):
    req1 = builder.build_strategy_generation_request(strategy_input)
    req2 = builder.build_strategy_generation_request(strategy_input)
    id1 = json.loads(req1.messages[1].content)["hypothesis_id"]
    id2 = json.loads(req2.messages[1].content)["hypothesis_id"]
    assert id1 == id2


def test_strategy_user_message_explicit_hypothesis_id_preserved(builder):
    inp = StrategyGenerationInput(
        hypothesis="test hyp",
        universe=["SPY"],
        hypothesis_id="my-explicit-id-123",
    )
    req = builder.build_strategy_generation_request(inp)
    parsed = json.loads(req.messages[1].content)
    assert parsed["hypothesis_id"] == "my-explicit-id-123"


# ---------------------------------------------------------------------------
# build_result_critique_request
# ---------------------------------------------------------------------------


def test_critique_request_returns_llm_request(builder, critique_input):
    assert isinstance(builder.build_result_critique_request(critique_input), LLMRequest)


def test_critique_request_has_two_messages(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert len(req.messages) == 2


def test_critique_request_first_message_is_system(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert req.messages[0].role == "system"


def test_critique_request_second_message_is_user(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert req.messages[1].role == "user"


def test_critique_request_temperature_is_zero(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert req.temperature == 0.0


def test_critique_request_metadata_prompt_type_value(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert req.metadata["prompt_type"] == "result_critique"


def test_critique_request_metadata_output_contract_value(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert req.metadata["expected_output_contract"] == "ResultCritiqueOutput"


def test_critique_request_metadata_has_version(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert "version" in req.metadata


def test_critique_request_system_mentions_json(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert "JSON" in req.messages[0].content


def test_critique_request_user_message_is_valid_json(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    assert isinstance(json.loads(req.messages[1].content), dict)


def test_critique_request_user_message_contains_strategy_spec(builder, critique_input):
    req = builder.build_result_critique_request(critique_input)
    parsed = json.loads(req.messages[1].content)
    assert parsed["strategy_spec"] == critique_input.strategy_spec


def test_critique_request_is_deterministic(builder, critique_input):
    req1 = builder.build_result_critique_request(critique_input)
    req2 = builder.build_result_critique_request(critique_input)
    assert req1.to_dict() == req2.to_dict()


# ---------------------------------------------------------------------------
# System messages are distinct per builder method
# ---------------------------------------------------------------------------


def test_system_messages_are_distinct(builder, hypothesis_input, strategy_input, critique_input):
    hyp = builder.build_hypothesis_request(hypothesis_input).messages[0].content
    gen = builder.build_strategy_generation_request(strategy_input).messages[0].content
    crit = builder.build_result_critique_request(critique_input).messages[0].content
    assert len({hyp, gen, crit}) == 3


# ---------------------------------------------------------------------------
# Metadata independence across calls
# ---------------------------------------------------------------------------


def test_metadata_not_shared_across_hypothesis_calls(builder, hypothesis_input):
    req1 = builder.build_hypothesis_request(hypothesis_input)
    req2 = builder.build_hypothesis_request(hypothesis_input)
    req1.metadata["extra"] = "x"
    assert "extra" not in req2.metadata


def test_metadata_not_shared_across_strategy_calls(builder, strategy_input):
    req1 = builder.build_strategy_generation_request(strategy_input)
    req2 = builder.build_strategy_generation_request(strategy_input)
    req1.metadata["extra"] = "x"
    assert "extra" not in req2.metadata


def test_metadata_not_shared_across_critique_calls(builder, critique_input):
    req1 = builder.build_result_critique_request(critique_input)
    req2 = builder.build_result_critique_request(critique_input)
    req1.metadata["extra"] = "x"
    assert "extra" not in req2.metadata


# ---------------------------------------------------------------------------
# No network behavior
# ---------------------------------------------------------------------------


def test_builder_makes_no_network_calls(builder, hypothesis_input):
    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        req = builder.build_hypothesis_request(hypothesis_input)
        assert isinstance(req, LLMRequest)
    finally:
        socket.socket = original_socket
