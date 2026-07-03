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
from src.strategy.execution_capabilities import ExecutionCapabilities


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


# ---------------------------------------------------------------------------
# Phase 10D: ExecutionCapabilities injection into strategy-generation prompt
# ---------------------------------------------------------------------------


@pytest.fixture
def default_strategy_system(strategy_input) -> str:
    builder = LLMPromptBuilder()
    return builder.build_strategy_generation_request(strategy_input).messages[0].content


def test_default_builder_includes_execution_capabilities_text(default_strategy_system):
    expected = ExecutionCapabilities.default_v1().to_prompt_text()
    assert expected in default_strategy_system


def test_default_builder_includes_sma_in_strategy_system(default_strategy_system):
    assert "SMA" in default_strategy_system


def test_default_builder_includes_sma_naming_requirement(default_strategy_system):
    assert "sma_" in default_strategy_system.lower()


def test_default_builder_includes_unsupported_features(default_strategy_system):
    text = default_strategy_system.lower()
    assert "cross-sectional" in text or "not supported" in text


def test_default_builder_includes_rsi_macd_unsupported(default_strategy_system):
    upper = default_strategy_system.upper()
    assert "RSI" in upper or "MACD" in upper


def test_default_builder_strategy_system_mentions_single_symbol(default_strategy_system):
    text = default_strategy_system.lower()
    assert "single" in text or "1 symbol" in text or "single-symbol" in text


def test_default_builder_includes_execution_constraints_preamble(default_strategy_system):
    assert "Execution Constraints" in default_strategy_system


def test_default_builder_mentions_sma_lookback_example(default_strategy_system):
    assert "sma_50" in default_strategy_system or "sma_200" in default_strategy_system


def test_injected_capabilities_appear_in_strategy_prompt(strategy_input):
    custom_caps = ExecutionCapabilities(
        supported_universe_size=3,
        supported_indicators=["EMA (Exponential Moving Average)"],
        supported_signal_name_patterns=["ema_<lookback>"],
        supported_strategy_types=["EMA crossover"],
        supported_position_sizing=["Equal weight"],
        supported_rebalance_frequencies=["weekly"],
        unsupported_features=["SMA strategies"],
        notes=["Custom test note"],
    )
    builder = LLMPromptBuilder(execution_capabilities=custom_caps)
    system = builder.build_strategy_generation_request(strategy_input).messages[0].content
    assert "EMA (Exponential Moving Average)" in system
    assert "ema_<lookback>" in system
    assert "Custom test note" in system


def test_injected_capabilities_unsupported_appears(strategy_input):
    custom_caps = ExecutionCapabilities(
        supported_universe_size=1,
        supported_indicators=["SMA"],
        supported_signal_name_patterns=["sma_<lookback>"],
        supported_strategy_types=["SMA crossover"],
        supported_position_sizing=["Fixed fraction"],
        supported_rebalance_frequencies=["event-driven"],
        unsupported_features=["CUSTOM_UNSUPPORTED_FEATURE_XYZ"],
        notes=[],
    )
    builder = LLMPromptBuilder(execution_capabilities=custom_caps)
    system = builder.build_strategy_generation_request(strategy_input).messages[0].content
    assert "CUSTOM_UNSUPPORTED_FEATURE_XYZ" in system


def test_injected_capabilities_not_in_hypothesis_prompt(hypothesis_input):
    custom_caps = ExecutionCapabilities(
        supported_universe_size=1,
        supported_indicators=["UNIQUE_HYPOTHESIS_SENTINEL_INDICATOR"],
        supported_signal_name_patterns=[],
        supported_strategy_types=[],
        supported_position_sizing=[],
        supported_rebalance_frequencies=[],
        unsupported_features=[],
        notes=[],
    )
    builder = LLMPromptBuilder(execution_capabilities=custom_caps)
    system = builder.build_hypothesis_request(hypothesis_input).messages[0].content
    assert "UNIQUE_HYPOTHESIS_SENTINEL_INDICATOR" not in system


def test_injected_capabilities_not_in_critique_prompt(critique_input):
    custom_caps = ExecutionCapabilities(
        supported_universe_size=1,
        supported_indicators=["UNIQUE_CRITIQUE_SENTINEL_INDICATOR"],
        supported_signal_name_patterns=[],
        supported_strategy_types=[],
        supported_position_sizing=[],
        supported_rebalance_frequencies=[],
        unsupported_features=[],
        notes=[],
    )
    builder = LLMPromptBuilder(execution_capabilities=custom_caps)
    system = builder.build_result_critique_request(critique_input).messages[0].content
    assert "UNIQUE_CRITIQUE_SENTINEL_INDICATOR" not in system


def test_default_builder_strategy_system_still_includes_schema_fields(default_strategy_system):
    for field in ("hypothesis_id", "entry_rules", "exit_rules", "signals", "universe"):
        assert field in default_strategy_system, f"Missing field: {field}"


def test_strategy_system_deterministic_across_builder_instances(strategy_input):
    b1 = LLMPromptBuilder()
    b2 = LLMPromptBuilder()
    sys1 = b1.build_strategy_generation_request(strategy_input).messages[0].content
    sys2 = b2.build_strategy_generation_request(strategy_input).messages[0].content
    assert sys1 == sys2


def test_builder_stores_execution_capabilities():
    caps = ExecutionCapabilities.default_v1()
    builder = LLMPromptBuilder(execution_capabilities=caps)
    assert builder._execution_capabilities is caps


def test_none_capabilities_uses_default_v1():
    builder = LLMPromptBuilder(execution_capabilities=None)
    expected_text = ExecutionCapabilities.default_v1().to_prompt_text()
    assert builder._execution_capabilities.to_prompt_text() == expected_text


def test_strategy_system_includes_json_output_reminder(default_strategy_system):
    assert "Return ONLY the raw JSON" in default_strategy_system


def test_strategy_system_ends_with_json_reminder(default_strategy_system):
    assert default_strategy_system.rstrip().endswith("}'.")


def test_custom_capabilities_change_strategy_system(strategy_input):
    default_system = LLMPromptBuilder().build_strategy_generation_request(strategy_input).messages[0].content
    custom_caps = ExecutionCapabilities.default_v1()
    custom_caps.supported_indicators.append("RSI (Relative Strength Index)")
    custom_system = LLMPromptBuilder(execution_capabilities=custom_caps).build_strategy_generation_request(strategy_input).messages[0].content
    assert default_system != custom_system
    assert "RSI (Relative Strength Index)" in custom_system


# ---------------------------------------------------------------------------
# Phase 10F-fix: no-mix rule and one-family examples in strategy system prompt
# ---------------------------------------------------------------------------


def test_strategy_system_includes_one_family_rule(default_strategy_system):
    text = default_strategy_system.lower()
    assert "exactly one" in text or "one family" in text or "one strategy family" in text


def test_strategy_system_includes_do_not_mix_rule(default_strategy_system):
    text = default_strategy_system.lower()
    assert "do not mix" in text or "not mix" in text


def test_strategy_system_preamble_removed_sma_only_hint(default_strategy_system):
    """The stale 'prefer SMA crossover' hint must not appear — momentum is now supported."""
    text = default_strategy_system.lower()
    assert "prefer single-symbol sma crossover" not in text


def test_strategy_system_preamble_removed_sma_only_signal_names(default_strategy_system):
    """The stale 'sma_<lookback>' as the ONLY pattern must not be in preamble."""
    # The preamble text no longer restricts to sma_ exclusively.
    # Note: sma_<lookback> still appears in capabilities text — this tests the preamble.
    preamble_end = default_strategy_system.find("## Execution Capabilities")
    preamble = default_strategy_system[:preamble_end] if preamble_end != -1 else ""
    assert "sma_<lookback>" not in preamble


def test_strategy_system_includes_valid_sma_crossover_example(default_strategy_system):
    assert "sma_50" in default_strategy_system and "sma_200" in default_strategy_system


def test_strategy_system_includes_valid_momentum_example(default_strategy_system):
    assert "momentum_252" in default_strategy_system


def test_strategy_system_includes_invalid_section(default_strategy_system):
    assert "INVALID" in default_strategy_system


def test_strategy_system_includes_rejected_label(default_strategy_system):
    assert "REJECTED" in default_strategy_system


def test_strategy_system_mentions_all_three_signal_patterns(default_strategy_system):
    text = default_strategy_system
    assert "sma_<integer>" in text or "sma_<n>" in text or "sma_<lookback>" in text
    assert "return_<integer>" in text or "return_<n>" in text or "return_" in text
    assert "momentum_<integer>" in text or "momentum_<n>" in text or "momentum_" in text


# ---------------------------------------------------------------------------
# Phase 18C: Research candidate generation prompt — factor families & multi-factor
# ---------------------------------------------------------------------------


@pytest.fixture
def rc_system(builder) -> str:
    req = builder.build_research_candidate_generation_request(
        StrategyGenerationInput(hypothesis="momentum predicts returns")
    )
    return req.messages[0].content


def test_rc_system_mentions_rsi(rc_system):
    assert "rsi" in rc_system


def test_rc_system_mentions_historical_volatility(rc_system):
    assert "historical_volatility" in rc_system


def test_rc_system_mentions_atr(rc_system):
    assert "atr" in rc_system


def test_rc_system_mentions_trend_family(rc_system):
    assert "Trend" in rc_system or "trend" in rc_system


def test_rc_system_mentions_mean_reversion_family(rc_system):
    text = rc_system.lower()
    assert "mean reversion" in text or "mean_reversion" in text


def test_rc_system_mentions_volatility_family(rc_system):
    assert "volatility" in rc_system.lower()


def test_rc_system_labels_research_only_factors(rc_system):
    text = rc_system.lower()
    assert "research-only" in text or "research only" in text


def test_rc_system_does_not_allow_volatility_as_executable(rc_system):
    assert "DO NOT use" in rc_system
    assert "volatility" in rc_system


def test_rc_system_says_weights_must_sum_to_1(rc_system):
    assert "sum to 1.0" in rc_system or "weights must sum" in rc_system


def test_rc_system_allows_multiple_factors(rc_system):
    assert "EXACTLY ONE factor" not in rc_system
    assert "1 to 5" in rc_system or "multiple" in rc_system.lower()


def test_rc_system_mentions_rsi_oversold_parameter(rc_system):
    assert "oversold" in rc_system


def test_rc_system_mentions_rsi_overbought_parameter(rc_system):
    assert "overbought" in rc_system


def test_rc_system_mentions_atr_multiplier_parameter(rc_system):
    assert "multiplier" in rc_system


def test_rc_system_prohibits_duplicate_factors(rc_system):
    assert "duplicate" in rc_system


def test_rc_system_is_distinct_from_hypothesis_prompt(builder, hypothesis_input):
    rc_req = builder.build_research_candidate_generation_request(
        StrategyGenerationInput(hypothesis="test")
    )
    hyp_req = builder.build_hypothesis_request(hypothesis_input)
    assert rc_req.messages[0].content != hyp_req.messages[0].content


def test_rc_system_mentions_parameters_field(rc_system):
    assert "parameters" in rc_system


# ---------------------------------------------------------------------------
# Phase 24K: Research candidate hard constraint section
# ---------------------------------------------------------------------------


def test_rc_system_has_hard_constraints_section(rc_system):
    assert "HARD CONSTRAINTS" in rc_system


def test_rc_system_max_position_pct_limit_is_020(rc_system):
    # The campaign hard limit must be stated explicitly as 0.20
    assert "0.20" in rc_system
    assert "max_position_pct" in rc_system


def test_rc_system_forbids_multiple_momentum_return_factors(rc_system):
    text = rc_system.lower()
    assert "at most one" in text or "at most 1" in text or "only one" in text
    # Ensure both factor type names appear near this constraint
    assert "momentum" in text
    assert "return_lookback" in text


def test_rc_system_includes_valid_example(rc_system):
    # Valid example must mention a specific valid config
    assert "Valid example" in rc_system or "valid example" in rc_system.lower()
    # max_position_pct=0.20 must appear in the example
    assert "0.20" in rc_system


def test_rc_system_includes_invalid_example(rc_system):
    # Invalid example must warn about the two banned patterns
    text = rc_system.lower()
    assert "invalid" in text
    # Must show that two return_lookback factors is wrong
    assert "return-252" in rc_system or "return_252" in rc_system or "return_lookback" in rc_system


def test_rc_system_invalid_example_shows_bad_max_position(rc_system):
    # Invalid example must show that 0.35 (or similar >0.20 value) is wrong
    assert "0.35" in rc_system


def test_rc_system_explicitly_forbids_two_return_lookback_factors(rc_system):
    # The invalid example must call out two return_lookback factors specifically
    assert rc_system.count("return_lookback") >= 2 or "return-126" in rc_system or "return-252" in rc_system


def test_rc_system_campaign_constraints_section_precedes_universe_section(rc_system):
    hard_idx = rc_system.find("HARD CONSTRAINTS")
    universe_idx = rc_system.find("Universe Selection Constraints")
    assert hard_idx != -1
    assert universe_idx != -1
    assert hard_idx < universe_idx


def test_rc_system_long_only_stated_in_campaign_constraints(rc_system):
    assert "long_only" in rc_system
    assert "true" in rc_system


def test_rc_system_allow_margin_false_stated(rc_system):
    assert "allow_margin" in rc_system
    assert "false" in rc_system


def test_rc_system_allow_shorting_false_stated(rc_system):
    assert "allow_shorting" in rc_system
    assert "false" in rc_system
