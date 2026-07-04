"""Phase 26B — Strategy-from-Edge signal fidelity.

Tests:
  A. Updated preamble — stronger signal-fidelity rules, supported signal list, and
     trade-frequency guidance.
  B. Factor detection — _detect_mentioned_factors correctly identifies signal families.
  C. Edge-specific constraints — exclusion notes for momentum-only, RSI-only, etc.
"""

from __future__ import annotations

from src.llm.prompt_builder import (
    STRATEGY_FROM_EDGE_PREAMBLE,
    _SUPPORTED_FACTOR_TYPES,
    _build_edge_signal_constraint,
    _detect_mentioned_factors,
    build_strategy_from_edge_hypothesis,
)


# ---------------------------------------------------------------------------
# Section A: Updated preamble content
# ---------------------------------------------------------------------------


class TestPreambleContent:
    """The base preamble enforces signal fidelity and documents supported signals."""

    def test_preamble_frames_task_as_translation(self):
        text = STRATEGY_FROM_EDGE_PREAMBLE.lower()
        assert "translation" in text or "translate" in text

    def test_preamble_explicitly_says_do_not_add(self):
        text = STRATEGY_FROM_EDGE_PREAMBLE.lower()
        assert "do not add" in text or "not add" in text

    def test_preamble_lists_momentum_as_supported(self):
        assert "momentum" in STRATEGY_FROM_EDGE_PREAMBLE.lower()

    def test_preamble_lists_rsi_as_supported(self):
        assert "rsi" in STRATEGY_FROM_EDGE_PREAMBLE.lower()

    def test_preamble_lists_historical_volatility_as_supported(self):
        assert "historical_volatility" in STRATEGY_FROM_EDGE_PREAMBLE.lower()

    def test_preamble_lists_atr_as_supported(self):
        assert "atr" in STRATEGY_FROM_EDGE_PREAMBLE.lower()

    def test_preamble_requires_matching_factor_count(self):
        text = STRATEGY_FROM_EDGE_PREAMBLE.lower()
        assert (
            "one signal" in text
            or "one factor" in text
            or "factor count" in text
            or "exactly" in text
        )

    def test_preamble_includes_trade_frequency_guidance(self):
        # Must warn against zero/very few trades using a numeric target.
        text = STRATEGY_FROM_EDGE_PREAMBLE
        assert "10" in text or "20" in text

    def test_preamble_warns_against_unsupported_types(self):
        # Research-only types must be called out explicitly so the LLM doesn't use them.
        text = STRATEGY_FROM_EDGE_PREAMBLE
        assert "mean_reversion" in text or "volume_surprise" in text

    def test_preamble_includes_correct_and_incorrect_examples(self):
        text = STRATEGY_FROM_EDGE_PREAMBLE.upper()
        assert "CORRECT" in text or "GOOD" in text
        assert "INCORRECT" in text or "BAD" in text or "WRONG" in text

    def test_supported_factor_types_set_contains_all_six_types(self):
        expected = {
            "momentum",
            "return_lookback",
            "sma_distance",
            "rsi",
            "historical_volatility",
            "atr",
        }
        assert expected == set(_SUPPORTED_FACTOR_TYPES)


# ---------------------------------------------------------------------------
# Section B: Factor detection
# ---------------------------------------------------------------------------


class TestFactorDetection:
    """_detect_mentioned_factors correctly identifies signal families from edge text."""

    def test_detects_momentum_keyword(self):
        factors = _detect_mentioned_factors("Buy when 20-day momentum is positive.")
        assert "momentum" in factors

    def test_detects_rsi_keyword(self):
        factors = _detect_mentioned_factors("Enter long when RSI drops below 30.")
        assert "rsi" in factors

    def test_detects_rsi_in_mixed_case(self):
        factors = _detect_mentioned_factors("Use rsi as a signal.")
        assert "rsi" in factors

    def test_detects_atr_keyword(self):
        factors = _detect_mentioned_factors("Use ATR for regime detection.")
        assert "atr" in factors

    def test_detects_moving_average_as_sma_distance(self):
        factors = _detect_mentioned_factors(
            "Buy when price crosses above its 50-day moving average."
        )
        assert "sma_distance" in factors

    def test_detects_historical_volatility_phrase(self):
        factors = _detect_mentioned_factors(
            "Reduce exposure when historical volatility is high."
        )
        assert "historical_volatility" in factors

    def test_detects_multiple_factors(self):
        factors = _detect_mentioned_factors("Use momentum and RSI together.")
        assert "momentum" in factors
        assert "rsi" in factors

    def test_unknown_signal_returns_empty_list(self):
        factors = _detect_mentioned_factors("Buy on good vibes only.")
        assert factors == []

    def test_detection_is_case_insensitive(self):
        upper = _detect_mentioned_factors("RSI strategy")
        lower = _detect_mentioned_factors("rsi strategy")
        assert upper == lower

    def test_no_false_momentum_detection_in_rsi_edge(self):
        # "RSI drops" should not trigger momentum detection.
        factors = _detect_mentioned_factors("Enter when RSI drops below 30.")
        assert "momentum" not in factors

    def test_no_duplicate_factors_for_same_keyword_repeated(self):
        factors = _detect_mentioned_factors("momentum, then momentum again, more momentum")
        assert factors.count("momentum") == 1


# ---------------------------------------------------------------------------
# Section C: Edge-specific constraint injection
# ---------------------------------------------------------------------------


class TestEdgeSpecificConstraints:
    """build_strategy_from_edge_hypothesis injects exclusion notes for named signal families."""

    def test_momentum_only_edge_excludes_rsi_in_wrapped_output(self):
        edge = "Buy SPY when 20-day momentum is positive. Exit when momentum turns negative."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        text = wrapped.lower()
        # RSI must appear in a "do not add" context.
        assert "rsi" in text and ("do not" in text or "not add" in text)

    def test_momentum_only_edge_excludes_atr_in_wrapped_output(self):
        edge = "Buy when momentum is positive."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        text = wrapped.lower()
        assert "atr" in text and ("do not" in text or "not add" in text)

    def test_rsi_only_edge_excludes_momentum_in_wrapped_output(self):
        edge = "Enter long when RSI is below 30. Exit when RSI recovers above 60."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        text = wrapped.lower()
        assert "momentum" in text and ("do not" in text or "not add" in text)

    def test_single_factor_constraint_specifies_count_of_one(self):
        edge = "Buy SPY when momentum is positive."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert (
            "1 factor" in wrapped
            or "exactly 1" in wrapped.lower()
            or "one factor" in wrapped.lower()
        )

    def test_two_factor_edge_specifies_count_of_two(self):
        edge = "Use momentum and RSI together to generate signals."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert (
            "2 factor" in wrapped
            or "exactly 2" in wrapped.lower()
            or "two factor" in wrapped.lower()
        )

    def test_empty_factor_list_returns_empty_constraint_string(self):
        constraint = _build_edge_signal_constraint([])
        assert constraint == ""

    def test_unknown_edge_receives_no_edge_specific_block(self):
        edge = "Buy on good vibes only."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        # No detection → no edge-specific block injected, just preamble + edge.
        assert wrapped.endswith(edge)
        assert STRATEGY_FROM_EDGE_PREAMBLE in wrapped

    def test_edge_always_at_end_of_wrapped_hypothesis(self):
        edge = "UNIQUE_26B_MARKER_TEXT_7f3a9c"
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert wrapped.endswith(edge)

    def test_exclusion_list_mentions_all_uninvited_supported_types(self):
        # Momentum-only edge → exclusion should list the other five factor types.
        constraint = _build_edge_signal_constraint(["momentum"])
        uninvited = {"return_lookback", "sma_distance", "rsi", "historical_volatility", "atr"}
        for factor_type in uninvited:
            assert factor_type in constraint, f"expected {factor_type!r} in exclusion note"
