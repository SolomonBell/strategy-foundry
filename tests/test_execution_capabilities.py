"""Tests for Phase 10C: ExecutionCapabilities contract.

Covers:
  - default_v1 content (SMA, single-symbol, naming requirement, unsupported list)
  - to_dict / from_dict round-trip
  - to_prompt_text determinism and content
  - mutable defaults are not shared between instances
  - __init__.py exports
"""

from __future__ import annotations

from src.strategy import ExecutionCapabilities
from src.strategy.execution_capabilities import ExecutionCapabilities as DirectImport


# ---------------------------------------------------------------------------
# 1. Import and construction
# ---------------------------------------------------------------------------


def test_importable_from_package():
    assert ExecutionCapabilities is DirectImport


def test_default_v1_returns_instance():
    caps = ExecutionCapabilities.default_v1()
    assert isinstance(caps, ExecutionCapabilities)


def test_default_v1_returns_fresh_instance_each_call():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    assert a is not b


# ---------------------------------------------------------------------------
# 2. default_v1 — supported_universe_size
# ---------------------------------------------------------------------------


def test_default_v1_single_symbol():
    caps = ExecutionCapabilities.default_v1()
    assert caps.supported_universe_size == 1


# ---------------------------------------------------------------------------
# 3. default_v1 — SMA indicator support
# ---------------------------------------------------------------------------


def test_default_v1_includes_sma_indicator():
    caps = ExecutionCapabilities.default_v1()
    assert any("SMA" in ind for ind in caps.supported_indicators)


def test_default_v1_supported_indicators_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_indicators) >= 1


# ---------------------------------------------------------------------------
# 4. default_v1 — signal naming pattern
# ---------------------------------------------------------------------------


def test_default_v1_includes_sma_pattern():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "sma_" in patterns.lower()


def test_default_v1_signal_pattern_mentions_lookback():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "lookback" in patterns.lower() or "integer" in patterns.lower()


def test_default_v1_signal_pattern_includes_example():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "sma_50" in patterns or "sma_200" in patterns


def test_default_v1_signal_patterns_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_signal_name_patterns) >= 1


# ---------------------------------------------------------------------------
# 5. default_v1 — strategy types
# ---------------------------------------------------------------------------


def test_default_v1_includes_sma_crossover_strategy_type():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "crossover" in types_text or "sma" in types_text


def test_default_v1_strategy_types_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_strategy_types) >= 1


# ---------------------------------------------------------------------------
# 6. default_v1 — position sizing
# ---------------------------------------------------------------------------


def test_default_v1_includes_fixed_fraction_sizing():
    caps = ExecutionCapabilities.default_v1()
    sizing_text = " ".join(caps.supported_position_sizing).lower()
    assert "fixed" in sizing_text or "fraction" in sizing_text or "max_position_pct" in sizing_text


def test_default_v1_position_sizing_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_position_sizing) >= 1


# ---------------------------------------------------------------------------
# 7. default_v1 — rebalance frequencies
# ---------------------------------------------------------------------------


def test_default_v1_event_driven_is_supported():
    caps = ExecutionCapabilities.default_v1()
    assert "event-driven" in caps.supported_rebalance_frequencies


def test_default_v1_daily_is_supported():
    caps = ExecutionCapabilities.default_v1()
    assert "daily" in caps.supported_rebalance_frequencies


def test_default_v1_monthly_not_in_supported_frequencies():
    caps = ExecutionCapabilities.default_v1()
    assert "monthly" not in caps.supported_rebalance_frequencies


def test_default_v1_weekly_not_in_supported_frequencies():
    caps = ExecutionCapabilities.default_v1()
    assert "weekly" not in caps.supported_rebalance_frequencies


def test_default_v1_rebalance_frequencies_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_rebalance_frequencies) >= 1


# ---------------------------------------------------------------------------
# 8. default_v1 — unsupported_features
# ---------------------------------------------------------------------------


def test_default_v1_unsupported_features_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.unsupported_features) >= 1


def test_default_v1_cross_sectional_is_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "cross-sectional" in text or "cross sectional" in text


def test_default_v1_12m_return_signal_is_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "12-month" in text or "momentum_12m" in text or "return_12m" in text


def test_default_v1_boolean_composite_signals_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "boolean" in text or "composite" in text


def test_default_v1_volatility_adjusted_sizing_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "volatility" in text or "atr" in text


def test_default_v1_rsi_macd_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).upper()
    assert "RSI" in text or "MACD" in text


def test_default_v1_short_selling_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "short" in text


def test_default_v1_stop_loss_enforcement_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "stop" in text


def test_default_v1_scheduled_rebalancing_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "monthly" in text or "weekly" in text or "scheduled" in text


# ---------------------------------------------------------------------------
# 9. default_v1 — notes
# ---------------------------------------------------------------------------


def test_default_v1_notes_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.notes) >= 1


def test_default_v1_notes_mention_signal_naming():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "sma_" in notes_text or "signal" in notes_text


def test_default_v1_notes_mention_two_signals_requirement():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "two" in notes_text or "2" in notes_text or "least" in notes_text


# ---------------------------------------------------------------------------
# 10. Mutable defaults not shared
# ---------------------------------------------------------------------------


def test_supported_indicators_not_shared_between_instances():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    a.supported_indicators.append("EXTRA")
    assert "EXTRA" not in b.supported_indicators


def test_unsupported_features_not_shared_between_instances():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    a.unsupported_features.clear()
    assert len(b.unsupported_features) > 0


def test_supported_rebalance_frequencies_not_shared():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    a.supported_rebalance_frequencies.append("yearly")
    assert "yearly" not in b.supported_rebalance_frequencies


def test_notes_not_shared_between_instances():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    a.notes.clear()
    assert len(b.notes) > 0


def test_signal_patterns_not_shared_between_instances():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    a.supported_signal_name_patterns.append("rsi_<n>")
    assert "rsi_<n>" not in b.supported_signal_name_patterns


# ---------------------------------------------------------------------------
# 11. to_dict / from_dict round-trip
# ---------------------------------------------------------------------------


def test_to_dict_returns_dict():
    caps = ExecutionCapabilities.default_v1()
    assert isinstance(caps.to_dict(), dict)


def test_to_dict_has_all_required_keys():
    caps = ExecutionCapabilities.default_v1()
    d = caps.to_dict()
    required = {
        "supported_universe_size",
        "supported_indicators",
        "supported_signal_name_patterns",
        "supported_strategy_types",
        "supported_position_sizing",
        "supported_rebalance_frequencies",
        "unsupported_features",
        "notes",
    }
    assert required <= set(d.keys())


def test_to_dict_universe_size_is_int():
    caps = ExecutionCapabilities.default_v1()
    assert isinstance(caps.to_dict()["supported_universe_size"], int)


def test_to_dict_list_fields_are_lists():
    caps = ExecutionCapabilities.default_v1()
    d = caps.to_dict()
    list_fields = [
        "supported_indicators",
        "supported_signal_name_patterns",
        "supported_strategy_types",
        "supported_position_sizing",
        "supported_rebalance_frequencies",
        "unsupported_features",
        "notes",
    ]
    for f in list_fields:
        assert isinstance(d[f], list), f"{f} should be a list"


def test_from_dict_round_trip_universe_size():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.supported_universe_size == caps.supported_universe_size


def test_from_dict_round_trip_indicators():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.supported_indicators == caps.supported_indicators


def test_from_dict_round_trip_signal_patterns():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.supported_signal_name_patterns == caps.supported_signal_name_patterns


def test_from_dict_round_trip_unsupported_features():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.unsupported_features == caps.unsupported_features


def test_from_dict_round_trip_notes():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.notes == caps.notes


def test_from_dict_round_trip_rebalance_frequencies():
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    assert restored.supported_rebalance_frequencies == caps.supported_rebalance_frequencies


def test_from_dict_independent_lists():
    """from_dict must produce independent list objects, not shared references."""
    caps = ExecutionCapabilities.default_v1()
    restored = ExecutionCapabilities.from_dict(caps.to_dict())
    restored.supported_indicators.append("EXTRA")
    assert "EXTRA" not in caps.supported_indicators


def test_to_dict_lists_are_independent_copies():
    """to_dict must not return the internal list — mutation must not affect the instance."""
    caps = ExecutionCapabilities.default_v1()
    d = caps.to_dict()
    d["supported_indicators"].append("EXTRA")
    assert "EXTRA" not in caps.supported_indicators


# ---------------------------------------------------------------------------
# 12. to_prompt_text — determinism and content
# ---------------------------------------------------------------------------


def test_to_prompt_text_returns_string():
    caps = ExecutionCapabilities.default_v1()
    assert isinstance(caps.to_prompt_text(), str)


def test_to_prompt_text_nonempty():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.to_prompt_text()) > 100


def test_to_prompt_text_deterministic():
    """Same instance produces identical text on repeated calls."""
    caps = ExecutionCapabilities.default_v1()
    assert caps.to_prompt_text() == caps.to_prompt_text()


def test_to_prompt_text_consistent_across_instances():
    """Two default_v1() instances produce the same text."""
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    assert a.to_prompt_text() == b.to_prompt_text()


def test_to_prompt_text_mentions_sma():
    caps = ExecutionCapabilities.default_v1()
    assert "SMA" in caps.to_prompt_text()


def test_to_prompt_text_mentions_single_symbol():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "single" in text or "1 symbol" in text or "universe_size" in text


def test_to_prompt_text_mentions_signal_naming_requirement():
    caps = ExecutionCapabilities.default_v1()
    assert "sma_" in caps.to_prompt_text().lower()


def test_to_prompt_text_mentions_unsupported_section():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "not supported" in text or "unsupported" in text


def test_to_prompt_text_mentions_cross_sectional_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "cross-sectional" in text or "cross sectional" in text


def test_to_prompt_text_mentions_rsi_macd_unsupported():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().upper()
    assert "RSI" in text or "MACD" in text


def test_to_prompt_text_mentions_minimum_two_signals():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "two" in text or "2 sma" in text or "minimum" in text


def test_to_prompt_text_uses_markdown_headers():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "##" in text


def test_to_prompt_text_changes_when_capabilities_change():
    """Modifying capabilities changes the prompt text."""
    caps = ExecutionCapabilities.default_v1()
    original = caps.to_prompt_text()
    caps.supported_indicators.append("EMA (Exponential Moving Average)")
    assert caps.to_prompt_text() != original


# ---------------------------------------------------------------------------
# Phase 10E: Regime filter additions to default_v1
# ---------------------------------------------------------------------------


def test_default_v1_includes_regime_filter_in_strategy_types():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "regime" in types_text


def test_default_v1_regime_filter_mentions_price_above_sma():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "price" in types_text and ("above" in types_text or ">" in types_text)


def test_default_v1_regime_filter_mentions_price_below_sma():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "below" in types_text or "<" in types_text


def test_default_v1_regime_filter_mentions_single_sma_requirement():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "one" in types_text or "single" in types_text


def test_default_v1_includes_crossover_in_strategy_types():
    """Crossover support is still present alongside the new regime filter."""
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "crossover" in types_text


def test_default_v1_strategy_types_has_at_least_two_entries():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_strategy_types) >= 2


def test_default_v1_notes_mention_regime_filter():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "regime" in notes_text


def test_default_v1_notes_mention_single_sma_for_regime():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "one sma" in notes_text or "single sma" in notes_text


def test_default_v1_notes_mention_price_above_for_regime_entry():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "price above" in notes_text or "above sma" in notes_text


def test_to_prompt_text_includes_regime_filter():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "regime" in text


def test_to_prompt_text_includes_price_above_sma():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "price" in text and "above" in text


# ---------------------------------------------------------------------------
# Phase 10F: Momentum lookback additions to default_v1
# ---------------------------------------------------------------------------


def test_default_v1_includes_momentum_lookback_in_strategy_types():
    caps = ExecutionCapabilities.default_v1()
    types_text = " ".join(caps.supported_strategy_types).lower()
    assert "momentum" in types_text or "lookback" in types_text


def test_default_v1_strategy_types_has_at_least_three_entries():
    caps = ExecutionCapabilities.default_v1()
    assert len(caps.supported_strategy_types) >= 3


def test_default_v1_signal_patterns_include_return():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "return_" in patterns


def test_default_v1_signal_patterns_include_momentum():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "momentum_" in patterns


def test_default_v1_signal_patterns_example_includes_return_252():
    caps = ExecutionCapabilities.default_v1()
    patterns = " ".join(caps.supported_signal_name_patterns)
    assert "return_252" in patterns or "momentum_252" in patterns


def test_default_v1_notes_mention_momentum_entry_keyword():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "positive" in notes_text or "exceeds" in notes_text or "above" in notes_text


def test_default_v1_notes_mention_momentum_exit_keyword():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "non-positive" in notes_text or "negative" in notes_text


def test_default_v1_notes_mention_momentum_or_return_signal():
    caps = ExecutionCapabilities.default_v1()
    notes_text = " ".join(caps.notes).lower()
    assert "return_" in notes_text or "momentum_" in notes_text


def test_default_v1_unsupported_still_mentions_momentum_12m():
    """momentum_12m (non-integer suffix) must remain in unsupported_features."""
    caps = ExecutionCapabilities.default_v1()
    text = " ".join(caps.unsupported_features).lower()
    assert "momentum_12m" in text or "return_12m" in text or "12-month" in text


def test_to_prompt_text_includes_momentum_lookback_strategy():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "momentum" in text or "lookback" in text


def test_to_prompt_text_includes_return_signal_pattern():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "return_" in text


def test_to_prompt_text_includes_momentum_signal_pattern():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "momentum_" in text


# ---------------------------------------------------------------------------
# Phase 10F-fix: one-family-per-spec section in to_prompt_text()
# ---------------------------------------------------------------------------


def test_to_prompt_text_includes_one_family_per_spec_heading():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "One strategy family" in text


def test_to_prompt_text_includes_one_family_rule():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "exactly one" in text or "one family" in text


def test_to_prompt_text_includes_do_not_mix_rule():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "do not mix" in text or "not mix" in text


def test_to_prompt_text_includes_mixing_rejected_statement():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "mixing" in text or "mix" in text


def test_to_prompt_text_includes_valid_sma_crossover_example():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "sma_50" in text and "sma_200" in text


def test_to_prompt_text_includes_valid_regime_filter_example():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text().lower()
    assert "regime" in text and "price" in text and "above" in text


def test_to_prompt_text_includes_valid_momentum_lookback_example():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "momentum_252" in text


def test_to_prompt_text_includes_invalid_section_label():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "INVALID" in text


def test_to_prompt_text_includes_rejected_label():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    assert "REJECTED" in text


def test_to_prompt_text_invalid_example_mentions_mixed_families():
    caps = ExecutionCapabilities.default_v1()
    text = caps.to_prompt_text()
    # The invalid example must show both momentum_252 and sma_200 together
    assert "momentum_252" in text and "sma_200" in text


def test_to_prompt_text_one_family_section_still_deterministic():
    caps = ExecutionCapabilities.default_v1()
    assert caps.to_prompt_text() == caps.to_prompt_text()


def test_to_prompt_text_one_family_section_consistent_across_instances():
    a = ExecutionCapabilities.default_v1()
    b = ExecutionCapabilities.default_v1()
    assert a.to_prompt_text() == b.to_prompt_text()
