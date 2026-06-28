"""Tests for src/llm/contracts.py — structured LLM prompt input/output contracts."""

from __future__ import annotations

import pytest

from src.llm.contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    ResultCritiqueInput,
    ResultCritiqueOutput,
    StrategyGenerationInput,
    StrategyGenerationOutput,
)


# ---------------------------------------------------------------------------
# HypothesisPromptInput
# ---------------------------------------------------------------------------


def test_hypothesis_input_required_field_set():
    h = HypothesisPromptInput(research_context="momentum in ETFs")
    assert h.research_context == "momentum in ETFs"


def test_hypothesis_input_universe_default():
    assert HypothesisPromptInput(research_context="ctx").universe == []


def test_hypothesis_input_constraints_default():
    assert HypothesisPromptInput(research_context="ctx").constraints == {}


def test_hypothesis_input_prior_failures_default():
    assert HypothesisPromptInput(research_context="ctx").prior_failures == []


def test_hypothesis_input_universe_not_shared():
    h1 = HypothesisPromptInput(research_context="a")
    h2 = HypothesisPromptInput(research_context="b")
    h1.universe.append("SPY")
    assert h2.universe == []


def test_hypothesis_input_constraints_not_shared():
    h1 = HypothesisPromptInput(research_context="a")
    h2 = HypothesisPromptInput(research_context="b")
    h1.constraints["max_drawdown"] = 0.2
    assert h2.constraints == {}


def test_hypothesis_input_prior_failures_not_shared():
    h1 = HypothesisPromptInput(research_context="a")
    h2 = HypothesisPromptInput(research_context="b")
    h1.prior_failures.append("noisy MACD")
    assert h2.prior_failures == []


def test_hypothesis_input_to_dict_contains_all_fields():
    h = HypothesisPromptInput(
        research_context="ctx",
        universe=["SPY"],
        constraints={"max_drawdown": 0.2},
        prior_failures=["bad signal"],
    )
    d = h.to_dict()
    assert d["research_context"] == "ctx"
    assert d["universe"] == ["SPY"]
    assert d["constraints"] == {"max_drawdown": 0.2}
    assert d["prior_failures"] == ["bad signal"]


def test_hypothesis_input_to_dict_returns_independent_copy():
    h = HypothesisPromptInput(research_context="ctx", universe=["SPY"])
    d = h.to_dict()
    d["universe"].append("QQQ")
    assert h.universe == ["SPY"]


def test_hypothesis_input_round_trip():
    original = HypothesisPromptInput(
        research_context="momentum in tech",
        universe=["QQQ", "AAPL"],
        constraints={"max_position_pct": 0.5},
        prior_failures=["MACD signal was noisy"],
    )
    restored = HypothesisPromptInput.from_dict(original.to_dict())
    assert restored.research_context == original.research_context
    assert restored.universe == original.universe
    assert restored.constraints == original.constraints
    assert restored.prior_failures == original.prior_failures


def test_hypothesis_input_missing_research_context_raises():
    with pytest.raises(ValueError, match="research_context"):
        HypothesisPromptInput.from_dict({"universe": ["SPY"]})


def test_hypothesis_input_from_dict_optional_fields_default_to_empty():
    h = HypothesisPromptInput.from_dict({"research_context": "ctx"})
    assert h.universe == []
    assert h.constraints == {}
    assert h.prior_failures == []


def test_hypothesis_input_to_dict_key_order_is_stable():
    h = HypothesisPromptInput(research_context="ctx")
    assert list(h.to_dict().keys()) == list(h.to_dict().keys())


# ---------------------------------------------------------------------------
# HypothesisPromptOutput
# ---------------------------------------------------------------------------


def test_hypothesis_output_required_fields():
    h = HypothesisPromptOutput(
        hypothesis="H1", rationale="because", expected_edge="alpha source"
    )
    assert h.hypothesis == "H1"
    assert h.rationale == "because"
    assert h.expected_edge == "alpha source"


def test_hypothesis_output_risks_default():
    h = HypothesisPromptOutput(hypothesis="H", rationale="R", expected_edge="E")
    assert h.risks == []


def test_hypothesis_output_risks_not_shared():
    h1 = HypothesisPromptOutput(hypothesis="H", rationale="R", expected_edge="E")
    h2 = HypothesisPromptOutput(hypothesis="H", rationale="R", expected_edge="E")
    h1.risks.append("regime change")
    assert h2.risks == []


def test_hypothesis_output_round_trip():
    original = HypothesisPromptOutput(
        hypothesis="Momentum persists in ETFs",
        rationale="Academic evidence supports 12-month momentum",
        expected_edge="1–2% monthly outperformance",
        risks=["regime change", "crowded trade"],
    )
    restored = HypothesisPromptOutput.from_dict(original.to_dict())
    assert restored.hypothesis == original.hypothesis
    assert restored.rationale == original.rationale
    assert restored.expected_edge == original.expected_edge
    assert restored.risks == original.risks


def test_hypothesis_output_missing_hypothesis_raises():
    with pytest.raises(ValueError, match="hypothesis"):
        HypothesisPromptOutput.from_dict({"rationale": "r", "expected_edge": "e"})


def test_hypothesis_output_missing_rationale_raises():
    with pytest.raises(ValueError, match="rationale"):
        HypothesisPromptOutput.from_dict({"hypothesis": "h", "expected_edge": "e"})


def test_hypothesis_output_missing_expected_edge_raises():
    with pytest.raises(ValueError, match="expected_edge"):
        HypothesisPromptOutput.from_dict({"hypothesis": "h", "rationale": "r"})


def test_hypothesis_output_risks_default_in_from_dict():
    h = HypothesisPromptOutput.from_dict(
        {"hypothesis": "H", "rationale": "R", "expected_edge": "E"}
    )
    assert h.risks == []


# ---------------------------------------------------------------------------
# StrategyGenerationInput
# ---------------------------------------------------------------------------


def test_strategy_gen_input_required_field():
    s = StrategyGenerationInput(hypothesis="RSI mean reversion")
    assert s.hypothesis == "RSI mean reversion"


def test_strategy_gen_input_universe_default():
    assert StrategyGenerationInput(hypothesis="H").universe == []


def test_strategy_gen_input_constraints_default():
    assert StrategyGenerationInput(hypothesis="H").constraints == {}


def test_strategy_gen_input_universe_not_shared():
    s1 = StrategyGenerationInput(hypothesis="H")
    s2 = StrategyGenerationInput(hypothesis="H")
    s1.universe.append("SPY")
    assert s2.universe == []


def test_strategy_gen_input_constraints_not_shared():
    s1 = StrategyGenerationInput(hypothesis="H")
    s2 = StrategyGenerationInput(hypothesis="H")
    s1.constraints["stop_loss_pct"] = -0.05
    assert s2.constraints == {}


def test_strategy_gen_input_round_trip():
    original = StrategyGenerationInput(
        hypothesis="RSI mean reversion",
        universe=["SPY", "GLD"],
        constraints={"stop_loss_pct": -0.05},
    )
    restored = StrategyGenerationInput.from_dict(original.to_dict())
    assert restored.hypothesis == original.hypothesis
    assert restored.universe == original.universe
    assert restored.constraints == original.constraints


def test_strategy_gen_input_missing_hypothesis_raises():
    with pytest.raises(ValueError, match="hypothesis"):
        StrategyGenerationInput.from_dict({"universe": ["SPY"]})


def test_strategy_gen_input_from_dict_optional_defaults():
    s = StrategyGenerationInput.from_dict({"hypothesis": "H"})
    assert s.universe == []
    assert s.constraints == {}


# ---------------------------------------------------------------------------
# StrategyGenerationOutput
# ---------------------------------------------------------------------------


def test_strategy_gen_output_required_field():
    s = StrategyGenerationOutput(strategy_spec_candidate={"name": "sma-v1"})
    assert s.strategy_spec_candidate == {"name": "sma-v1"}


def test_strategy_gen_output_assumptions_default():
    assert StrategyGenerationOutput(strategy_spec_candidate={}).assumptions == []


def test_strategy_gen_output_risks_default():
    assert StrategyGenerationOutput(strategy_spec_candidate={}).risks == []


def test_strategy_gen_output_assumptions_not_shared():
    s1 = StrategyGenerationOutput(strategy_spec_candidate={})
    s2 = StrategyGenerationOutput(strategy_spec_candidate={})
    s1.assumptions.append("daily bars")
    assert s2.assumptions == []


def test_strategy_gen_output_risks_not_shared():
    s1 = StrategyGenerationOutput(strategy_spec_candidate={})
    s2 = StrategyGenerationOutput(strategy_spec_candidate={})
    s1.risks.append("overfitting")
    assert s2.risks == []


def test_strategy_gen_output_round_trip():
    original = StrategyGenerationOutput(
        strategy_spec_candidate={"name": "rsi-v1", "universe": ["SPY"]},
        assumptions=["daily bars", "no slippage"],
        risks=["overfitting", "data snooping"],
    )
    restored = StrategyGenerationOutput.from_dict(original.to_dict())
    assert restored.strategy_spec_candidate == original.strategy_spec_candidate
    assert restored.assumptions == original.assumptions
    assert restored.risks == original.risks


def test_strategy_gen_output_to_dict_candidate_is_independent():
    s = StrategyGenerationOutput(strategy_spec_candidate={"name": "x"})
    d = s.to_dict()
    d["strategy_spec_candidate"]["extra"] = "y"
    assert "extra" not in s.strategy_spec_candidate


def test_strategy_gen_output_missing_candidate_raises():
    with pytest.raises(ValueError, match="strategy_spec_candidate"):
        StrategyGenerationOutput.from_dict({"assumptions": [], "risks": []})


def test_strategy_gen_output_from_dict_optional_defaults():
    s = StrategyGenerationOutput.from_dict({"strategy_spec_candidate": {"name": "x"}})
    assert s.assumptions == []
    assert s.risks == []


# ---------------------------------------------------------------------------
# ResultCritiqueInput
# ---------------------------------------------------------------------------


def _make_critique_input() -> ResultCritiqueInput:
    return ResultCritiqueInput(
        strategy_spec={"name": "sma-v1"},
        backtest_summary={"cagr_pct": 5.0},
        scoring_summary={"score": 60.0, "passed": True},
        analysis_summary={"overall_assessment": "neutral"},
    )


def test_result_critique_input_fields():
    r = _make_critique_input()
    assert r.strategy_spec == {"name": "sma-v1"}
    assert r.backtest_summary == {"cagr_pct": 5.0}
    assert r.scoring_summary == {"score": 60.0, "passed": True}
    assert r.analysis_summary == {"overall_assessment": "neutral"}


def test_result_critique_input_round_trip():
    original = _make_critique_input()
    restored = ResultCritiqueInput.from_dict(original.to_dict())
    assert restored.strategy_spec == original.strategy_spec
    assert restored.backtest_summary == original.backtest_summary
    assert restored.scoring_summary == original.scoring_summary
    assert restored.analysis_summary == original.analysis_summary


def test_result_critique_input_to_dict_is_independent():
    r = _make_critique_input()
    d = r.to_dict()
    d["strategy_spec"]["extra"] = "y"
    assert "extra" not in r.strategy_spec


def test_result_critique_input_missing_strategy_spec_raises():
    with pytest.raises(ValueError, match="strategy_spec"):
        ResultCritiqueInput.from_dict(
            {"backtest_summary": {}, "scoring_summary": {}, "analysis_summary": {}}
        )


def test_result_critique_input_missing_backtest_summary_raises():
    with pytest.raises(ValueError, match="backtest_summary"):
        ResultCritiqueInput.from_dict(
            {"strategy_spec": {}, "scoring_summary": {}, "analysis_summary": {}}
        )


def test_result_critique_input_missing_scoring_summary_raises():
    with pytest.raises(ValueError, match="scoring_summary"):
        ResultCritiqueInput.from_dict(
            {"strategy_spec": {}, "backtest_summary": {}, "analysis_summary": {}}
        )


def test_result_critique_input_missing_analysis_summary_raises():
    with pytest.raises(ValueError, match="analysis_summary"):
        ResultCritiqueInput.from_dict(
            {"strategy_spec": {}, "backtest_summary": {}, "scoring_summary": {}}
        )


# ---------------------------------------------------------------------------
# ResultCritiqueOutput
# ---------------------------------------------------------------------------


def test_result_critique_output_required_field():
    r = ResultCritiqueOutput(critique="Too much drawdown.")
    assert r.critique == "Too much drawdown."


def test_result_critique_output_failure_modes_default():
    assert ResultCritiqueOutput(critique="c").failure_modes == []


def test_result_critique_output_directions_default():
    assert ResultCritiqueOutput(critique="c").suggested_research_directions == []


def test_result_critique_output_failure_modes_not_shared():
    r1 = ResultCritiqueOutput(critique="c")
    r2 = ResultCritiqueOutput(critique="c")
    r1.failure_modes.append("overfitting")
    assert r2.failure_modes == []


def test_result_critique_output_directions_not_shared():
    r1 = ResultCritiqueOutput(critique="c")
    r2 = ResultCritiqueOutput(critique="c")
    r1.suggested_research_directions.append("longer lookback")
    assert r2.suggested_research_directions == []


def test_result_critique_output_round_trip():
    original = ResultCritiqueOutput(
        critique="Sharpe is below threshold.",
        failure_modes=["high turnover", "poor risk-adjusted return"],
        suggested_research_directions=["increase lookback", "add volatility filter"],
    )
    restored = ResultCritiqueOutput.from_dict(original.to_dict())
    assert restored.critique == original.critique
    assert restored.failure_modes == original.failure_modes
    assert restored.suggested_research_directions == original.suggested_research_directions


def test_result_critique_output_missing_critique_raises():
    with pytest.raises(ValueError, match="critique"):
        ResultCritiqueOutput.from_dict({"failure_modes": []})


def test_result_critique_output_from_dict_optional_defaults():
    r = ResultCritiqueOutput.from_dict({"critique": "ok"})
    assert r.failure_modes == []
    assert r.suggested_research_directions == []
