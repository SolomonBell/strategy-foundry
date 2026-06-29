"""Tests for Phase 10B: StrategyExecutabilityValidator.

All checks derive from inspecting lean.py and compiler.py — no inference,
no mocking of those modules.  Covers:

  - SMA crossover (the one actually supported pattern)
  - Signal patterns the generator cannot handle (momentum, z-score, etc.)
  - Rebalance frequency (warning, not error — generator ignores it)
  - Stop-loss (warning only — emitted as TODO comment)
  - Multi-symbol (executable, with warning about independent indicators)
  - Volatility-adjusted sizing (warning)
  - Cross-sectional / ranking prose in entry/exit rules (warning)
  - LeanBacktestRunner pre-flight: refuses LEAN before Docker is touched
  - Simulated BacktestRunner: NOT gated by this validator
  - Serialization: to_dict / from_dict round-trip
"""

from __future__ import annotations

from datetime import date

import pytest

from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec
from src.strategy.executability_validator import (
    ExecutabilityValidationResult,
    StrategyExecutabilityValidator,
)


# ---------------------------------------------------------------------------
# Spec construction helpers
# ---------------------------------------------------------------------------


def _make_spec(**overrides) -> StrategySpec:
    """Return a minimal SMA-crossover spec; override any field via kwargs."""
    defaults = dict(
        hypothesis_id="hyp-exec-test-001",
        name="exec-validator-test-v1",
        description="Executability validator test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules=(
            "Buy when the 50-day SMA crosses above the 200-day SMA. "
            "Execute at next open."
        ),
        exit_rules=(
            "Sell when the 50-day SMA crosses below the 200-day SMA. "
            "Execute at next open."
        ),
        position_sizing="100% of portfolio in SPY when in position.",
        max_position_pct=1.0,
        benchmark="SPY",
        stop_loss_pct=None,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )
    defaults.update(overrides)
    # Use object.__setattr__ for frozen-like dataclasses when needed
    spec = StrategySpec(**{k: v for k, v in defaults.items()})
    return spec


def _validator() -> StrategyExecutabilityValidator:
    return StrategyExecutabilityValidator()


# ---------------------------------------------------------------------------
# 1. Happy path — valid SMA crossover is executable
# ---------------------------------------------------------------------------


def test_sma_crossover_is_executable():
    spec = _make_spec()
    result = _validator().validate(spec)
    assert result.executable is True


def test_sma_crossover_has_no_errors():
    spec = _make_spec()
    result = _validator().validate(spec)
    assert result.errors == []


def test_sma_crossover_supported_features_includes_crossover():
    spec = _make_spec()
    result = _validator().validate(spec)
    assert any("crossover" in f.lower() or "SMA crossover" in f for f in result.supported_features)


def test_sma_crossover_supported_features_lists_both_signals():
    spec = _make_spec()
    result = _validator().validate(spec)
    names = " ".join(result.supported_features)
    assert "sma_50" in names
    assert "sma_200" in names


def test_sma_crossover_unsupported_features_empty():
    """No unsupported features on a pure SMA crossover with event-driven freq."""
    spec = _make_spec()
    result = _validator().validate(spec)
    assert result.unsupported_features == []


def test_sma_crossover_no_warnings():
    """Minimal valid spec (no stop-loss, single symbol, event-driven) has no warnings."""
    spec = _make_spec()
    result = _validator().validate(spec)
    assert result.warnings == []


# ---------------------------------------------------------------------------
# 2. Non-SMA signal → error (strategy will not execute)
# ---------------------------------------------------------------------------


def test_momentum_signal_is_not_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month return", lookback=252),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_momentum_signal_error_mentions_name():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month return", lookback=252),
    ])
    result = _validator().validate(spec)
    assert any("momentum_12m" in e for e in result.errors)


def test_zscore_signal_is_not_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="zscore_20d", description="20-day z-score", lookback=20),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_boolean_signal_price_above_sma200_not_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="price_above_sma200", description="bool: price > SMA200", lookback=200),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_vol_adjusted_momentum_signal_not_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="vol_adjusted_momentum", description="vol-adj momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_non_sma_signal_in_unsupported_features():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
    ])
    result = _validator().validate(spec)
    assert any("momentum_12m" in f for f in result.unsupported_features)


# ---------------------------------------------------------------------------
# 3. Claude-style strategy: momentum_12m + sma_200 regime filter → not executable
#    (momentum is primary signal, SMA alone cannot satisfy the spec intent)
# ---------------------------------------------------------------------------


def test_momentum_plus_sma_regime_filter_not_executable():
    """Claude may generate momentum + SMA regime filter; only 1 SMA → not executable."""
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA regime", lookback=200),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_momentum_plus_sma_regime_filter_has_momentum_error():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA regime", lookback=200),
    ])
    result = _validator().validate(spec)
    assert any("momentum_12m" in e for e in result.errors)


def test_momentum_plus_sma_regime_filter_has_crossover_error():
    """Only 1 SMA; crossover requires 2."""
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA regime", lookback=200),
    ])
    result = _validator().validate(spec)
    assert any("sma" in e.lower() and ("two" in e.lower() or "2" in e.lower()) for e in result.errors)


# ---------------------------------------------------------------------------
# 4. Cross-sectional momentum → warning
#    (Signal names may be SMA, but prose describes cross-sectional logic)
# ---------------------------------------------------------------------------


def test_cross_sectional_entry_rule_is_executable_with_warning():
    """SMA signals + cross-sectional prose → executable but warned."""
    spec = _make_spec(
        entry_rules=(
            "Buy when cross-sectional momentum rank is in top quintile. "
            "Evaluate at close."
        ),
    )
    result = _validator().validate(spec)
    assert result.executable is True


def test_cross_sectional_entry_rule_generates_warning():
    spec = _make_spec(
        entry_rules=(
            "Buy when cross-sectional momentum rank is in top quintile. "
            "Evaluate at close."
        ),
    )
    result = _validator().validate(spec)
    assert any("cross-sectional" in w.lower() for w in result.warnings)


def test_cross_sectional_in_unsupported_features():
    spec = _make_spec(
        entry_rules="Buy when cross-sectional return exceeds median.",
    )
    result = _validator().validate(spec)
    assert any("cross-sectional" in f.lower() for f in result.unsupported_features)


def test_ranking_prose_in_rules_generates_warning():
    spec = _make_spec(
        entry_rules="Buy stocks with highest ranking by 12-month return.",
    )
    result = _validator().validate(spec)
    assert any("ranking" in w.lower() for w in result.warnings)


def test_cross_sectional_signal_name_not_executable():
    """A signal literally named 'cross_sectional_rank' does NOT match sma_<n>."""
    spec = _make_spec(signals=[
        SignalDefinition(name="cross_sectional_rank", description="ranking", lookback=252),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


# ---------------------------------------------------------------------------
# 5. Volatility-adjusted sizing → warning
# ---------------------------------------------------------------------------


def test_volatility_sizing_prose_generates_warning():
    spec = _make_spec(
        position_sizing="Volatility-adjusted sizing: target 10% portfolio volatility.",
        max_position_pct=0.2,
    )
    result = _validator().validate(spec)
    assert any("volatility" in w.lower() for w in result.warnings)


def test_volatility_sizing_in_unsupported_features():
    spec = _make_spec(
        position_sizing="Vol-adjusted position sizes based on 20-day ATR.",
        max_position_pct=0.2,
    )
    result = _validator().validate(spec)
    assert any("volatility" in f.lower() or "vol" in f.lower() for f in result.unsupported_features)


def test_volatility_sizing_still_executable_if_signals_ok():
    """Volatility sizing prose → warning only, not error."""
    spec = _make_spec(
        position_sizing="Volatility-scaled sizing, max 20%.",
        max_position_pct=0.2,
    )
    result = _validator().validate(spec)
    assert result.executable is True


# ---------------------------------------------------------------------------
# 6. Rebalance frequency → warning for non-supported values
# ---------------------------------------------------------------------------


def test_monthly_rebalance_generates_warning():
    spec = _make_spec(rebalance_frequency="monthly")
    result = _validator().validate(spec)
    assert any("monthly" in w.lower() or "rebalance" in w.lower() for w in result.warnings)


def test_monthly_rebalance_in_unsupported_features():
    spec = _make_spec(rebalance_frequency="monthly")
    result = _validator().validate(spec)
    assert any("monthly" in f.lower() for f in result.unsupported_features)


def test_monthly_rebalance_is_warning_not_error():
    spec = _make_spec(rebalance_frequency="monthly")
    result = _validator().validate(spec)
    assert result.executable is True
    assert not any("monthly" in e.lower() for e in result.errors)


def test_weekly_rebalance_generates_warning():
    spec = _make_spec(rebalance_frequency="weekly")
    result = _validator().validate(spec)
    assert any("weekly" in w.lower() or "rebalance" in w.lower() for w in result.warnings)


def test_quarterly_rebalance_generates_warning():
    spec = _make_spec(rebalance_frequency="quarterly")
    result = _validator().validate(spec)
    assert result.executable is True
    assert any("quarterly" in w.lower() or "rebalance" in w.lower() for w in result.warnings)


def test_event_driven_rebalance_no_warning():
    spec = _make_spec(rebalance_frequency="event-driven")
    result = _validator().validate(spec)
    assert not any("rebalance" in w.lower() for w in result.warnings)


def test_event_driven_rebalance_in_supported_features():
    spec = _make_spec(rebalance_frequency="event-driven")
    result = _validator().validate(spec)
    assert any("event-driven" in f.lower() for f in result.supported_features)


def test_daily_rebalance_is_supported():
    spec = _make_spec(rebalance_frequency="daily")
    result = _validator().validate(spec)
    assert result.executable is True
    assert not any("rebalance" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# 7. Multi-symbol: executable with warning, not error
# ---------------------------------------------------------------------------


def test_multi_symbol_with_sma_crossover_is_executable():
    spec = _make_spec(universe=["SPY", "QQQ"], max_position_pct=0.5)
    result = _validator().validate(spec)
    assert result.executable is True


def test_multi_symbol_generates_warning():
    spec = _make_spec(universe=["SPY", "QQQ"], max_position_pct=0.5)
    result = _validator().validate(spec)
    assert any("multi" in w.lower() or "symbol" in w.lower() for w in result.warnings)


def test_multi_symbol_is_in_supported_features():
    """Multi-symbol IS executable — generator produces per-symbol dicts."""
    spec = _make_spec(universe=["SPY", "QQQ", "IWM"], max_position_pct=0.33)
    result = _validator().validate(spec)
    assert any("multi" in f.lower() or "symbol" in f.lower() for f in result.supported_features)


def test_single_symbol_no_multi_symbol_warning():
    spec = _make_spec(universe=["SPY"])
    result = _validator().validate(spec)
    assert not any("multi" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# 8. Stop-loss: warning only
# ---------------------------------------------------------------------------


def test_stop_loss_defined_generates_warning():
    spec = _make_spec(stop_loss_pct=-0.10)
    result = _validator().validate(spec)
    assert any("stop" in w.lower() for w in result.warnings)


def test_stop_loss_in_unsupported_features():
    spec = _make_spec(stop_loss_pct=-0.08)
    result = _validator().validate(spec)
    assert any("stop" in f.lower() for f in result.unsupported_features)


def test_stop_loss_does_not_block_execution():
    spec = _make_spec(stop_loss_pct=-0.08)
    result = _validator().validate(spec)
    assert result.executable is True


def test_no_stop_loss_no_warning():
    spec = _make_spec(stop_loss_pct=None)
    result = _validator().validate(spec)
    assert not any("stop" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# 9. Zero signals or < 2 SMA signals → not executable
# ---------------------------------------------------------------------------


def test_no_signals_not_executable():
    spec = _make_spec(signals=[])
    result = _validator().validate(spec)
    assert result.executable is False


def test_no_signals_error_mentions_signals():
    spec = _make_spec(signals=[])
    result = _validator().validate(spec)
    assert any("signal" in e.lower() for e in result.errors)


def test_single_sma_signal_not_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_single_sma_signal_error_mentions_crossover():
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
    ])
    result = _validator().validate(spec)
    assert any("crossover" in e.lower() or "two" in e.lower() or "2" in e.lower()
               for e in result.errors)


def test_three_sma_signals_is_executable():
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_20", description="20-day SMA", lookback=20),
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
        SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
    ])
    result = _validator().validate(spec)
    assert result.executable is True


# ---------------------------------------------------------------------------
# 10. EMA signal (common Claude mistake — not sma_\d+)
# ---------------------------------------------------------------------------


def test_ema_signal_not_executable():
    """ema_50 does not match sma_<n> — generator emits TODO stub."""
    spec = _make_spec(signals=[
        SignalDefinition(name="ema_50", description="50-day EMA", lookback=50),
        SignalDefinition(name="ema_200", description="200-day EMA", lookback=200),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_ema_signal_error_mentions_ema_name():
    spec = _make_spec(signals=[
        SignalDefinition(name="ema_50", description="50-day EMA", lookback=50),
    ])
    result = _validator().validate(spec)
    assert any("ema_50" in e for e in result.errors)


# ---------------------------------------------------------------------------
# 11. Serialization: to_dict / from_dict round-trip
# ---------------------------------------------------------------------------


def test_to_dict_returns_dict():
    spec = _make_spec()
    result = _validator().validate(spec)
    d = result.to_dict()
    assert isinstance(d, dict)


def test_to_dict_has_all_keys():
    spec = _make_spec()
    result = _validator().validate(spec)
    d = result.to_dict()
    assert {"executable", "errors", "warnings", "supported_features", "unsupported_features"} == set(d.keys())


def test_from_dict_round_trip_executable():
    spec = _make_spec()
    result = _validator().validate(spec)
    d = result.to_dict()
    restored = ExecutabilityValidationResult.from_dict(d)
    assert restored.executable == result.executable


def test_from_dict_round_trip_errors():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
    ])
    result = _validator().validate(spec)
    restored = ExecutabilityValidationResult.from_dict(result.to_dict())
    assert restored.errors == result.errors


def test_from_dict_round_trip_warnings():
    spec = _make_spec(stop_loss_pct=-0.10, rebalance_frequency="monthly")
    result = _validator().validate(spec)
    restored = ExecutabilityValidationResult.from_dict(result.to_dict())
    assert restored.warnings == result.warnings


def test_from_dict_round_trip_supported_features():
    spec = _make_spec()
    result = _validator().validate(spec)
    restored = ExecutabilityValidationResult.from_dict(result.to_dict())
    assert restored.supported_features == result.supported_features


def test_from_dict_round_trip_unsupported_features():
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
    ])
    result = _validator().validate(spec)
    restored = ExecutabilityValidationResult.from_dict(result.to_dict())
    assert restored.unsupported_features == result.unsupported_features


# ---------------------------------------------------------------------------
# 12. LeanBacktestRunner pre-flight: refuses LEAN when not executable
# ---------------------------------------------------------------------------


def test_lean_backtest_runner_returns_failed_for_non_executable_spec(monkeypatch):
    """LeanBacktestRunner.run() returns FAILED status without touching LEAN/Docker."""
    from src.backtesting.lean_runner import LeanBacktestRunner
    from src.backtesting.results import BacktestStatus

    runner = LeanBacktestRunner(workspace_dir=__import__("pathlib").Path("/tmp/test-lean"))

    # Monkeypatch LeanBacktestEngine to prove it is never instantiated
    lean_engine_called = []
    monkeypatch.setattr(
        "src.backtesting.lean_engine.LeanBacktestEngine.__init__",
        lambda *a, **kw: lean_engine_called.append(True),
    )

    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
    ])
    result = runner.run(spec)

    assert result.status == BacktestStatus.FAILED
    assert lean_engine_called == [], "LeanBacktestEngine must NOT be instantiated"


def test_lean_backtest_runner_error_contains_executability_detail(monkeypatch):
    from src.backtesting.lean_runner import LeanBacktestRunner

    runner = LeanBacktestRunner(workspace_dir=__import__("pathlib").Path("/tmp/test-lean"))

    spec = _make_spec(signals=[
        SignalDefinition(name="zscore_20d", description="20-day z-score", lookback=20),
    ])
    result = runner.run(spec)

    assert any("zscore_20d" in e or "Executability" in e for e in result.errors)


def test_lean_backtest_runner_passes_executable_spec_to_engine(monkeypatch):
    """For an executable spec the pre-flight check succeeds and tries to run LEAN."""
    from src.backtesting.lean_runner import LeanBacktestRunner

    runner = LeanBacktestRunner(workspace_dir=__import__("pathlib").Path("/tmp/test-lean"))

    # LeanBacktestEngine is imported lazily inside run(), so patch in its home module.
    lean_engine_called = []

    class _FakeEngine:
        def __init__(self, *a, **kw):
            lean_engine_called.append(True)

        def prepare(self, *a, **kw):
            pass

        def run(self):
            raise RuntimeError("no docker in tests")

        def collect_results(self):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr("src.backtesting.lean_engine.LeanBacktestEngine", _FakeEngine)

    spec = _make_spec()  # valid SMA crossover

    with pytest.raises(RuntimeError, match="no docker in tests"):
        runner.run(spec)

    assert lean_engine_called, "LeanBacktestEngine MUST be instantiated for executable spec"


# ---------------------------------------------------------------------------
# 13. Simulated mode behaviour: not gated by executability validator
# ---------------------------------------------------------------------------


def test_simulated_runner_executes_non_executable_spec():
    """The simulated BacktestRunner never calls StrategyExecutabilityValidator."""
    from src.cli import _build_simulated_backtest_runner
    from src.backtesting.results import BacktestStatus

    runner = _build_simulated_backtest_runner()
    spec = _make_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
    ])
    result = runner.run(spec)
    assert result.status == BacktestStatus.COMPLETED


def test_simulated_runner_returns_engine_name_simulated():
    from src.cli import _build_simulated_backtest_runner

    runner = _build_simulated_backtest_runner()
    spec = _make_spec()
    result = runner.run(spec)
    assert result.engine_name == "simulated"


# ---------------------------------------------------------------------------
# 14. CLI integration: real mode exits 1 when spec is not executable
# ---------------------------------------------------------------------------


def test_cmd_run_ai_experiment_real_mode_exits_nonzero_for_non_executable_spec(
    monkeypatch,
):
    """cmd_run_ai_experiment with real mode surfaces FAILED backtest and exits 1."""
    import argparse
    import json
    from pathlib import Path

    from src.cli import cmd_run_ai_experiment
    from src.llm.provider import LLMProvider, LLMRequest, LLMResponse

    PROJECT_ROOT = Path(__file__).parent.parent
    SAMPLE_CORPUS = PROJECT_ROOT / "examples" / "research" / "sample_corpus.json"

    _NON_EXECUTABLE_STRATEGY_JSON = json.dumps({
        "strategy_spec_candidate": {
            "hypothesis_id": "hyp-non-exec-001",
            "name": "non-executable-momentum-v1",
            "description": "Momentum strategy without SMA signals.",
            "universe": ["SPY"],
            "in_sample_start": "2015-01-05",
            "in_sample_end": "2020-12-31",
            "out_of_sample_start": "2021-01-01",
            "out_of_sample_end": "2023-12-31",
            "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
            "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
            "position_sizing": "Equal weight, max 20% per position.",
            "max_position_pct": 0.20,
            "stop_loss_pct": -0.10,
            "signals": [
                {"name": "momentum_12m", "description": "12-month return", "lookback": 252}
            ],
            "benchmark": "SPY",
            "rebalance_frequency": "monthly",
        },
        "assumptions": ["daily data available"],
        "risks": ["momentum crash"],
    })

    _HYPOTHESIS_JSON = json.dumps({
        "hypothesis": "Momentum persists over 12-month lookbacks.",
        "rationale": "Academic literature supports momentum.",
        "expected_edge": "Captures momentum premium.",
        "risks": ["regime change"],
    })

    class _NonExecProvider(LLMProvider):
        def complete(self, request: LLMRequest) -> LLMResponse:
            pt = request.metadata.get("prompt_type", "")
            if pt == "hypothesis_generation":
                return LLMResponse(content=_HYPOTHESIS_JSON, model="test")
            if pt == "strategy_generation":
                return LLMResponse(content=_NON_EXECUTABLE_STRATEGY_JSON, model="test")
            raise ValueError(f"Unknown prompt_type: {pt!r}")

    # Inject provider; real mode with a fake runner that records if called
    lean_called = []

    def fake_real_runner(args):
        from src.backtesting.lean_runner import LeanBacktestRunner
        runner = LeanBacktestRunner(workspace_dir=Path("/tmp/non-exec-test"))

        class _RecordingRunner:
            def run(self, spec):
                lean_called.append(spec.name)
                return runner.run(spec)  # pre-flight inside runner will short-circuit

        return _RecordingRunner()

    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _NonExecProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real_runner)

    args = argparse.Namespace(
        corpus_path=str(SAMPLE_CORPUS),
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        output=None,
        output_spec=None,
        benchmark_symbol=None,
        benchmark_return=None,
        backtest_mode="real",
        workspace_dir="/tmp/non-exec-test",
    )

    rc = cmd_run_ai_experiment(args)
    assert rc == 1, "real mode with non-executable spec must exit 1"


def test_cmd_run_ai_experiment_real_mode_does_not_call_lean_for_non_executable(
    monkeypatch,
):
    """LEAN engine is never instantiated when executability pre-flight fails."""
    import argparse
    import json
    from pathlib import Path

    from src.cli import cmd_run_ai_experiment
    from src.llm.provider import LLMProvider, LLMRequest, LLMResponse

    PROJECT_ROOT = Path(__file__).parent.parent
    SAMPLE_CORPUS = PROJECT_ROOT / "examples" / "research" / "sample_corpus.json"

    _BAD_JSON = json.dumps({
        "strategy_spec_candidate": {
            "hypothesis_id": "hyp-lean-skip-001",
            "name": "lean-skip-test-v1",
            "description": "Test.",
            "universe": ["SPY"],
            "in_sample_start": "2015-01-05",
            "in_sample_end": "2020-12-31",
            "out_of_sample_start": "2021-01-01",
            "out_of_sample_end": "2023-12-31",
            "entry_rules": "Buy when momentum exceeds threshold.",
            "exit_rules": "Sell when momentum falls below threshold.",
            "position_sizing": "Equal weight.",
            "max_position_pct": 0.20,
            "signals": [
                {"name": "rsi_14", "description": "14-day RSI", "lookback": 14}
            ],
            "benchmark": "SPY",
        },
        "assumptions": [],
        "risks": [],
    })

    _HYP_JSON = json.dumps({
        "hypothesis": "RSI strategy test.",
        "rationale": "Test.",
        "expected_edge": "Test.",
        "risks": [],
    })

    class _BadProvider(LLMProvider):
        def complete(self, request: LLMRequest) -> LLMResponse:
            pt = request.metadata.get("prompt_type", "")
            if pt == "hypothesis_generation":
                return LLMResponse(content=_HYP_JSON, model="test")
            return LLMResponse(content=_BAD_JSON, model="test")

    lean_engine_called = []
    original_init = __import__("src.backtesting.lean_engine", fromlist=["LeanBacktestEngine"]).LeanBacktestEngine.__init__

    def patched_init(self, *a, **kw):
        lean_engine_called.append(True)
        original_init(self, *a, **kw)

    monkeypatch.setattr(
        "src.backtesting.lean_engine.LeanBacktestEngine.__init__",
        patched_init,
    )
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _BadProvider())

    def fake_real_runner_lean(args):
        from src.backtesting.lean_runner import LeanBacktestRunner
        return LeanBacktestRunner(workspace_dir=Path("/tmp/lean-skip-test"))

    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real_runner_lean)

    args = argparse.Namespace(
        corpus_path=str(SAMPLE_CORPUS),
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        output=None,
        output_spec=None,
        benchmark_symbol=None,
        benchmark_return=None,
        backtest_mode="real",
        workspace_dir="/tmp/lean-skip-test",
    )

    cmd_run_ai_experiment(args)
    assert lean_engine_called == [], "LeanBacktestEngine must NOT be invoked"


# ---------------------------------------------------------------------------
# Phase 10E: Price-vs-SMA regime filter executability
# ---------------------------------------------------------------------------


def _make_regime_spec(**overrides) -> StrategySpec:
    """Return a single-SMA price-vs-SMA regime filter spec."""
    defaults = dict(
        hypothesis_id="hyp-regime-exec-001",
        name="spy-regime-v1",
        description="Single-SMA price-vs-SMA regime filter.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Enter long when price is above SMA_200.",
        exit_rules="Exit when price falls below SMA_200.",
        position_sizing="100% of portfolio when in position.",
        max_position_pct=1.0,
        benchmark="SPY",
        stop_loss_pct=None,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )
    defaults.update(overrides)
    return StrategySpec(**defaults)


def test_regime_filter_single_sma_is_executable():
    """One SMA signal with clear price-vs-SMA rules is now executable."""
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert result.executable is True


def test_regime_filter_single_sma_has_no_errors():
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert result.errors == []


def test_regime_filter_in_supported_features():
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert any("regime" in f.lower() for f in result.supported_features)


def test_regime_filter_supported_mentions_sma_signal_name():
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert any("sma_200" in f for f in result.supported_features)


def test_regime_filter_close_above_sma_also_detected():
    spec = _make_regime_spec(
        entry_rules="Go long when close is above the 200-day SMA.",
        exit_rules="Liquidate when close drops below the 200-day SMA.",
    )
    result = _validator().validate(spec)
    assert result.executable is True


def test_regime_filter_with_different_sma_lookback():
    spec = _make_regime_spec(
        signals=[SignalDefinition(name="sma_50", description="50-day SMA", lookback=50)],
        entry_rules="Enter when price is above SMA_50.",
        exit_rules="Exit when price closes below SMA_50.",
    )
    result = _validator().validate(spec)
    assert result.executable is True
    assert any("sma_50" in f for f in result.supported_features)


def test_single_sma_crossover_rules_still_not_executable():
    """One SMA with crossover-style rules (no 'price'/'close') is still an error."""
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_single_sma_crossover_rules_error_message_mentions_regime_filter():
    """Error message now hints at regime filter requirements."""
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
    ])
    result = _validator().validate(spec)
    error_text = " ".join(result.errors).lower()
    assert "regime" in error_text or "price above" in error_text


def test_regime_filter_no_crossover_unsupported_entry():
    """Regime filter spec does not add 'SMA crossover logic' to unsupported."""
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert not any("crossover" in f.lower() for f in result.unsupported_features)


def test_regime_filter_two_sma_crossover_unchanged():
    """Two SMA signals still produce SMA crossover (not regime filter)."""
    spec = _make_spec()  # sma_50 + sma_200, crossover entry/exit rules
    result = _validator().validate(spec)
    assert result.executable is True
    assert any("crossover" in f.lower() for f in result.supported_features)
    assert not any("regime" in f.lower() for f in result.supported_features)


def test_momentum_signal_plus_sma_with_regime_rules_not_executable():
    """Non-SMA signal error makes spec non-executable even if SMA regime rules present."""
    spec = _make_spec(
        signals=[
            SignalDefinition(name="momentum_12m", description="12m return", lookback=252),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        entry_rules="Enter when price is above SMA_200.",
        exit_rules="Exit when price falls below SMA_200.",
    )
    result = _validator().validate(spec)
    assert result.executable is False
    assert any("momentum_12m" in e for e in result.errors)


def test_regime_filter_lean_runner_passes_to_engine(monkeypatch):
    """Regime filter spec passes executability pre-flight and reaches LEAN engine."""
    from src.backtesting.lean_runner import LeanBacktestRunner

    runner = LeanBacktestRunner(workspace_dir=__import__("pathlib").Path("/tmp/test-regime"))

    lean_engine_called = []

    class _FakeEngine:
        def __init__(self, *a, **kw):
            lean_engine_called.append(True)

        def prepare(self, *a, **kw):
            pass

        def run(self):
            raise RuntimeError("no docker in tests")

        def collect_results(self):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr("src.backtesting.lean_engine.LeanBacktestEngine", _FakeEngine)

    spec = _make_regime_spec()
    import pytest as _pytest
    with _pytest.raises(RuntimeError, match="no docker in tests"):
        runner.run(spec)

    assert lean_engine_called, "LeanBacktestEngine MUST be reached for regime filter spec"


# ---------------------------------------------------------------------------
# Phase 10F: Return/momentum lookback executability
# ---------------------------------------------------------------------------


def _make_momentum_spec(**overrides) -> StrategySpec:
    """Return a single-symbol, single-return-lookback momentum spec."""
    defaults = dict(
        hypothesis_id="hyp-momentum-exec-001",
        name="spy-momentum-lookback-v1",
        description="Return/momentum lookback strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules=(
            "Enter long when the 252-day return is positive "
            "(current close above close 252 bars ago)."
        ),
        exit_rules=(
            "Exit when the 252-day return is non-positive "
            "(current close at or below close 252 bars ago)."
        ),
        position_sizing="100% of portfolio when in position.",
        max_position_pct=1.0,
        benchmark="SPY",
        stop_loss_pct=None,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="return_252", description="252-day return lookback", lookback=252),
        ],
    )
    defaults.update(overrides)
    return StrategySpec(**defaults)


def test_return_252_with_matching_rules_is_executable():
    spec = _make_momentum_spec()
    result = _validator().validate(spec)
    assert result.executable is True


def test_return_252_with_matching_rules_has_no_errors():
    spec = _make_momentum_spec()
    result = _validator().validate(spec)
    assert result.errors == []


def test_return_252_in_supported_features():
    spec = _make_momentum_spec()
    result = _validator().validate(spec)
    assert any("return_252" in f for f in result.supported_features)


def test_return_252_supported_feature_mentions_lookback():
    spec = _make_momentum_spec()
    result = _validator().validate(spec)
    features_text = " ".join(result.supported_features)
    assert "252" in features_text


def test_momentum_252_signal_is_executable():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="momentum_252", description="252-day momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert result.executable is True


def test_momentum_252_in_supported_features():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="momentum_252", description="252-day momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert any("momentum_252" in f for f in result.supported_features)


def test_return_126_with_matching_rules_is_executable():
    spec = _make_momentum_spec(
        signals=[SignalDefinition(name="return_126", description="126-day return", lookback=126)],
        entry_rules="Enter when the 126-day return is positive.",
        exit_rules="Exit when the 126-day return is negative or zero.",
    )
    result = _validator().validate(spec)
    assert result.executable is True


def test_momentum_12m_still_not_executable():
    """momentum_12m has non-integer suffix — still unsupported after Phase 10F."""
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_momentum_12m_error_mentions_signal_name():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert any("momentum_12m" in e for e in result.errors)


def test_momentum_12m_in_unsupported_features():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="momentum_12m", description="12-month momentum", lookback=252),
    ])
    result = _validator().validate(spec)
    assert any("momentum_12m" in f for f in result.unsupported_features)


def test_return_252_with_wrong_rules_not_executable():
    spec = _make_momentum_spec(
        entry_rules="Buy based on quantitative model output.",
        exit_rules="Sell based on quantitative model output.",
    )
    result = _validator().validate(spec)
    assert result.executable is False


def test_return_252_with_wrong_rules_error_mentions_signal():
    spec = _make_momentum_spec(
        entry_rules="Buy based on quantitative model output.",
        exit_rules="Sell based on quantitative model output.",
    )
    result = _validator().validate(spec)
    assert any("return_252" in e for e in result.errors)


def test_return_252_with_wrong_rules_error_mentions_direction_keywords():
    spec = _make_momentum_spec(
        entry_rules="Buy based on quantitative model output.",
        exit_rules="Sell based on quantitative model output.",
    )
    result = _validator().validate(spec)
    error_text = " ".join(result.errors).lower()
    assert "positive" in error_text or "above" in error_text or "exceeds" in error_text


def test_return_252_plus_sma_200_mixed_not_executable():
    """Mixed SMA and momentum signals are not supported in a single spec."""
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="return_252", description="252-day return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
    ])
    result = _validator().validate(spec)
    assert result.executable is False


def test_return_252_plus_sma_200_mixed_has_error_about_mixing():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="return_252", description="252-day return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
    ])
    result = _validator().validate(spec)
    assert any("mixed" in e.lower() or "not supported" in e.lower() for e in result.errors)


def test_return_252_plus_sma_200_mixed_in_unsupported():
    spec = _make_momentum_spec(signals=[
        SignalDefinition(name="return_252", description="252-day return", lookback=252),
        SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
    ])
    result = _validator().validate(spec)
    assert any("return_252" in f for f in result.unsupported_features)


def test_momentum_lean_runner_passes_to_engine(monkeypatch):
    """Momentum lookback spec passes executability and reaches LEAN engine."""
    from src.backtesting.lean_runner import LeanBacktestRunner

    runner = LeanBacktestRunner(workspace_dir=__import__("pathlib").Path("/tmp/test-momentum"))
    lean_engine_called = []

    class _FakeEngine:
        def __init__(self, *a, **kw):
            lean_engine_called.append(True)

        def prepare(self, *a, **kw):
            pass

        def run(self):
            raise RuntimeError("no docker in tests")

        def collect_results(self):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr("src.backtesting.lean_engine.LeanBacktestEngine", _FakeEngine)

    spec = _make_momentum_spec()
    import pytest as _pytest
    with _pytest.raises(RuntimeError, match="no docker in tests"):
        runner.run(spec)

    assert lean_engine_called, "LeanBacktestEngine MUST be reached for momentum spec"


def test_sma_crossover_unchanged_after_momentum_phase():
    """SMA crossover still works correctly after Phase 10F changes."""
    spec = _make_spec()
    result = _validator().validate(spec)
    assert result.executable is True
    assert any("crossover" in f.lower() for f in result.supported_features)


def test_regime_filter_unchanged_after_momentum_phase():
    """Price-vs-SMA regime filter still works correctly after Phase 10F changes."""
    spec = _make_regime_spec()
    result = _validator().validate(spec)
    assert result.executable is True
    assert any("regime" in f.lower() for f in result.supported_features)
