"""Tests for src/generators/lean.py — LeanProjectGenerator and write_lean_project."""

import ast
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.generators import GeneratedCode, LeanProjectGenerator, available_targets
from src.generators.lean import (
    _build_config_json,
    _build_lean_code,
    _detect_momentum_signals,
    _detect_sma_signals,
    _is_momentum_lookback_lean,
    _is_price_vs_sma_regime,
    _resolution_from_frequency,
    _to_algorithm_name,
    write_lean_project,
)

EXAMPLE_SPEC_PATH = Path(__file__).parent.parent / "examples" / "specs" / "spy_momentum_demo.json"


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-abc-123",
        spec_name="test-strategy-v1",
        spec_version=1,
        hypothesis_id="hyp-xyz-456",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ],
        entry_conditions=["Golden cross: buy when fast > slow"],
        exit_conditions=["Death cross: sell when fast < slow"],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=-0.08,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# _to_algorithm_name
# ---------------------------------------------------------------------------


def test_algorithm_name_hyphenated():
    assert _to_algorithm_name("spy-momentum-v1") == "SpyMomentumV1Algorithm"


def test_algorithm_name_underscored():
    assert _to_algorithm_name("sma_crossover") == "SmaCrossoverAlgorithm"


def test_algorithm_name_mixed():
    assert _to_algorithm_name("spy-momentum-demo-v1") == "SpyMomentumDemoV1Algorithm"


def test_algorithm_name_single_word():
    assert _to_algorithm_name("momentum") == "MomentumAlgorithm"


def test_algorithm_name_ends_with_algorithm():
    assert _to_algorithm_name("any-name").endswith("Algorithm")


def test_algorithm_name_no_strategy_suffix():
    assert "Strategy" not in _to_algorithm_name("test-v1")


# ---------------------------------------------------------------------------
# _detect_sma_signals
# ---------------------------------------------------------------------------


def test_detect_sma_signals_finds_sma_50():
    sigs = [SignalIR("sma_50", 50, "50-day SMA")]
    assert len(_detect_sma_signals(sigs)) == 1


def test_detect_sma_signals_finds_sma_200():
    sigs = [SignalIR("sma_200", 200, "200-day SMA")]
    assert len(_detect_sma_signals(sigs)) == 1


def test_detect_sma_signals_finds_both():
    sigs = [
        SignalIR("sma_50", 50, "50-day SMA"),
        SignalIR("sma_200", 200, "200-day SMA"),
    ]
    assert len(_detect_sma_signals(sigs)) == 2


def test_detect_sma_signals_ignores_non_sma():
    sigs = [SignalIR("rsi_14", 14, "RSI-14")]
    assert len(_detect_sma_signals(sigs)) == 0


def test_detect_sma_signals_ignores_partial_match():
    sigs = [SignalIR("sma_50_daily", 50, "daily SMA 50")]
    assert len(_detect_sma_signals(sigs)) == 0


def test_detect_sma_signals_ignores_no_underscore():
    sigs = [SignalIR("sma50", 50, "50 SMA")]
    assert len(_detect_sma_signals(sigs)) == 0


def test_detect_sma_signals_empty():
    assert _detect_sma_signals([]) == []


# ---------------------------------------------------------------------------
# _resolution_from_frequency
# ---------------------------------------------------------------------------


def test_resolution_daily():
    assert _resolution_from_frequency("daily") == "Resolution.DAILY"


def test_resolution_daily_case_insensitive():
    assert _resolution_from_frequency("Daily") == "Resolution.DAILY"


def test_resolution_minute():
    assert _resolution_from_frequency("minute") == "Resolution.MINUTE"


def test_resolution_hour():
    assert _resolution_from_frequency("hourly") == "Resolution.HOUR"


def test_resolution_unknown_defaults_to_daily():
    assert _resolution_from_frequency("quarterly") == "Resolution.DAILY"


def test_resolution_uses_uppercase_style():
    for freq in ["daily", "minute", "hourly", "tick"]:
        val = _resolution_from_frequency(freq)
        suffix = val.split(".")[1]
        assert suffix == suffix.upper(), f"Expected uppercase suffix for {freq}, got {suffix}"


# ---------------------------------------------------------------------------
# _build_config_json
# ---------------------------------------------------------------------------


def test_build_config_json_language():
    ir = _make_ir()
    cfg = _build_config_json(ir, "TestAlgorithm")
    assert cfg["algorithm-language"] == "Python"


def test_build_config_json_has_parameters():
    ir = _make_ir()
    assert "parameters" in _build_config_json(ir, "TestAlgorithm")


def test_build_config_json_has_description():
    ir = _make_ir()
    assert "description" in _build_config_json(ir, "TestAlgorithm")


def test_build_config_json_description_contains_spec_name():
    ir = _make_ir(spec_name="spy-test-v1")
    cfg = _build_config_json(ir, "SpyTestV1Algorithm")
    assert "spy-test-v1" in cfg["description"]


def test_build_config_json_is_dict():
    ir = _make_ir()
    assert isinstance(_build_config_json(ir, "TestAlgorithm"), dict)


def test_build_config_json_is_json_serializable():
    ir = _make_ir()
    raw = json.dumps(_build_config_json(ir, "TestAlgorithm"))
    assert isinstance(raw, str)


def test_build_config_json_three_fields_only():
    """Matches the lean create-project template — no extra keys."""
    ir = _make_ir()
    cfg = _build_config_json(ir, "TestAlgorithm")
    assert set(cfg.keys()) == {"algorithm-language", "parameters", "description"}


def test_build_config_json_no_algorithm_type_name():
    """algorithm-type-name is set by lean CLI at runtime, not stored in project config."""
    ir = _make_ir()
    assert "algorithm-type-name" not in _build_config_json(ir, "TestAlgorithm")


def test_build_config_json_no_algorithm_location():
    """algorithm-location is set by lean CLI at runtime, not stored in project config."""
    ir = _make_ir()
    assert "algorithm-location" not in _build_config_json(ir, "TestAlgorithm")


# ---------------------------------------------------------------------------
# _build_lean_code — lifecycle method names (snake_case)
# ---------------------------------------------------------------------------


def test_build_lean_code_uses_initialize_snake_case():
    ir = _make_ir()
    assert "def initialize(self)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_on_data_snake_case():
    ir = _make_ir()
    assert "def on_data(self" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_no_pascalcase_initialize():
    ir = _make_ir()
    assert "def Initialize(" not in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_no_pascalcase_ondata():
    ir = _make_ir()
    assert "def OnData(" not in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_set_start_date():
    ir = _make_ir(in_sample_start=date(2015, 1, 5))
    assert "self.set_start_date(2015, 1, 5)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_set_end_date():
    ir = _make_ir(in_sample_end=date(2022, 12, 30))
    assert "self.set_end_date(2022, 12, 30)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_set_cash():
    ir = _make_ir()
    assert "self.set_cash(100000)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_add_equity():
    ir = _make_ir(symbols=["SPY"])
    assert 'self.add_equity("SPY"' in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_add_equity_for_each_symbol():
    ir = _make_ir(symbols=["SPY", "QQQ"])
    code = _build_lean_code(ir, "TestAlgorithm")
    assert 'self.add_equity("SPY"' in code
    assert 'self.add_equity("QQQ"' in code


def test_build_lean_code_uses_set_benchmark():
    ir = _make_ir(benchmark="QQQ")
    assert 'self.set_benchmark("QQQ")' in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_set_holdings():
    ir = _make_ir()
    assert "self.set_holdings(" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_set_holdings_uses_max_position_pct():
    ir = _make_ir(max_position_pct=0.5)
    assert "self.set_holdings(symbol, 0.5)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_liquidate():
    ir = _make_ir()
    assert "self.liquidate(symbol)" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_uses_portfolio_lowercase():
    ir = _make_ir()
    assert "self.portfolio[symbol].Invested" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_no_uppercase_portfolio():
    ir = _make_ir()
    assert "self.Portfolio" not in _build_lean_code(ir, "TestAlgorithm")


# ---------------------------------------------------------------------------
# _build_lean_code — Resolution constants
# ---------------------------------------------------------------------------


def test_build_lean_code_uses_resolution_daily_uppercase():
    ir = _make_ir(frequency="daily")
    assert "Resolution.DAILY" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_no_resolution_daily_mixed_case():
    ir = _make_ir(frequency="daily")
    assert "Resolution.Daily" not in _build_lean_code(ir, "TestAlgorithm")


# ---------------------------------------------------------------------------
# _build_lean_code — class and imports
# ---------------------------------------------------------------------------


def test_build_lean_code_contains_class():
    ir = _make_ir(spec_name="spy-test-v1")
    code = _build_lean_code(ir, "SpyTestV1Algorithm")
    assert "class SpyTestV1Algorithm(QCAlgorithm):" in code


def test_build_lean_code_contains_algorithm_imports():
    ir = _make_ir()
    assert "from AlgorithmImports import *" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_contains_sma_factory_uppercase():
    ir = _make_ir()
    assert "self.SMA(" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_sma_indicator_names():
    ir = _make_ir()
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "self.sma_50" in code
    assert "self.sma_200" in code


def test_build_lean_code_contains_is_ready():
    ir = _make_ir()
    assert "IsReady" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_contains_current_value():
    ir = _make_ir()
    assert "Current.Value" in _build_lean_code(ir, "TestAlgorithm")


# ---------------------------------------------------------------------------
# _build_lean_code — content correctness
# ---------------------------------------------------------------------------


def test_build_lean_code_entry_conditions_as_comments():
    ir = _make_ir(entry_conditions=["Buy when golden cross"])
    assert "# Buy when golden cross" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_exit_conditions_as_comments():
    ir = _make_ir(exit_conditions=["Sell when death cross"])
    assert "# Sell when death cross" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_stop_loss_placeholder_when_set():
    ir = _make_ir(
        risk_management=RiskManagementIR(
            max_position_pct=1.0, stop_loss_pct=-0.12, max_drawdown_cutoff=None
        )
    )
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "Stop-loss" in code
    assert "TODO" in code


def test_build_lean_code_no_stop_loss_comment():
    ir = _make_ir(
        risk_management=RiskManagementIR(
            max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None
        )
    )
    assert "No stop-loss defined" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_spec_id_in_docstring():
    ir = _make_ir(spec_id="my-unique-spec-id-123")
    assert "my-unique-spec-id-123" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_no_sma_signals_has_todo():
    ir = _make_ir(signals=[SignalIR("rsi_14", 14, "RSI")])
    assert "TODO" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_one_sma_signal_has_stub():
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    assert "Only one SMA signal" in _build_lean_code(ir, "TestAlgorithm")


def test_build_lean_code_is_valid_python():
    ir = _make_ir()
    ast.parse(_build_lean_code(ir, "TestAlgorithm"))  # must not raise


# ---------------------------------------------------------------------------
# LeanProjectGenerator — class API
# ---------------------------------------------------------------------------


def test_target_name_is_lean():
    assert LeanProjectGenerator().target_name == "lean"


def test_lean_in_available_targets():
    assert "lean" in available_targets()


def test_generate_returns_generated_code():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert isinstance(gc, GeneratedCode)


def test_generate_target_is_lean():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert gc.target == "lean"


def test_generate_strategy_name_matches_ir():
    ir = _make_ir(spec_name="my-strategy-v2")
    gc = LeanProjectGenerator().generate(ir)
    assert gc.strategy_name == "my-strategy-v2"


def test_generate_source_spec_id_matches_ir():
    ir = _make_ir(spec_id="spec-id-xyz")
    gc = LeanProjectGenerator().generate(ir)
    assert gc.source_spec_id == "spec-id-xyz"


def test_generate_code_is_nonempty_str():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert isinstance(gc.code, str) and len(gc.code) > 0


def test_generate_warnings_is_list():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert isinstance(gc.warnings, list)


def test_generate_metadata_has_algorithm_name():
    ir = _make_ir(spec_name="spy-test-v1")
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["algorithm_name"] == "SpyTestV1Algorithm"


def test_generate_metadata_has_has_crossover_logic_true():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert gc.metadata["has_crossover_logic"] is True


def test_generate_metadata_has_crossover_logic_false_when_one_signal():
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_crossover_logic"] is False


def test_generate_metadata_has_sma_signal_count():
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["sma_signal_count"] == 2


def test_generate_metadata_has_config_json():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert "config_json" in gc.metadata
    assert isinstance(gc.metadata["config_json"], dict)


def test_generate_metadata_config_json_three_fields():
    gc = LeanProjectGenerator().generate(_make_ir())
    cfg = gc.metadata["config_json"]
    assert set(cfg.keys()) == {"algorithm-language", "parameters", "description"}


# ---------------------------------------------------------------------------
# LeanProjectGenerator — generated code content
# ---------------------------------------------------------------------------


def test_generated_code_contains_qcalgorithm():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert "QCAlgorithm" in gc.code


def test_generated_code_contains_add_equity():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert "add_equity" in gc.code


def test_generated_code_contains_sma():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert "self.SMA(" in gc.code


def test_generated_code_contains_set_holdings():
    gc = LeanProjectGenerator().generate(_make_ir())
    assert "set_holdings" in gc.code


def test_generated_code_is_valid_python():
    gc = LeanProjectGenerator().generate(_make_ir())
    ast.parse(gc.code)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_generate_deterministic_same_ir():
    ir = _make_ir()
    code1 = LeanProjectGenerator().generate(ir).code
    code2 = LeanProjectGenerator().generate(ir).code
    assert code1 == code2


def test_generate_deterministic_to_dict_except_generated_at():
    ir = _make_ir()
    d1 = LeanProjectGenerator().generate(ir).to_dict()
    d2 = LeanProjectGenerator().generate(ir).to_dict()
    d1.pop("generated_at")
    d2.pop("generated_at")
    assert d1 == d2


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_no_signals_produces_warning():
    ir = _make_ir(signals=[])
    gc = LeanProjectGenerator().generate(ir)
    assert any("signal" in w.lower() for w in gc.warnings)


def test_one_sma_signal_produces_crossover_warning():
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    gc = LeanProjectGenerator().generate(ir)
    assert any("crossover" in w.lower() for w in gc.warnings)


def test_non_sma_signals_produce_warning():
    # Use a truly unrecognised signal (rsi_14 is now supported — no warning expected).
    ir = _make_ir(signals=[SignalIR("custom_indicator_99", 99, "unknown")])
    gc = LeanProjectGenerator().generate(ir)
    assert len(gc.warnings) > 0


def test_two_sma_signals_no_crossover_warning():
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert not any("crossover" in w.lower() for w in gc.warnings)


def test_no_stop_loss_produces_warning():
    ir = _make_ir(
        risk_management=RiskManagementIR(
            max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None
        )
    )
    gc = LeanProjectGenerator().generate(ir)
    assert any("stop" in w.lower() for w in gc.warnings)


def test_multi_symbol_produces_warning():
    ir = _make_ir(symbols=["SPY", "QQQ"])
    gc = LeanProjectGenerator().generate(ir)
    assert any("multi" in w.lower() for w in gc.warnings)


# ---------------------------------------------------------------------------
# write_lean_project
# ---------------------------------------------------------------------------


def test_write_creates_project_directory(tmp_path):
    ir = _make_ir(spec_name="test-strat-v1")
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert project_dir.is_dir()


def test_write_project_dir_name_matches_spec_name(tmp_path):
    ir = _make_ir(spec_name="test-strat-v1")
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert project_dir.name == "test-strat-v1"


def test_write_creates_main_py(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert (project_dir / "main.py").exists()


def test_write_creates_config_json(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert (project_dir / "config.json").exists()


def test_write_creates_strategy_ir_json(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert (project_dir / "strategy_ir.json").exists()


def test_write_main_py_contains_qcalgorithm(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert "QCAlgorithm" in (project_dir / "main.py").read_text()


def test_write_main_py_matches_generated_code(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    assert (project_dir / "main.py").read_text() == gc.code


def test_write_config_json_is_valid_json(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    cfg = json.loads((project_dir / "config.json").read_text())
    assert isinstance(cfg, dict)


def test_write_config_json_three_fields_only(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    cfg = json.loads((project_dir / "config.json").read_text())
    assert set(cfg.keys()) == {"algorithm-language", "parameters", "description"}


def test_write_config_json_language(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    cfg = json.loads((project_dir / "config.json").read_text())
    assert cfg["algorithm-language"] == "Python"


def test_write_strategy_ir_json_is_valid_json(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    data = json.loads((project_dir / "strategy_ir.json").read_text())
    assert isinstance(data, dict)


def test_write_strategy_ir_json_matches_ir_to_dict(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)
    data = json.loads((project_dir / "strategy_ir.json").read_text())
    assert data == ir.to_dict()


def test_write_creates_parent_dirs(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    nested_base = tmp_path / "deep" / "nested" / "dir"
    project_dir = write_lean_project(ir, gc, nested_base)
    assert project_dir.exists()


def test_write_returns_project_path(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    result = write_lean_project(ir, gc, tmp_path)
    assert isinstance(result, Path)
    assert result.is_dir()


def test_write_idempotent(tmp_path):
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    write_lean_project(ir, gc, tmp_path)
    write_lean_project(ir, gc, tmp_path)  # second call must not raise
    assert (tmp_path / ir.spec_name / "main.py").exists()


# ---------------------------------------------------------------------------
# Integration — end-to-end with example spec
# ---------------------------------------------------------------------------


def test_integration_from_example_spec(tmp_path):
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)

    assert (project_dir / "main.py").exists()
    assert (project_dir / "config.json").exists()
    assert (project_dir / "strategy_ir.json").exists()

    code = (project_dir / "main.py").read_text()
    assert "QCAlgorithm" in code
    assert "add_equity" in code
    assert "SMA" in code
    assert "set_holdings" in code
    ast.parse(code)


def test_integration_config_json_three_fields(tmp_path):
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)

    cfg = json.loads((project_dir / "config.json").read_text())
    assert set(cfg.keys()) == {"algorithm-language", "parameters", "description"}


def test_integration_main_py_uses_snake_case_api(tmp_path):
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = LeanProjectGenerator().generate(ir)
    project_dir = write_lean_project(ir, gc, tmp_path)

    code = (project_dir / "main.py").read_text()
    assert "def initialize(self)" in code
    assert "def on_data(self" in code
    assert "set_start_date" in code
    assert "add_equity" in code
    assert "Resolution.DAILY" in code


# ---------------------------------------------------------------------------
# CLI: generate-lean-project
# ---------------------------------------------------------------------------


def test_cli_generate_lean_project_exit_zero(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert result.returncode == 0


def test_cli_output_contains_success_message(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert "LEAN project generated successfully" in result.stdout


def test_cli_output_contains_project_path(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert "spy-momentum-demo-v1" in result.stdout


def test_cli_output_mentions_main_py(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert "main.py" in result.stdout


def test_cli_output_mentions_config_json(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert "config.json" in result.stdout


def test_cli_creates_main_py_on_disk(tmp_path):
    _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert (tmp_path / "spy-momentum-demo-v1" / "main.py").exists()


def test_cli_creates_config_json_on_disk(tmp_path):
    _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert (tmp_path / "spy-momentum-demo-v1" / "config.json").exists()


def test_cli_creates_strategy_ir_json_on_disk(tmp_path):
    _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert (tmp_path / "spy-momentum-demo-v1" / "strategy_ir.json").exists()


def test_cli_no_stderr(tmp_path):
    result = _cli(
        "generate-lean-project",
        str(EXAMPLE_SPEC_PATH),
        "--output-dir", str(tmp_path),
    )
    assert result.stderr == ""


def test_cli_file_not_found_exit_one():
    result = _cli("generate-lean-project", "nonexistent/spec.json")
    assert result.returncode == 1


def test_cli_file_not_found_error_message():
    result = _cli("generate-lean-project", "nonexistent/spec.json")
    assert "Error" in result.stderr


# ---------------------------------------------------------------------------
# Phase 10E: Price-vs-SMA regime filter — detection and code generation
# ---------------------------------------------------------------------------


def _make_regime_ir(**overrides) -> StrategyIR:
    """Return a single-symbol, single-SMA regime filter IR."""
    defaults = dict(
        spec_id="spec-regime-001",
        spec_name="spy-regime-v1",
        spec_version=1,
        hypothesis_id="hyp-regime-001",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[SignalIR(name="sma_200", lookback=200, description="200-day SMA")],
        entry_conditions=["Enter when price is above SMA_200"],
        exit_conditions=["Exit when price falls below SMA_200"],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=None,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


# --- _is_price_vs_sma_regime detection ---

def test_regime_detected_with_price_above_sma():
    assert _is_price_vs_sma_regime(
        ["Enter when price is above SMA_200"],
        ["Exit when price falls below SMA_200"],
    ) is True


def test_regime_detected_with_close_above_sma():
    assert _is_price_vs_sma_regime(
        ["Go long when close is above the 200-day SMA"],
        ["Liquidate when close drops below the 200-day SMA"],
    ) is True


def test_regime_detected_mixed_price_and_close():
    assert _is_price_vs_sma_regime(
        ["Enter long when price is above SMA regime"],
        ["Exit when close crosses below the SMA"],
    ) is True


def test_regime_not_detected_for_golden_cross_entry():
    assert _is_price_vs_sma_regime(
        ["Golden cross: buy when fast > slow"],
        ["Death cross: sell when fast < slow"],
    ) is False


def test_regime_not_detected_for_sma_above_sma():
    assert _is_price_vs_sma_regime(
        ["Buy when 50-day SMA crosses above 200-day SMA"],
        ["Sell when 50-day SMA crosses below 200-day SMA"],
    ) is False


def test_regime_not_detected_when_no_above_in_entry():
    assert _is_price_vs_sma_regime(
        ["Buy when RSI oversold"],
        ["Sell when price drops below SMA"],
    ) is False


def test_regime_not_detected_when_no_below_in_exit():
    assert _is_price_vs_sma_regime(
        ["Enter when price is above SMA_200"],
        ["Exit on death cross"],
    ) is False


def test_regime_not_detected_for_empty_lists():
    assert _is_price_vs_sma_regime([], []) is False


def test_regime_not_detected_for_above_without_price_close():
    assert _is_price_vs_sma_regime(
        ["Buy when above the 52-week high"],
        ["Sell when below the 52-week low"],
    ) is False


# --- Generated code for regime filter ---

def test_regime_filter_code_contains_price_greater_than_sma():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "price > sma_value" in code


def test_regime_filter_code_contains_price_less_than_sma():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "price < sma_value" in code


def test_regime_filter_code_reads_close_price():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "data[symbol].Close" in code


def test_regime_filter_code_reads_sma_current_value():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "sma_200.Current.Value" in code


def test_regime_filter_code_uses_set_holdings():
    ir = _make_regime_ir(max_position_pct=0.9)
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "self.set_holdings(symbol, 0.9)" in code


def test_regime_filter_code_uses_liquidate():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "self.liquidate(symbol)" in code


def test_regime_filter_code_has_no_todo_stub():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "Only one SMA signal" not in code
    assert "TODO: Implement entry/exit using self.sma_200" not in code


def test_regime_filter_code_is_valid_python():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    ast.parse(code)  # must not raise


def test_regime_filter_entry_condition_as_comment():
    ir = _make_regime_ir(entry_conditions=["Enter when price is above SMA_200"])
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "# Enter when price is above SMA_200" in code


def test_regime_filter_exit_condition_as_comment():
    ir = _make_regime_ir(exit_conditions=["Exit when price falls below SMA_200"])
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "# Exit when price falls below SMA_200" in code


# --- Non-regime single-SMA still produces stub ---

def test_non_regime_one_sma_still_generates_stub():
    """Single SMA without regime-filter rules still emits the TODO stub."""
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "Only one SMA signal" in code


def test_non_regime_one_sma_has_todo():
    ir = _make_ir(signals=[SignalIR("sma_200", 200, "200-day SMA")])
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "TODO" in code


# --- Crossover logic unchanged ---

def test_two_sma_crossover_generates_fast_slow_logic():
    ir = _make_ir()
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "fast > slow" in code
    assert "fast < slow" in code


def test_two_sma_crossover_no_price_variable():
    """Crossover code does not reference a 'price' variable (only fast/slow SMAs)."""
    ir = _make_ir()
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "price = data[symbol].Close" not in code


# --- Warnings ---

def test_regime_filter_no_crossover_warning():
    ir = _make_regime_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert not any("crossover" in w.lower() for w in gc.warnings)


def test_non_regime_one_sma_still_produces_crossover_warning():
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    gc = LeanProjectGenerator().generate(ir)
    assert any("crossover" in w.lower() for w in gc.warnings)


# --- Metadata ---

def test_regime_metadata_has_regime_filter_logic_true():
    ir = _make_regime_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_regime_filter_logic"] is True


def test_crossover_metadata_has_regime_filter_logic_false():
    ir = _make_ir()  # two SMA signals → crossover
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_regime_filter_logic"] is False


def test_non_regime_one_sma_metadata_has_regime_flag_false():
    ir = _make_ir(signals=[SignalIR("sma_50", 50, "50-day SMA")])
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_regime_filter_logic"] is False


def test_crossover_metadata_has_crossover_logic_true():
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_crossover_logic"] is True


def test_regime_filter_metadata_has_crossover_logic_false():
    ir = _make_regime_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_crossover_logic"] is False


# ---------------------------------------------------------------------------
# Phase 10F: Return/Momentum Lookback — helper, detection, code, metadata
# ---------------------------------------------------------------------------


def _make_momentum_ir(**overrides) -> StrategyIR:
    """Return a single-symbol, single-return-lookback momentum IR."""
    defaults = dict(
        spec_id="spec-momentum-001",
        spec_name="spy-momentum-lookback-v1",
        spec_version=1,
        hypothesis_id="hyp-momentum-001",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[SignalIR(name="return_252", lookback=252, description="252-day return lookback")],
        entry_conditions=["Enter when the 252-day return is positive (current close above close 252 bars ago)"],
        exit_conditions=["Exit when the 252-day return is non-positive (current close at or below close 252 bars ago)"],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=None,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


# --- _detect_momentum_signals ---


def test_detect_momentum_signals_finds_return_252():
    sigs = [SignalIR("return_252", 252, "252-day return")]
    assert len(_detect_momentum_signals(sigs)) == 1


def test_detect_momentum_signals_finds_momentum_252():
    sigs = [SignalIR("momentum_252", 252, "252-day momentum")]
    assert len(_detect_momentum_signals(sigs)) == 1


def test_detect_momentum_signals_does_not_find_momentum_12m():
    """momentum_12m has non-integer suffix — does not match ^(return|momentum)_<n>$."""
    sigs = [SignalIR("momentum_12m", 252, "12-month momentum")]
    assert len(_detect_momentum_signals(sigs)) == 0


def test_detect_momentum_signals_does_not_find_sma():
    sigs = [SignalIR("sma_50", 50, "50-day SMA"), SignalIR("sma_200", 200, "200-day SMA")]
    assert len(_detect_momentum_signals(sigs)) == 0


def test_detect_momentum_signals_empty():
    assert _detect_momentum_signals([]) == []


def test_detect_momentum_signals_finds_multiple():
    sigs = [
        SignalIR("return_126", 126, "126-day return"),
        SignalIR("momentum_252", 252, "252-day momentum"),
    ]
    assert len(_detect_momentum_signals(sigs)) == 2


def test_detect_momentum_signals_does_not_find_rsi():
    sigs = [SignalIR("rsi_14", 14, "RSI-14")]
    assert len(_detect_momentum_signals(sigs)) == 0


# --- _is_momentum_lookback_lean ---


def test_momentum_lookback_lean_detected_positive_return():
    assert _is_momentum_lookback_lean(
        ["Enter when the 252-day return is positive"],
        ["Exit when the 252-day return is non-positive"],
    ) is True


def test_momentum_lookback_lean_detected_above_below():
    assert _is_momentum_lookback_lean(
        ["Enter when current close is above close 252 bars ago"],
        ["Exit when current close is below or equal to close 252 bars ago"],
    ) is True


def test_momentum_lookback_lean_detected_exceeds_zero():
    assert _is_momentum_lookback_lean(
        ["Enter when 12-month return exceeds zero"],
        ["Exit when return is zero or negative"],
    ) is True


def test_momentum_lookback_lean_detected_greater_equal():
    assert _is_momentum_lookback_lean(
        ["Buy when return is greater than zero"],
        ["Sell when return equals zero or falls below"],
    ) is True


def test_momentum_lookback_lean_not_detected_for_golden_cross():
    assert _is_momentum_lookback_lean(
        ["Golden cross: buy when fast > slow"],
        ["Death cross: sell when fast < slow"],
    ) is False


def test_momentum_lookback_lean_not_detected_for_empty():
    assert _is_momentum_lookback_lean([], []) is False


def test_momentum_lookback_lean_not_detected_missing_entry_keyword():
    assert _is_momentum_lookback_lean(
        ["Buy based on quantitative model"],
        ["Sell when return is negative"],
    ) is False


def test_momentum_lookback_lean_not_detected_missing_exit_keyword():
    assert _is_momentum_lookback_lean(
        ["Enter when return is positive"],
        ["Exit on signal"],
    ) is False


# --- Generated LEAN code for momentum lookback ---


def test_momentum_code_contains_rolling_window():
    ir = _make_momentum_ir()
    assert "RollingWindow[float]" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_window_size_is_lookback_plus_one():
    ir = _make_momentum_ir(signals=[SignalIR("return_252", 252, "252-day return")])
    assert "RollingWindow[float](253)" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_contains_window_add():
    ir = _make_momentum_ir()
    assert "return_252_window.Add(data[symbol].Close)" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_contains_current_close_gt_lookback():
    ir = _make_momentum_ir()
    assert "current_close > lookback_close" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_contains_current_close_leq_lookback():
    ir = _make_momentum_ir()
    assert "current_close <= lookback_close" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_contains_is_ready():
    ir = _make_momentum_ir()
    assert "IsReady" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_uses_set_holdings():
    ir = _make_momentum_ir(max_position_pct=0.8)
    assert "self.set_holdings(symbol, 0.8)" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_uses_liquidate():
    ir = _make_momentum_ir()
    assert "self.liquidate(symbol)" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_has_no_todo_stub():
    ir = _make_momentum_ir()
    assert "TODO" not in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_references_window_index_zero():
    ir = _make_momentum_ir()
    assert "return_252_window[0]" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_references_window_lookback_index():
    ir = _make_momentum_ir(signals=[SignalIR("return_252", 252, "252-day return")])
    assert "return_252_window[252]" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_is_valid_python():
    ir = _make_momentum_ir()
    ast.parse(_build_lean_code(ir, "TestAlgorithm"))


def test_momentum_code_entry_condition_as_comment():
    ir = _make_momentum_ir(entry_conditions=["Enter when 252-day return is positive"])
    assert "# Enter when 252-day return is positive" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_code_exit_condition_as_comment():
    ir = _make_momentum_ir(exit_conditions=["Exit when 252-day return is non-positive"])
    assert "# Exit when 252-day return is non-positive" in _build_lean_code(ir, "TestAlgorithm")


def test_momentum_signal_name_generates_named_window():
    ir = _make_momentum_ir(signals=[SignalIR("momentum_252", 252, "252-day momentum")])
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "momentum_252_window" in code
    assert "RollingWindow[float](253)" in code


def test_momentum_code_short_lookback_window():
    ir = _make_momentum_ir(signals=[SignalIR("return_20", 20, "20-day return")])
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "RollingWindow[float](21)" in code
    assert "return_20_window[20]" in code


# --- Crossover and regime unchanged ---


def test_crossover_unchanged_after_momentum_phase():
    ir = _make_ir()
    code = _build_lean_code(ir, "TestAlgorithm")
    assert "fast > slow" in code
    assert "fast < slow" in code


def test_regime_filter_unchanged_after_momentum_phase():
    ir = _make_regime_ir()
    code = _build_lean_code(ir, "SpyRegimeV1Algorithm")
    assert "price > sma_value" in code
    assert "price < sma_value" in code


# --- Warnings ---


def test_momentum_spec_no_sma_warning():
    """Valid momentum spec does not warn about missing SMA signals."""
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert not any("sma" in w.lower() for w in gc.warnings)


def test_non_momentum_non_sma_still_warns():
    # Use a truly unrecognised signal (rsi_14 is now supported — no warning expected).
    ir = _make_ir(signals=[SignalIR("custom_indicator_99", 99, "unknown")])
    gc = LeanProjectGenerator().generate(ir)
    assert len(gc.warnings) > 0


# --- Metadata ---


def test_momentum_metadata_has_momentum_logic_true():
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_momentum_logic"] is True


def test_momentum_metadata_has_momentum_signal_count_one():
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["momentum_signal_count"] == 1


def test_crossover_metadata_has_momentum_logic_false():
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_momentum_logic"] is False


def test_crossover_metadata_momentum_signal_count_zero():
    ir = _make_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["momentum_signal_count"] == 0


def test_regime_metadata_has_momentum_logic_false():
    ir = _make_regime_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_momentum_logic"] is False


def test_momentum_metadata_has_regime_filter_logic_false():
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_regime_filter_logic"] is False


def test_momentum_metadata_has_crossover_logic_false():
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    assert gc.metadata["has_crossover_logic"] is False


def test_momentum_generated_code_is_valid_python_via_generator():
    ir = _make_momentum_ir()
    gc = LeanProjectGenerator().generate(ir)
    ast.parse(gc.code)
