"""Tests for src/generators/ — GeneratedCode, BaseGenerator, PythonTemplateGenerator."""

import ast
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.generators import (
    GeneratedCode,
    PythonTemplateGenerator,
    available_targets,
    get_generator,
)
from src.generators.base import BaseGenerator
from src.generators.python_template import _to_class_name

EXAMPLE_SPEC_PATH = Path(__file__).parent.parent / "examples" / "specs" / "spy_momentum_demo.json"


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-test-xyz",
        spec_name="test-strategy-v1",
        spec_version=1,
        hypothesis_id="hyp-test-abc",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ],
        entry_conditions=["Buy on golden cross", "Execute at next open"],
        exit_conditions=["Sell on death cross", "Execute at next open"],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=-0.08,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


def _make_generated_code(**overrides) -> GeneratedCode:
    defaults = dict(
        target="python_template",
        strategy_name="test-strategy-v1",
        source_spec_id="spec-abc",
        generated_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        code="# generated code",
        warnings=["a warning"],
        metadata={"class_name": "TestStrategyV1Strategy"},
    )
    defaults.update(overrides)
    return GeneratedCode(**defaults)


# ---------------------------------------------------------------------------
# _to_class_name helper
# ---------------------------------------------------------------------------


def test_class_name_hyphenated():
    assert _to_class_name("spy-momentum-v1") == "SpyMomentumV1Strategy"


def test_class_name_underscored():
    assert _to_class_name("sma_crossover") == "SmaCrossoverStrategy"


def test_class_name_mixed():
    assert _to_class_name("spy-momentum-demo-v1") == "SpyMomentumDemoV1Strategy"


def test_class_name_single_word():
    assert _to_class_name("momentum") == "MomentumStrategy"


def test_class_name_with_numbers():
    assert _to_class_name("sma-50-200-v1") == "Sma50200V1Strategy"


# ---------------------------------------------------------------------------
# GeneratedCode — construction and to_dict
# ---------------------------------------------------------------------------


def test_generated_code_to_dict_returns_dict():
    gc = _make_generated_code()
    assert isinstance(gc.to_dict(), dict)


def test_generated_code_to_dict_has_all_keys():
    d = _make_generated_code().to_dict()
    for key in ("target", "strategy_name", "source_spec_id", "generated_at", "code", "warnings", "metadata"):
        assert key in d, f"Missing key: {key}"


def test_generated_code_to_dict_target():
    gc = _make_generated_code(target="lean")
    assert gc.to_dict()["target"] == "lean"


def test_generated_code_to_dict_code():
    gc = _make_generated_code(code="# hello")
    assert gc.to_dict()["code"] == "# hello"


def test_generated_code_to_dict_warnings_is_list():
    gc = _make_generated_code(warnings=["w1", "w2"])
    assert gc.to_dict()["warnings"] == ["w1", "w2"]


def test_generated_code_to_dict_metadata_is_dict():
    gc = _make_generated_code(metadata={"k": "v"})
    assert gc.to_dict()["metadata"] == {"k": "v"}


def test_generated_code_to_dict_generated_at_is_iso_string():
    gc = _make_generated_code()
    ts = gc.to_dict()["generated_at"]
    assert isinstance(ts, str)
    datetime.fromisoformat(ts)  # must not raise


def test_generated_code_to_dict_is_json_serializable():
    gc = _make_generated_code()
    raw = json.dumps(gc.to_dict())
    assert isinstance(raw, str)


# ---------------------------------------------------------------------------
# GeneratedCode — from_dict roundtrip
# ---------------------------------------------------------------------------


def test_generated_code_from_dict_returns_generated_code():
    gc = _make_generated_code()
    restored = GeneratedCode.from_dict(gc.to_dict())
    assert isinstance(restored, GeneratedCode)


def test_generated_code_from_dict_preserves_target():
    gc = _make_generated_code(target="lean")
    assert GeneratedCode.from_dict(gc.to_dict()).target == "lean"


def test_generated_code_from_dict_preserves_code():
    gc = _make_generated_code(code="# test code\nclass Foo: pass")
    assert GeneratedCode.from_dict(gc.to_dict()).code == gc.code


def test_generated_code_from_dict_preserves_warnings():
    gc = _make_generated_code(warnings=["warn1", "warn2"])
    assert GeneratedCode.from_dict(gc.to_dict()).warnings == ["warn1", "warn2"]


def test_generated_code_from_dict_preserves_generated_at():
    gc = _make_generated_code()
    restored = GeneratedCode.from_dict(gc.to_dict())
    assert restored.generated_at == gc.generated_at


def test_generated_code_full_roundtrip():
    gc = _make_generated_code()
    restored = GeneratedCode.from_dict(gc.to_dict())
    assert restored.to_dict() == gc.to_dict()


# ---------------------------------------------------------------------------
# BaseGenerator — abstract interface
# ---------------------------------------------------------------------------


def test_base_generator_is_abstract():
    with pytest.raises(TypeError):
        BaseGenerator()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Registry — get_generator / available_targets
# ---------------------------------------------------------------------------


def test_available_targets_returns_list():
    assert isinstance(available_targets(), list)


def test_python_template_in_available_targets():
    assert "python_template" in available_targets()


def test_get_generator_python_template():
    gen = get_generator("python_template")
    assert isinstance(gen, PythonTemplateGenerator)


def test_get_generator_unknown_raises_value_error():
    with pytest.raises(ValueError, match="Unknown generator target"):
        get_generator("nonexistent_target")


def test_get_generator_error_lists_available():
    with pytest.raises(ValueError, match="python_template"):
        get_generator("bad_target")


# ---------------------------------------------------------------------------
# PythonTemplateGenerator — target_name
# ---------------------------------------------------------------------------


def test_target_name_is_python_template():
    assert PythonTemplateGenerator().target_name == "python_template"


# ---------------------------------------------------------------------------
# PythonTemplateGenerator.generate() — return type and fields
# ---------------------------------------------------------------------------


def test_generate_returns_generated_code():
    ir = _make_ir()
    gc = PythonTemplateGenerator().generate(ir)
    assert isinstance(gc, GeneratedCode)


def test_generate_target_is_python_template():
    ir = _make_ir()
    gc = PythonTemplateGenerator().generate(ir)
    assert gc.target == "python_template"


def test_generate_strategy_name_matches_ir():
    ir = _make_ir(spec_name="my-strategy-v2")
    gc = PythonTemplateGenerator().generate(ir)
    assert gc.strategy_name == "my-strategy-v2"


def test_generate_source_spec_id_matches_ir():
    ir = _make_ir(spec_id="spec-id-xyz")
    gc = PythonTemplateGenerator().generate(ir)
    assert gc.source_spec_id == "spec-id-xyz"


def test_generate_code_is_str():
    ir = _make_ir()
    assert isinstance(PythonTemplateGenerator().generate(ir).code, str)


def test_generate_code_is_nonempty():
    ir = _make_ir()
    assert len(PythonTemplateGenerator().generate(ir).code) > 0


def test_generate_warnings_is_list():
    ir = _make_ir()
    assert isinstance(PythonTemplateGenerator().generate(ir).warnings, list)


def test_generate_metadata_has_class_name():
    ir = _make_ir(spec_name="spy-test-v1")
    gc = PythonTemplateGenerator().generate(ir)
    assert gc.metadata["class_name"] == "SpyTestV1Strategy"


def test_generate_metadata_has_signal_count():
    ir = _make_ir()
    gc = PythonTemplateGenerator().generate(ir)
    assert gc.metadata["signal_count"] == len(ir.signals)


# ---------------------------------------------------------------------------
# PythonTemplateGenerator — generated code content
# ---------------------------------------------------------------------------


def test_code_is_valid_python():
    ir = _make_ir()
    code = PythonTemplateGenerator().generate(ir).code
    ast.parse(code)  # raises SyntaxError if invalid


def test_code_contains_class_definition():
    ir = _make_ir(spec_name="spy-test-v1")
    code = PythonTemplateGenerator().generate(ir).code
    assert "class SpyTestV1Strategy:" in code


def test_code_contains_strategy_name_in_header():
    ir = _make_ir(spec_name="spy-test-v1")
    code = PythonTemplateGenerator().generate(ir).code
    assert "spy-test-v1" in code


def test_code_contains_symbols():
    ir = _make_ir(symbols=["AAPL", "MSFT"])
    code = PythonTemplateGenerator().generate(ir).code
    assert "AAPL" in code
    assert "MSFT" in code


def test_code_contains_benchmark():
    ir = _make_ir(benchmark="QQQ")
    code = PythonTemplateGenerator().generate(ir).code
    assert "QQQ" in code


def test_code_contains_frequency():
    ir = _make_ir(frequency="weekly")
    code = PythonTemplateGenerator().generate(ir).code
    assert "weekly" in code


def test_code_contains_entry_conditions():
    ir = _make_ir(entry_conditions=["My entry rule here"])
    code = PythonTemplateGenerator().generate(ir).code
    assert "My entry rule here" in code


def test_code_contains_exit_conditions():
    ir = _make_ir(exit_conditions=["My exit rule here"])
    code = PythonTemplateGenerator().generate(ir).code
    assert "My exit rule here" in code


def test_code_contains_signal_names():
    ir = _make_ir(signals=[
        SignalIR(name="rsi_14", lookback=14, description="RSI-14"),
    ])
    code = PythonTemplateGenerator().generate(ir).code
    assert "rsi_14" in code


def test_code_contains_initialize():
    ir = _make_ir()
    assert "def initialize" in PythonTemplateGenerator().generate(ir).code


def test_code_contains_should_enter():
    ir = _make_ir()
    assert "def should_enter" in PythonTemplateGenerator().generate(ir).code


def test_code_contains_should_exit():
    ir = _make_ir()
    assert "def should_exit" in PythonTemplateGenerator().generate(ir).code


def test_code_contains_size_position():
    ir = _make_ir()
    assert "def size_position" in PythonTemplateGenerator().generate(ir).code


def test_code_contains_apply_risk_management():
    ir = _make_ir()
    assert "def apply_risk_management" in PythonTemplateGenerator().generate(ir).code


def test_code_contains_raise_not_implemented():
    ir = _make_ir()
    code = PythonTemplateGenerator().generate(ir).code
    assert "raise NotImplementedError" in code


def test_code_contains_spec_id_in_metadata_dict():
    ir = _make_ir(spec_id="my-unique-spec-id")
    code = PythonTemplateGenerator().generate(ir).code
    assert "my-unique-spec-id" in code


def test_code_contains_stop_loss_value():
    ir = _make_ir(risk_management=RiskManagementIR(
        max_position_pct=1.0, stop_loss_pct=-0.15, max_drawdown_cutoff=None
    ))
    code = PythonTemplateGenerator().generate(ir).code
    assert "-15.0%" in code or "-0.15" in code


def test_code_stop_loss_none_shown():
    ir = _make_ir(risk_management=RiskManagementIR(
        max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None
    ))
    code = PythonTemplateGenerator().generate(ir).code
    assert "none" in code.lower()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_generate_deterministic_same_ir():
    ir = _make_ir()
    code1 = PythonTemplateGenerator().generate(ir).code
    code2 = PythonTemplateGenerator().generate(ir).code
    assert code1 == code2


def test_generate_deterministic_to_dict_except_generated_at():
    ir = _make_ir()
    gc1 = PythonTemplateGenerator().generate(ir)
    gc2 = PythonTemplateGenerator().generate(ir)
    d1 = gc1.to_dict()
    d2 = gc2.to_dict()
    d1.pop("generated_at")
    d2.pop("generated_at")
    assert d1 == d2


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_no_signals_produces_warning():
    ir = _make_ir(signals=[])
    gc = PythonTemplateGenerator().generate(ir)
    assert any("signal" in w.lower() for w in gc.warnings)


def test_no_stop_loss_produces_warning():
    ir = _make_ir(risk_management=RiskManagementIR(
        max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None
    ))
    gc = PythonTemplateGenerator().generate(ir)
    assert any("stop" in w.lower() for w in gc.warnings)


def test_signals_present_no_signal_warning():
    ir = _make_ir()
    gc = PythonTemplateGenerator().generate(ir)
    assert not any("signal" in w.lower() for w in gc.warnings)


def test_stop_loss_set_no_stop_warning():
    ir = _make_ir()  # stop_loss_pct=-0.08 by default
    gc = PythonTemplateGenerator().generate(ir)
    assert not any("stop" in w.lower() for w in gc.warnings)


def test_both_missing_two_warnings():
    ir = _make_ir(
        signals=[],
        risk_management=RiskManagementIR(
            max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None
        ),
    )
    gc = PythonTemplateGenerator().generate(ir)
    assert len(gc.warnings) == 2


# ---------------------------------------------------------------------------
# Integration: generate from example spec file
# ---------------------------------------------------------------------------


def test_generate_from_example_spec():
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = PythonTemplateGenerator().generate(ir)

    assert gc.target == "python_template"
    assert gc.strategy_name == "spy-momentum-demo-v1"
    assert len(gc.code) > 0
    ast.parse(gc.code)  # syntactically valid Python


def test_example_spec_code_roundtrip():
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = PythonTemplateGenerator().generate(ir)
    restored = GeneratedCode.from_dict(gc.to_dict())
    assert restored.code == gc.code
    assert restored.target == gc.target
