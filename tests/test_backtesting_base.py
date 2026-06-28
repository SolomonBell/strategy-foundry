"""Tests for src/backtesting/ — BacktestStatus, BacktestExecutionResult,
BacktestEngine, PythonTemplateEngine, BacktestRegistry, and CLI."""

import json
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from src.backtesting import (
    BacktestEngine,
    BacktestExecutionResult,
    BacktestRegistry,
    BacktestStatus,
    PythonTemplateEngine,
    available_engines,
    get_engine,
)
from src.backtesting.base import BacktestEngine as BacktestEngineBase
from src.backtesting.registry import _BUILTIN_ENGINES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(**overrides) -> BacktestExecutionResult:
    defaults = dict(
        engine_name="python_template",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        start_time=datetime(2026, 6, 27, 10, 0, 0, tzinfo=timezone.utc),
        end_time=datetime(2026, 6, 27, 10, 5, 0, tzinfo=timezone.utc),
        stdout="Run complete.",
        stderr="",
        artifacts={"equity_curve": "results/curve.csv"},
        metrics={"sharpe_ratio": 0.81, "max_drawdown": -0.15},
        warnings=["Lookback window shorter than in-sample period."],
        errors=[],
    )
    defaults.update(overrides)
    return BacktestExecutionResult(**defaults)


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# BacktestStatus — enum shape
# ---------------------------------------------------------------------------


def test_status_is_str_enum():
    assert isinstance(BacktestStatus.PENDING, str)


def test_status_pending_value():
    assert BacktestStatus.PENDING.value == "pending"


def test_status_running_value():
    assert BacktestStatus.RUNNING.value == "running"


def test_status_completed_value():
    assert BacktestStatus.COMPLETED.value == "completed"


def test_status_failed_value():
    assert BacktestStatus.FAILED.value == "failed"


def test_status_cancelled_value():
    assert BacktestStatus.CANCELLED.value == "cancelled"


def test_status_round_trips_from_string():
    for member in BacktestStatus:
        assert BacktestStatus(member.value) == member


def test_status_five_members():
    assert len(BacktestStatus) == 5


# ---------------------------------------------------------------------------
# BacktestExecutionResult — construction
# ---------------------------------------------------------------------------


def test_result_construction_required_only():
    r = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="spy-v1",
        status=BacktestStatus.PENDING,
    )
    assert r.engine_name == "lean"
    assert r.strategy_name == "spy-v1"
    assert r.status == BacktestStatus.PENDING
    assert r.start_time is None
    assert r.end_time is None
    assert r.stdout == ""
    assert r.stderr == ""
    assert r.artifacts == {}
    assert r.metrics == {}
    assert r.warnings == []
    assert r.errors == []


def test_result_construction_all_fields():
    r = _make_result()
    assert r.engine_name == "python_template"
    assert r.status == BacktestStatus.COMPLETED
    assert r.metrics["sharpe_ratio"] == 0.81


# ---------------------------------------------------------------------------
# BacktestExecutionResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_returns_dict():
    assert isinstance(_make_result().to_dict(), dict)


def test_to_dict_has_all_keys():
    d = _make_result().to_dict()
    expected = {
        "engine_name", "strategy_name", "status", "start_time", "end_time",
        "stdout", "stderr", "artifacts", "metrics", "warnings", "errors",
    }
    assert expected <= d.keys()


def test_to_dict_status_is_string():
    d = _make_result().to_dict()
    assert isinstance(d["status"], str)
    assert d["status"] == "completed"


def test_to_dict_start_time_is_iso_string():
    d = _make_result().to_dict()
    assert isinstance(d["start_time"], str)
    datetime.fromisoformat(d["start_time"])  # must not raise


def test_to_dict_end_time_is_iso_string():
    d = _make_result().to_dict()
    assert isinstance(d["end_time"], str)
    datetime.fromisoformat(d["end_time"])  # must not raise


def test_to_dict_none_start_time():
    r = _make_result(start_time=None)
    assert r.to_dict()["start_time"] is None


def test_to_dict_none_end_time():
    r = _make_result(end_time=None)
    assert r.to_dict()["end_time"] is None


def test_to_dict_artifacts_is_dict():
    d = _make_result().to_dict()
    assert isinstance(d["artifacts"], dict)


def test_to_dict_metrics_is_dict():
    d = _make_result().to_dict()
    assert isinstance(d["metrics"], dict)


def test_to_dict_warnings_is_list():
    d = _make_result().to_dict()
    assert isinstance(d["warnings"], list)


def test_to_dict_errors_is_list():
    d = _make_result().to_dict()
    assert isinstance(d["errors"], list)


def test_to_dict_is_json_serializable():
    raw = json.dumps(_make_result().to_dict())
    assert isinstance(raw, str)


def test_to_dict_failed_status():
    r = _make_result(status=BacktestStatus.FAILED, errors=["data missing"])
    assert r.to_dict()["status"] == "failed"
    assert r.to_dict()["errors"] == ["data missing"]


# ---------------------------------------------------------------------------
# BacktestExecutionResult — from_dict / round-trip
# ---------------------------------------------------------------------------


def test_from_dict_returns_result():
    r = BacktestExecutionResult.from_dict(_make_result().to_dict())
    assert isinstance(r, BacktestExecutionResult)


def test_from_dict_preserves_engine_name():
    r = BacktestExecutionResult.from_dict(_make_result(engine_name="lean").to_dict())
    assert r.engine_name == "lean"


def test_from_dict_preserves_status():
    r = BacktestExecutionResult.from_dict(_make_result(status=BacktestStatus.FAILED).to_dict())
    assert r.status == BacktestStatus.FAILED


def test_from_dict_preserves_start_time():
    orig = _make_result()
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.start_time == orig.start_time


def test_from_dict_preserves_end_time():
    orig = _make_result()
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.end_time == orig.end_time


def test_from_dict_none_timestamps():
    r = BacktestExecutionResult.from_dict(
        _make_result(start_time=None, end_time=None).to_dict()
    )
    assert r.start_time is None
    assert r.end_time is None


def test_from_dict_preserves_metrics():
    orig = _make_result(metrics={"sharpe": 1.2, "drawdown": -0.1})
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.metrics == {"sharpe": 1.2, "drawdown": -0.1}


def test_from_dict_preserves_artifacts():
    orig = _make_result(artifacts={"log": "/tmp/log.txt"})
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.artifacts == {"log": "/tmp/log.txt"}


def test_from_dict_preserves_warnings():
    orig = _make_result(warnings=["w1", "w2"])
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.warnings == ["w1", "w2"]


def test_from_dict_preserves_errors():
    orig = _make_result(errors=["bad data"])
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.errors == ["bad data"]


def test_full_roundtrip():
    orig = _make_result()
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.to_dict() == orig.to_dict()


def test_minimal_roundtrip():
    orig = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="spy",
        status=BacktestStatus.PENDING,
    )
    restored = BacktestExecutionResult.from_dict(orig.to_dict())
    assert restored.to_dict() == orig.to_dict()


# ---------------------------------------------------------------------------
# BacktestEngine — abstract interface
# ---------------------------------------------------------------------------


def test_engine_is_abstract():
    with pytest.raises(TypeError):
        BacktestEngineBase()  # type: ignore[abstract]


def test_engine_cannot_instantiate_missing_methods():
    class Incomplete(BacktestEngine):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# PythonTemplateEngine — properties
# ---------------------------------------------------------------------------


def test_python_template_engine_name():
    assert PythonTemplateEngine().engine_name == "python_template"


def test_python_template_not_executable():
    assert PythonTemplateEngine().is_executable is False


# ---------------------------------------------------------------------------
# PythonTemplateEngine — lifecycle raises NotImplementedError
# ---------------------------------------------------------------------------


def _make_ir_and_gc():
    from datetime import date
    from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
    from src.generators.base import GeneratedCode

    ir = StrategyIR(
        spec_id="s1",
        spec_name="test-v1",
        spec_version=1,
        hypothesis_id="h1",
        compiled_at=datetime(2026, 6, 27, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[SignalIR(name="sma_50", lookback=50, description="50d SMA")],
        entry_conditions=["Golden cross"],
        exit_conditions=["Death cross"],
        position_sizing_type="full_position",
        position_sizing_notes="100%",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0, stop_loss_pct=-0.08, max_drawdown_cutoff=None
        ),
        in_sample_start=date(2015, 1, 1),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 1),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    gc = GeneratedCode(
        target="python_template",
        strategy_name="test-v1",
        source_spec_id="s1",
        generated_at=datetime(2026, 6, 27, tzinfo=timezone.utc),
        code="class TestStrategy: pass",
    )
    return ir, gc


def test_prepare_raises_not_implemented():
    ir, gc = _make_ir_and_gc()
    with pytest.raises(NotImplementedError, match="not executable"):
        PythonTemplateEngine().prepare(ir, gc)


def test_run_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="not executable"):
        PythonTemplateEngine().run()


def test_collect_results_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="not executable"):
        PythonTemplateEngine().collect_results()


def test_cleanup_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="not executable"):
        PythonTemplateEngine().cleanup()


def test_not_implemented_message_contains_lean():
    with pytest.raises(NotImplementedError, match="LEAN"):
        PythonTemplateEngine().prepare(*_make_ir_and_gc())


# ---------------------------------------------------------------------------
# BacktestRegistry — core API
# ---------------------------------------------------------------------------


def test_registry_available_engines_returns_list():
    r = BacktestRegistry()
    assert isinstance(r.available_engines(), list)


def test_registry_python_template_registered_by_default():
    assert "python_template" in BacktestRegistry().available_engines()


def test_registry_get_engine_returns_instance():
    engine = BacktestRegistry().get_engine("python_template")
    assert isinstance(engine, PythonTemplateEngine)


def test_registry_get_engine_unknown_raises_value_error():
    with pytest.raises(ValueError, match="Unknown engine"):
        BacktestRegistry().get_engine("nonexistent_engine")


def test_registry_error_message_lists_available():
    with pytest.raises(ValueError, match="python_template"):
        BacktestRegistry().get_engine("bad_engine")


def test_registry_is_executable_python_template():
    assert BacktestRegistry().is_executable("python_template") is False


def test_registry_available_engines_is_sorted():
    engines = BacktestRegistry().available_engines()
    assert engines == sorted(engines)


# ---------------------------------------------------------------------------
# BacktestRegistry — register()
# ---------------------------------------------------------------------------


def test_registry_register_new_engine():
    class FakeEngine(BacktestEngine):
        @property
        def engine_name(self) -> str:
            return "fake"

        @property
        def is_executable(self) -> bool:
            return True

        def prepare(self, ir, gc) -> None:
            pass

        def run(self) -> None:
            pass

        def collect_results(self) -> BacktestExecutionResult:
            return BacktestExecutionResult(
                engine_name="fake",
                strategy_name="x",
                status=BacktestStatus.COMPLETED,
            )

        def cleanup(self) -> None:
            pass

    r = BacktestRegistry()
    r.register("fake", FakeEngine)
    assert "fake" in r.available_engines()


def test_registry_registered_engine_is_retrievable():
    class AnotherEngine(BacktestEngine):
        @property
        def engine_name(self) -> str:
            return "another"

        @property
        def is_executable(self) -> bool:
            return False

        def prepare(self, ir, gc) -> None:
            raise NotImplementedError

        def run(self) -> None:
            raise NotImplementedError

        def collect_results(self) -> BacktestExecutionResult:
            raise NotImplementedError

        def cleanup(self) -> None:
            raise NotImplementedError

    r = BacktestRegistry()
    r.register("another", AnotherEngine)
    engine = r.get_engine("another")
    assert isinstance(engine, AnotherEngine)


def test_registry_register_does_not_affect_other_instances():
    r1 = BacktestRegistry()
    r2 = BacktestRegistry()

    class MyEngine(BacktestEngine):
        @property
        def engine_name(self) -> str:
            return "my_engine"

        @property
        def is_executable(self) -> bool:
            return False

        def prepare(self, ir, gc) -> None:
            raise NotImplementedError

        def run(self) -> None:
            raise NotImplementedError

        def collect_results(self) -> BacktestExecutionResult:
            raise NotImplementedError

        def cleanup(self) -> None:
            raise NotImplementedError

    r1.register("my_engine", MyEngine)
    assert "my_engine" not in r2.available_engines()


def test_registry_get_engine_returns_fresh_instance():
    r = BacktestRegistry()
    e1 = r.get_engine("python_template")
    e2 = r.get_engine("python_template")
    assert e1 is not e2


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------


def test_module_available_engines_returns_list():
    assert isinstance(available_engines(), list)


def test_module_python_template_in_available_engines():
    assert "python_template" in available_engines()


def test_module_get_engine_python_template():
    engine = get_engine("python_template")
    assert isinstance(engine, PythonTemplateEngine)


def test_module_get_engine_unknown_raises():
    with pytest.raises(ValueError, match="Unknown engine"):
        get_engine("no_such_engine")


# ---------------------------------------------------------------------------
# _BUILTIN_ENGINES — invariant
# ---------------------------------------------------------------------------


def test_builtin_engines_has_python_template():
    assert "python_template" in _BUILTIN_ENGINES


def test_builtin_engines_values_are_engine_subclasses():
    for cls in _BUILTIN_ENGINES.values():
        assert issubclass(cls, BacktestEngine)


# ---------------------------------------------------------------------------
# CLI: backtest-engines
# ---------------------------------------------------------------------------


def test_cli_backtest_engines_exit_zero():
    result = _cli("backtest-engines")
    assert result.returncode == 0


def test_cli_backtest_engines_shows_python_template():
    result = _cli("backtest-engines")
    assert "python_template" in result.stdout


def test_cli_backtest_engines_shows_non_executable_label():
    result = _cli("backtest-engines")
    assert "non-executable" in result.stdout.lower()


def test_cli_backtest_engines_no_stderr():
    result = _cli("backtest-engines")
    assert result.stderr == ""
