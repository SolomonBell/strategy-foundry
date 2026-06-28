"""Tests for src/data/lean_data_manager.py — LeanDataManager."""

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.data import LeanDataManager, LeanDataRequirement, LeanSupportRequirement
from src.data.lean_data_manager import (
    _FREQUENCY_TO_RESOLUTION,
    _build_data_path,
)

EXAMPLE_SPEC_PATH = Path(__file__).parent.parent / "examples" / "specs" / "spy_momentum_demo.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-data-001",
        spec_name="data-test-strategy-v1",
        spec_version=1,
        hypothesis_id="hyp-data-001",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ],
        entry_conditions=["Fast > slow"],
        exit_conditions=["Fast < slow"],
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


def _manager(tmp_path: Path) -> LeanDataManager:
    # Initialize with workspace root; expected_paths start with "data/"
    return LeanDataManager(tmp_path)


def _write_spy_daily(tmp_path: Path) -> Path:
    """Create workspace/data/equity/usa/daily/spy.zip."""
    daily_dir = tmp_path / "data" / "equity" / "usa" / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    spy_zip = daily_dir / "spy.zip"
    spy_zip.write_bytes(b"PK\x03\x04")  # minimal ZIP magic bytes
    return spy_zip


def _write_support_dirs(tmp_path: Path) -> None:
    """Create stub map_files and factor_files directories."""
    (tmp_path / "data" / "equity" / "usa" / "map_files").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "equity" / "usa" / "factor_files").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# _build_data_path
# ---------------------------------------------------------------------------


def test_build_data_path_daily():
    assert _build_data_path("equity", "usa", "daily", "SPY") == "data/equity/usa/daily/spy.zip"


def test_build_data_path_symbol_lowercased():
    assert _build_data_path("equity", "usa", "daily", "AAPL") == "data/equity/usa/daily/aapl.zip"


def test_build_data_path_hour():
    assert _build_data_path("equity", "usa", "hour", "spy") == "data/equity/usa/hour/spy.zip"


def test_build_data_path_minute_no_zip():
    path = _build_data_path("equity", "usa", "minute", "SPY")
    assert path == "data/equity/usa/minute/spy"
    assert not path.endswith(".zip")


def test_build_data_path_tick_no_zip():
    path = _build_data_path("equity", "usa", "tick", "SPY")
    assert not path.endswith(".zip")


def test_build_data_path_starts_with_data_prefix():
    path = _build_data_path("equity", "usa", "daily", "SPY")
    assert path.startswith("data/")


def test_build_data_path_includes_security_type():
    path = _build_data_path("equity", "usa", "daily", "SPY")
    assert "equity/" in path


def test_build_data_path_includes_market():
    path = _build_data_path("equity", "usa", "daily", "SPY")
    assert "/usa/" in path


def test_build_data_path_includes_resolution():
    path = _build_data_path("equity", "usa", "daily", "SPY")
    assert "/daily/" in path


# ---------------------------------------------------------------------------
# _FREQUENCY_TO_RESOLUTION
# ---------------------------------------------------------------------------


def test_frequency_daily_maps_to_daily():
    assert _FREQUENCY_TO_RESOLUTION["daily"] == "daily"


def test_frequency_weekly_maps_to_daily():
    assert _FREQUENCY_TO_RESOLUTION["weekly"] == "daily"


def test_frequency_monthly_maps_to_daily():
    assert _FREQUENCY_TO_RESOLUTION["monthly"] == "daily"


def test_frequency_hourly_maps_to_hour():
    assert _FREQUENCY_TO_RESOLUTION["hourly"] == "hour"


def test_frequency_hour_maps_to_hour():
    assert _FREQUENCY_TO_RESOLUTION["hour"] == "hour"


def test_frequency_minute_maps_to_minute():
    assert _FREQUENCY_TO_RESOLUTION["minute"] == "minute"


def test_frequency_tick_maps_to_tick():
    assert _FREQUENCY_TO_RESOLUTION["tick"] == "tick"


# ---------------------------------------------------------------------------
# LeanDataRequirement
# ---------------------------------------------------------------------------


def test_lean_data_requirement_creation():
    req = LeanDataRequirement(
        symbol="SPY",
        market="usa",
        security_type="equity",
        resolution="daily",
        expected_path="data/equity/usa/daily/spy.zip",
    )
    assert req.symbol == "SPY"
    assert req.market == "usa"
    assert req.security_type == "equity"
    assert req.resolution == "daily"
    assert req.expected_path == "data/equity/usa/daily/spy.zip"


def test_lean_data_requirement_is_frozen():
    req = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    with pytest.raises(Exception):
        req.symbol = "AAPL"  # type: ignore[misc]


def test_lean_data_requirement_equality():
    r1 = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    r2 = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    assert r1 == r2


def test_lean_data_requirement_inequality_by_symbol():
    r1 = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    r2 = LeanDataRequirement("QQQ", "usa", "equity", "daily", "data/equity/usa/daily/qqq.zip")
    assert r1 != r2


# ---------------------------------------------------------------------------
# LeanSupportRequirement
# ---------------------------------------------------------------------------


def test_lean_support_requirement_creation():
    req = LeanSupportRequirement(name="map_files", expected_path="data/equity/usa/map_files")
    assert req.name == "map_files"
    assert req.expected_path == "data/equity/usa/map_files"


def test_lean_support_requirement_is_frozen():
    req = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    with pytest.raises(Exception):
        req.name = "factor_files"  # type: ignore[misc]


def test_lean_support_requirement_equality():
    r1 = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    r2 = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    assert r1 == r2


# ---------------------------------------------------------------------------
# LeanDataManager.__init__ / property
# ---------------------------------------------------------------------------


def test_manager_init_accepts_path(tmp_path):
    m = LeanDataManager(tmp_path)
    assert m.lean_data_dir == tmp_path


def test_manager_lean_data_dir_property(tmp_path):
    m = LeanDataManager(tmp_path)
    assert m.lean_data_dir == tmp_path


def test_manager_coerces_string_path(tmp_path):
    m = LeanDataManager(str(tmp_path))
    assert isinstance(m.lean_data_dir, Path)


# ---------------------------------------------------------------------------
# requirements_from_ir
# ---------------------------------------------------------------------------


def test_requirements_from_ir_single_symbol(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    assert len(reqs) == 1


def test_requirements_from_ir_symbol_uppercased(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["spy"], frequency="daily"))
    assert reqs[0].symbol == "SPY"


def test_requirements_from_ir_multi_symbol(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY", "QQQ", "IWM"], frequency="daily"))
    assert len(reqs) == 3
    assert {r.symbol for r in reqs} == {"SPY", "QQQ", "IWM"}


def test_requirements_from_ir_daily_path(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    assert reqs[0].expected_path == "data/equity/usa/daily/spy.zip"


def test_requirements_from_ir_hourly_frequency(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="hourly"))
    assert reqs[0].resolution == "hour"
    assert reqs[0].expected_path == "data/equity/usa/hour/spy.zip"


def test_requirements_from_ir_weekly_maps_to_daily(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="weekly"))
    assert reqs[0].resolution == "daily"


def test_requirements_from_ir_monthly_maps_to_daily(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="monthly"))
    assert reqs[0].resolution == "daily"


def test_requirements_from_ir_security_type_is_equity(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    assert reqs[0].security_type == "equity"


def test_requirements_from_ir_market_is_usa(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    assert reqs[0].market == "usa"


def test_requirements_from_ir_preserves_symbol_order(tmp_path):
    m = _manager(tmp_path)
    symbols = ["SPY", "QQQ", "IWM"]
    reqs = m.requirements_from_ir(_make_ir(symbols=symbols, frequency="daily"))
    assert [r.symbol for r in reqs] == symbols


def test_requirements_from_ir_empty_symbols(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=[]))
    assert reqs == []


# ---------------------------------------------------------------------------
# support_requirements_from_ir
# ---------------------------------------------------------------------------


def test_support_requirements_from_ir_returns_two(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    assert len(reqs) == 2


def test_support_requirements_from_ir_has_map_files(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    names = [r.name for r in reqs]
    assert "map_files" in names


def test_support_requirements_from_ir_has_factor_files(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    names = [r.name for r in reqs]
    assert "factor_files" in names


def test_support_requirements_from_ir_map_files_path(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    map_req = next(r for r in reqs if r.name == "map_files")
    assert map_req.expected_path == "data/equity/usa/map_files"


def test_support_requirements_from_ir_factor_files_path(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    factor_req = next(r for r in reqs if r.name == "factor_files")
    assert factor_req.expected_path == "data/equity/usa/factor_files"


def test_support_requirements_from_ir_empty_symbols_returns_empty(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=[]))
    assert reqs == []


def test_support_requirements_same_regardless_of_symbol_count(tmp_path):
    m = _manager(tmp_path)
    reqs_one = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    reqs_many = m.support_requirements_from_ir(_make_ir(symbols=["SPY", "QQQ", "IWM"]))
    assert len(reqs_one) == len(reqs_many)


# ---------------------------------------------------------------------------
# data_exists
# ---------------------------------------------------------------------------


def test_data_exists_false_when_no_file(tmp_path):
    m = _manager(tmp_path)
    req = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    assert m.data_exists(req) is False


def test_data_exists_true_when_file_present(tmp_path):
    _write_spy_daily(tmp_path)
    m = LeanDataManager(tmp_path)
    req = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    assert m.data_exists(req) is True


def test_data_exists_true_for_directory(tmp_path):
    dir_path = tmp_path / "data" / "equity" / "usa" / "minute" / "spy"
    dir_path.mkdir(parents=True)
    m = LeanDataManager(tmp_path)
    req = LeanDataRequirement("SPY", "usa", "equity", "minute", "data/equity/usa/minute/spy")
    assert m.data_exists(req) is True


def test_data_exists_false_for_missing_parent_dir(tmp_path):
    m = _manager(tmp_path)
    req = LeanDataRequirement("AAPL", "usa", "equity", "daily", "data/equity/usa/daily/aapl.zip")
    assert m.data_exists(req) is False


# ---------------------------------------------------------------------------
# support_exists
# ---------------------------------------------------------------------------


def test_support_exists_false_when_no_directory(tmp_path):
    m = _manager(tmp_path)
    req = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    assert m.support_exists(req) is False


def test_support_exists_true_when_directory_present(tmp_path):
    _write_support_dirs(tmp_path)
    m = LeanDataManager(tmp_path)
    req = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    assert m.support_exists(req) is True


def test_support_exists_false_for_file_not_dir(tmp_path):
    (tmp_path / "data" / "equity" / "usa").mkdir(parents=True)
    # Write a file where a directory is expected
    (tmp_path / "data" / "equity" / "usa" / "map_files").write_text("not a dir")
    m = LeanDataManager(tmp_path)
    req = LeanSupportRequirement("map_files", "data/equity/usa/map_files")
    assert m.support_exists(req) is False


# ---------------------------------------------------------------------------
# missing_requirements
# ---------------------------------------------------------------------------


def test_missing_requirements_all_missing(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    missing = m.missing_requirements(reqs)
    assert len(missing) == 1
    assert missing[0].symbol == "SPY"


def test_missing_requirements_none_when_file_present(tmp_path):
    _write_spy_daily(tmp_path)
    m = LeanDataManager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    assert m.missing_requirements(reqs) == []


def test_missing_requirements_partial(tmp_path):
    _write_spy_daily(tmp_path)
    m = LeanDataManager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY", "QQQ"], frequency="daily"))
    missing = m.missing_requirements(reqs)
    assert len(missing) == 1
    assert missing[0].symbol == "QQQ"


def test_missing_requirements_empty_input(tmp_path):
    m = _manager(tmp_path)
    assert m.missing_requirements([]) == []


# ---------------------------------------------------------------------------
# missing_support_requirements
# ---------------------------------------------------------------------------


def test_missing_support_requirements_all_missing(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    missing = m.missing_support_requirements(reqs)
    assert len(missing) == 2


def test_missing_support_requirements_none_when_dirs_present(tmp_path):
    _write_support_dirs(tmp_path)
    m = LeanDataManager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    assert m.missing_support_requirements(reqs) == []


def test_missing_support_requirements_partial(tmp_path):
    (tmp_path / "data" / "equity" / "usa" / "map_files").mkdir(parents=True)
    m = LeanDataManager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    missing = m.missing_support_requirements(reqs)
    assert len(missing) == 1
    assert missing[0].name == "factor_files"


# ---------------------------------------------------------------------------
# summarize_requirements
# ---------------------------------------------------------------------------


def test_summarize_requirements_missing_contains_MISSING(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    summary = m.summarize_requirements(reqs)
    assert "MISSING" in summary


def test_summarize_requirements_ok_contains_OK(tmp_path):
    _write_spy_daily(tmp_path)
    m = LeanDataManager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    summary = m.summarize_requirements(reqs)
    assert "OK" in summary
    assert "MISSING" not in summary


def test_summarize_requirements_contains_symbol(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    summary = m.summarize_requirements(reqs)
    assert "SPY" in summary


def test_summarize_requirements_contains_path(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY"], frequency="daily"))
    summary = m.summarize_requirements(reqs)
    assert "data/equity/usa/daily/spy.zip" in summary


def test_summarize_requirements_empty_returns_none_marker(tmp_path):
    m = _manager(tmp_path)
    summary = m.summarize_requirements([])
    assert "(none)" in summary


def test_summarize_requirements_multi_symbol(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY", "QQQ"], frequency="daily"))
    summary = m.summarize_requirements(reqs)
    assert "SPY" in summary
    assert "QQQ" in summary


def test_summarize_requirements_each_symbol_on_own_line(tmp_path):
    m = _manager(tmp_path)
    reqs = m.requirements_from_ir(_make_ir(symbols=["SPY", "QQQ"], frequency="daily"))
    lines = [ln for ln in m.summarize_requirements(reqs).splitlines() if ln.strip()]
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# summarize_support_requirements
# ---------------------------------------------------------------------------


def test_summarize_support_requirements_missing_shows_MISSING(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    summary = m.summarize_support_requirements(reqs)
    assert "MISSING" in summary


def test_summarize_support_requirements_ok_shows_OK(tmp_path):
    _write_support_dirs(tmp_path)
    m = LeanDataManager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    summary = m.summarize_support_requirements(reqs)
    assert "OK" in summary
    assert "MISSING" not in summary


def test_summarize_support_requirements_contains_map_files(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    summary = m.summarize_support_requirements(reqs)
    assert "map_files" in summary


def test_summarize_support_requirements_contains_factor_files(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    summary = m.summarize_support_requirements(reqs)
    assert "factor_files" in summary


def test_summarize_support_requirements_empty_returns_none_marker(tmp_path):
    m = _manager(tmp_path)
    summary = m.summarize_support_requirements([])
    assert "(none)" in summary


def test_summarize_support_requirements_two_lines(tmp_path):
    m = _manager(tmp_path)
    reqs = m.support_requirements_from_ir(_make_ir(symbols=["SPY"]))
    lines = [ln for ln in m.summarize_support_requirements(reqs).splitlines() if ln.strip()]
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# End-to-end: full workflow with example spec
# ---------------------------------------------------------------------------


def test_e2e_requirements_from_example_spec(tmp_path):
    """requirements_from_ir on the demo spec returns at least one requirement."""
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)

    m = LeanDataManager(tmp_path)
    reqs = m.requirements_from_ir(ir)
    assert len(reqs) >= 1
    assert any(r.symbol == "SPY" for r in reqs)


def test_e2e_support_requirements_from_example_spec(tmp_path):
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)

    m = LeanDataManager(tmp_path)
    reqs = m.support_requirements_from_ir(ir)
    assert len(reqs) == 2


def test_e2e_all_missing_before_data_download(tmp_path):
    """Before any data is present, all requirements should be missing."""
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)

    m = LeanDataManager(tmp_path)

    reqs = m.requirements_from_ir(ir)
    missing = m.missing_requirements(reqs)
    assert len(missing) == len(reqs)


def test_e2e_summarize_includes_spy_daily_path(tmp_path):
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)

    m = LeanDataManager(tmp_path)
    reqs = m.requirements_from_ir(ir)
    summary = m.summarize_requirements(reqs)
    assert "data/equity/usa/daily/spy.zip" in summary
