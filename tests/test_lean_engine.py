"""Tests for src/backtesting/lean_engine.py — LeanBacktestEngine."""

import json
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.backtesting import LeanBacktestEngine, available_engines
from src.backtesting.lean_engine import (
    _MINIMAL_LEAN_JSON,
    _parse_pct,
    ensure_lean_workspace,
    find_result_file,
    is_lean_workspace_initialized,
    lean_cli_available,
    lean_docker_image_available,
    parse_lean_result,
)
from src.backtesting.results import BacktestStatus
from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.generators.lean import LeanProjectGenerator

EXAMPLE_SPEC_PATH = Path(__file__).parent.parent / "examples" / "specs" / "spy_momentum_demo.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-test-001",
        spec_name="test-strategy-v1",
        spec_version=1,
        hypothesis_id="hyp-test-001",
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


def _make_gc(ir: StrategyIR | None = None):
    ir = ir or _make_ir()
    return LeanProjectGenerator().generate(ir)


def _make_prepared_engine(tmp_path: Path, **engine_kwargs) -> LeanBacktestEngine:
    """Return an engine that has already been prepared (project written)."""
    ir = _make_ir()
    gc = _make_gc(ir)
    engine = LeanBacktestEngine(
        workspace_dir=tmp_path / "workspace",
        projects_dir=tmp_path / "projects",
        **engine_kwargs,
    )
    engine.prepare(ir, gc)
    return engine


def _fake_proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    proc = MagicMock(spec=subprocess.CompletedProcess)
    proc.returncode = returncode
    proc.stdout = stdout
    proc.stderr = stderr
    return proc


def _write_lean_result(output_dir: Path, stats: dict) -> Path:
    """Write a minimal LEAN result file structure to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    backtest_id = 100000001
    config = {"id": backtest_id}
    (output_dir / "config").write_text(json.dumps(config), encoding="utf-8")
    result = {"Statistics": stats, "RuntimeStatistics": {}}
    result_file = output_dir / f"{backtest_id}.json"
    result_file.write_text(json.dumps(result), encoding="utf-8")
    return result_file


# ---------------------------------------------------------------------------
# _parse_pct
# ---------------------------------------------------------------------------


def test_parse_pct_positive():
    assert _parse_pct("12.34%") == pytest.approx(12.34)


def test_parse_pct_negative():
    assert _parse_pct("-5.00%") == pytest.approx(-5.0)


def test_parse_pct_zero():
    assert _parse_pct("0%") == pytest.approx(0.0)


def test_parse_pct_with_spaces():
    assert _parse_pct("  3.14%  ") == pytest.approx(3.14)


def test_parse_pct_without_percent_sign():
    assert _parse_pct("7.5") == pytest.approx(7.5)


def test_parse_pct_with_comma():
    assert _parse_pct("1,234.56%") == pytest.approx(1234.56)


# ---------------------------------------------------------------------------
# ensure_lean_workspace
# ---------------------------------------------------------------------------


def test_ensure_lean_workspace_creates_directory(tmp_path):
    ws = tmp_path / "ws"
    ensure_lean_workspace(ws)
    assert ws.is_dir()


def test_ensure_lean_workspace_creates_lean_json(tmp_path):
    ws = tmp_path / "ws"
    lean_json = ensure_lean_workspace(ws)
    assert lean_json.exists()
    assert lean_json.name == "lean.json"


def test_ensure_lean_workspace_lean_json_is_valid_json(tmp_path):
    ws = tmp_path / "ws"
    lean_json = ensure_lean_workspace(ws)
    cfg = json.loads(lean_json.read_text())
    assert isinstance(cfg, dict)


def test_ensure_lean_workspace_lean_json_has_data_folder(tmp_path):
    ws = tmp_path / "ws"
    lean_json = ensure_lean_workspace(ws)
    cfg = json.loads(lean_json.read_text())
    assert "data-folder" in cfg


def test_ensure_lean_workspace_creates_data_directory(tmp_path):
    ws = tmp_path / "ws"
    ensure_lean_workspace(ws)
    assert (ws / "data").is_dir()


def test_ensure_lean_workspace_idempotent(tmp_path):
    ws = tmp_path / "ws"
    ensure_lean_workspace(ws)
    ensure_lean_workspace(ws)  # second call must not raise
    assert (ws / "lean.json").exists()


def test_ensure_lean_workspace_does_not_overwrite_existing_lean_json(tmp_path):
    """An existing initialized lean.json must be left completely alone."""
    ws = tmp_path / "ws"
    ws.mkdir()
    existing_cfg = {
        "data-folder": "my-custom-data",
        "custom-key": "custom-value",
        "job-organization-id": "real-org-abc123",
    }
    (ws / "lean.json").write_text(json.dumps(existing_cfg))
    ensure_lean_workspace(ws)
    cfg = json.loads((ws / "lean.json").read_text())
    assert cfg["data-folder"] == "my-custom-data"
    assert cfg["custom-key"] == "custom-value"
    assert cfg["job-organization-id"] == "real-org-abc123"


def test_ensure_lean_workspace_patches_old_format_without_org_id(tmp_path):
    """Old lean.json (no org-id) must be patched; existing keys preserved."""
    ws = tmp_path / "ws"
    ws.mkdir()
    old_cfg = {"data-folder": "data", "file-database-last-update": "06/27/2026 21:35:46"}
    (ws / "lean.json").write_text(json.dumps(old_cfg))
    ensure_lean_workspace(ws)
    cfg = json.loads((ws / "lean.json").read_text())
    assert cfg.get("job-organization-id") is not None
    assert cfg["data-folder"] == "data"
    assert cfg["file-database-last-update"] == "06/27/2026 21:35:46"


def test_ensure_lean_workspace_new_lean_json_has_org_id(tmp_path):
    ws = tmp_path / "ws"
    lean_json = ensure_lean_workspace(ws)
    cfg = json.loads(lean_json.read_text())
    assert "job-organization-id" in cfg


def test_ensure_lean_workspace_returns_lean_json_path(tmp_path):
    ws = tmp_path / "ws"
    result = ensure_lean_workspace(ws)
    assert result == ws / "lean.json"


def test_minimal_lean_json_has_data_folder():
    assert "data-folder" in _MINIMAL_LEAN_JSON


def test_minimal_lean_json_has_org_id():
    assert "job-organization-id" in _MINIMAL_LEAN_JSON


# ---------------------------------------------------------------------------
# is_lean_workspace_initialized
# ---------------------------------------------------------------------------


def test_is_lean_workspace_initialized_true_with_job_org_id(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lean.json").write_text(json.dumps({"job-organization-id": "abc123"}))
    assert is_lean_workspace_initialized(ws) is True


def test_is_lean_workspace_initialized_true_with_legacy_org_id(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lean.json").write_text(json.dumps({"organization-id": "legacy-org"}))
    assert is_lean_workspace_initialized(ws) is True


def test_is_lean_workspace_initialized_false_when_no_lean_json(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert is_lean_workspace_initialized(ws) is False


def test_is_lean_workspace_initialized_false_when_missing_org_id(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lean.json").write_text(json.dumps({"data-folder": "data"}))
    assert is_lean_workspace_initialized(ws) is False


def test_is_lean_workspace_initialized_false_on_bad_json(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "lean.json").write_text("not valid json")
    assert is_lean_workspace_initialized(ws) is False


def test_ensure_lean_workspace_results_in_initialized(tmp_path):
    ws = tmp_path / "ws"
    ensure_lean_workspace(ws)
    assert is_lean_workspace_initialized(ws) is True


# ---------------------------------------------------------------------------
# find_result_file
# ---------------------------------------------------------------------------


def test_find_result_file_finds_by_config(tmp_path):
    stats = {"Total Orders": "10"}
    result_file = _write_lean_result(tmp_path, stats)
    found = find_result_file(tmp_path)
    assert found == result_file


def test_find_result_file_returns_none_if_empty(tmp_path):
    assert find_result_file(tmp_path) is None


def test_find_result_file_fallback_to_json_scan(tmp_path):
    """Falls back to first .json file when config is absent."""
    result = tmp_path / "123456789.json"
    result.write_text(json.dumps({"Statistics": {}}))
    found = find_result_file(tmp_path)
    assert found == result


def test_find_result_file_bad_config_falls_back(tmp_path):
    (tmp_path / "config").write_text("not valid json")
    result = tmp_path / "987654321.json"
    result.write_text(json.dumps({}))
    found = find_result_file(tmp_path)
    assert found == result


def test_find_result_file_config_missing_id_falls_back(tmp_path):
    (tmp_path / "config").write_text(json.dumps({"other": "key"}))
    result = tmp_path / "777.json"
    result.write_text(json.dumps({}))
    found = find_result_file(tmp_path)
    assert found == result


def test_find_result_file_ignores_config_json_as_result(tmp_path):
    """A file named 'config.json' should not be returned as the result file."""
    (tmp_path / "config").write_text(json.dumps({"id": 999}))
    (tmp_path / "config.json").write_text(json.dumps({"algorithm-language": "Python"}))
    real_result = tmp_path / "999.json"
    real_result.write_text(json.dumps({}))
    found = find_result_file(tmp_path)
    assert found == real_result


# ---------------------------------------------------------------------------
# parse_lean_result
# ---------------------------------------------------------------------------


def test_parse_lean_result_total_trades(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Total Orders": "42"}}))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(42.0)


def test_parse_lean_result_net_profit(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Net Profit": "15.23%"}}))
    metrics = parse_lean_result(rf)
    assert metrics["net_profit_pct"] == pytest.approx(15.23)


def test_parse_lean_result_cagr(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Compounding Annual Return": "8.45%"}}))
    metrics = parse_lean_result(rf)
    assert metrics["cagr_pct"] == pytest.approx(8.45)


def test_parse_lean_result_sharpe(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Sharpe Ratio": "1.234"}}))
    metrics = parse_lean_result(rf)
    assert metrics["sharpe_ratio"] == pytest.approx(1.234)


def test_parse_lean_result_drawdown(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Drawdown": "-24.00%"}}))
    metrics = parse_lean_result(rf)
    assert metrics["max_drawdown_pct"] == pytest.approx(-24.0)


def test_parse_lean_result_missing_stat_omitted(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Total Orders": "5"}}))
    metrics = parse_lean_result(rf)
    assert "net_profit_pct" not in metrics


def test_parse_lean_result_empty_statistics(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {}}))
    metrics = parse_lean_result(rf)
    assert metrics == {}


def test_parse_lean_result_bad_json(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text("not json")
    metrics = parse_lean_result(rf)
    assert metrics == {}


def test_parse_lean_result_missing_file(tmp_path):
    rf = tmp_path / "nonexistent.json"
    metrics = parse_lean_result(rf)
    assert metrics == {}


def test_parse_lean_result_lowercase_statistics_key(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"statistics": {"Total Orders": "3"}}))
    metrics = parse_lean_result(rf)
    assert metrics.get("total_trades") == pytest.approx(3.0)


def test_parse_lean_result_returns_dict(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Total Orders": "1"}}))
    assert isinstance(parse_lean_result(rf), dict)


def test_parse_lean_result_all_five_metrics(tmp_path):
    rf = tmp_path / "result.json"
    stats = {
        "Total Orders": "100",
        "Net Profit": "23.45%",
        "Compounding Annual Return": "12.34%",
        "Sharpe Ratio": "1.23",
        "Drawdown": "5.67%",
    }
    rf.write_text(json.dumps({"Statistics": stats}))
    metrics = parse_lean_result(rf)
    assert set(metrics.keys()) == {
        "total_trades", "net_profit_pct", "cagr_pct", "sharpe_ratio", "max_drawdown_pct"
    }


# ---------------------------------------------------------------------------
# parse_lean_result — tradeStatistics path
# ---------------------------------------------------------------------------


def test_parse_lean_result_trades_from_trade_statistics(tmp_path):
    """tradeStatistics.totalNumberOfTrades is the preferred total_trades source."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {"Total Orders": "8"},
        "totalPerformance": {
            "tradeStatistics": {"totalNumberOfTrades": 4}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(4.0)


def test_parse_lean_result_trade_statistics_overrides_total_orders(tmp_path):
    """tradeStatistics wins over statistics["Total Orders"] when both present."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {"Total Orders": "8"},
        "totalPerformance": {
            "tradeStatistics": {"totalNumberOfTrades": 4}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(4.0)


def test_parse_lean_result_falls_back_to_total_orders(tmp_path):
    """Falls back to statistics["Total Orders"] when tradeStatistics is absent."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"Statistics": {"Total Orders": "8"}}))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(8.0)


def test_parse_lean_result_trade_statistics_no_total_orders_key(tmp_path):
    """tradeStatistics.totalNumberOfTrades works even with no statistics key."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "totalPerformance": {
            "tradeStatistics": {"totalNumberOfTrades": 7}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(7.0)


def test_parse_lean_result_trade_statistics_zero_trades(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "totalPerformance": {
            "tradeStatistics": {"totalNumberOfTrades": 0}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["total_trades"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# parse_lean_result — portfolioStatistics fallback path
# ---------------------------------------------------------------------------


def test_parse_lean_result_portfolio_stats_fill_missing_cagr(tmp_path):
    """portfolioStatistics fills cagr_pct when absent from statistics."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {},
        "totalPerformance": {
            "portfolioStatistics": {"compoundingAnnualReturn": "0.0489"}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["cagr_pct"] == pytest.approx(4.89)


def test_parse_lean_result_portfolio_stats_fill_missing_sharpe(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {},
        "totalPerformance": {
            "portfolioStatistics": {"sharpeRatio": "0.2604"}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["sharpe_ratio"] == pytest.approx(0.2604)


def test_parse_lean_result_portfolio_stats_fill_missing_drawdown(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {},
        "totalPerformance": {
            "portfolioStatistics": {"drawdown": "0.340"}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["max_drawdown_pct"] == pytest.approx(34.0)


def test_parse_lean_result_portfolio_stats_fill_missing_net_profit(tmp_path):
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {},
        "totalPerformance": {
            "portfolioStatistics": {"totalNetProfit": "0.4646"}
        },
    }))
    metrics = parse_lean_result(rf)
    assert metrics["net_profit_pct"] == pytest.approx(46.46)


def test_parse_lean_result_portfolio_stats_does_not_override_statistics(tmp_path):
    """portfolioStatistics only fills gaps; it does not override statistics values."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "Statistics": {"Sharpe Ratio": "1.5"},
        "totalPerformance": {
            "portfolioStatistics": {"sharpeRatio": "0.9"}
        },
    }))
    metrics = parse_lean_result(rf)
    # statistics value ("1.5") wins over portfolioStatistics ("0.9")
    assert metrics["sharpe_ratio"] == pytest.approx(1.5)


def test_parse_lean_result_real_lean_format(tmp_path):
    """Parses a JSON that mirrors the actual LEAN output format."""
    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({
        "statistics": {
            "Total Orders": "8",
            "Net Profit": "46.460%",
            "Compounding Annual Return": "4.891%",
            "Sharpe Ratio": "0.26",
            "Drawdown": "34.000%",
        },
        "totalPerformance": {
            "tradeStatistics": {"totalNumberOfTrades": 4},
            "portfolioStatistics": {
                "compoundingAnnualReturn": "0.0489",
                "drawdown": "0.340",
                "totalNetProfit": "0.4646",
                "sharpeRatio": "0.2604",
            },
        },
    }))
    metrics = parse_lean_result(rf)
    # total_trades comes from tradeStatistics (4), not "Total Orders" (8)
    assert metrics["total_trades"] == pytest.approx(4.0)
    assert metrics["net_profit_pct"] == pytest.approx(46.46, rel=1e-3)
    assert metrics["cagr_pct"] == pytest.approx(4.891, rel=1e-3)
    assert metrics["max_drawdown_pct"] == pytest.approx(34.0, rel=1e-3)
    # sharpe from statistics (0.26), portfolioStatistics does not override
    assert metrics["sharpe_ratio"] == pytest.approx(0.26, rel=1e-2)


# ---------------------------------------------------------------------------
# LeanBacktestEngine — registry and properties
# ---------------------------------------------------------------------------


def test_lean_engine_in_available_engines():
    assert "lean" in available_engines()


def test_lean_engine_name():
    assert LeanBacktestEngine().engine_name == "lean"


def test_lean_engine_is_executable():
    assert LeanBacktestEngine().is_executable is True


# ---------------------------------------------------------------------------
# LeanBacktestEngine — prepare()
# ---------------------------------------------------------------------------


def test_prepare_creates_project_directory(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert engine._project_dir is not None
    assert engine._project_dir.is_dir()


def test_prepare_writes_main_py(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert (engine._project_dir / "main.py").exists()


def test_prepare_writes_config_json(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert (engine._project_dir / "config.json").exists()


def test_prepare_writes_strategy_ir_json(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert (engine._project_dir / "strategy_ir.json").exists()


def test_prepare_creates_lean_json(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert engine._lean_config_path is not None
    assert engine._lean_config_path.exists()


def test_prepare_creates_data_directory(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    ws = engine._lean_config_path.parent
    assert (ws / "data").is_dir()


def test_prepare_sets_output_dir(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    assert engine._output_dir is not None


def test_prepare_records_ir(tmp_path):
    ir = _make_ir()
    gc = _make_gc(ir)
    engine = LeanBacktestEngine(workspace_dir=tmp_path / "ws", projects_dir=tmp_path / "proj")
    engine.prepare(ir, gc)
    assert engine._ir is ir


def test_prepare_records_gc(tmp_path):
    ir = _make_ir()
    gc = _make_gc(ir)
    engine = LeanBacktestEngine(workspace_dir=tmp_path / "ws", projects_dir=tmp_path / "proj")
    engine.prepare(ir, gc)
    assert engine._gc is gc


def test_prepare_raises_for_wrong_target(tmp_path):
    ir = _make_ir()
    from src.generators import get_generator
    gc = get_generator("python_template").generate(ir)
    engine = LeanBacktestEngine(workspace_dir=tmp_path / "ws")
    with pytest.raises(ValueError, match="target='lean'"):
        engine.prepare(ir, gc)


# ---------------------------------------------------------------------------
# LeanBacktestEngine — run() (mocked subprocess)
# ---------------------------------------------------------------------------


def test_run_calls_lean_backtest(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert cmd[0] == "lean"
    assert cmd[1] == "backtest"


def test_run_passes_project_dir(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    # project arg is either the absolute path or the relative name — either contains spec_name
    assert engine._project_dir.name in " ".join(cmd)


def test_run_does_not_pass_lean_config_flag(tmp_path):
    """lean.json is discovered via cwd; --lean-config must not be passed."""
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert "--lean-config" not in cmd


def test_run_uses_workspace_as_cwd(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    kwargs = mock_run.call_args[1]
    workspace_dir = str(engine._lean_config_path.parent)
    assert kwargs.get("cwd") == workspace_dir


def test_run_passes_relative_project_name_when_inside_workspace(tmp_path):
    """When project lives in the workspace, lean backtest receives a short name."""
    ws = tmp_path / "ws"
    ir = _make_ir()
    gc = _make_gc(ir)
    # No separate projects_dir → project written directly into workspace root
    engine = LeanBacktestEngine(workspace_dir=ws)
    engine.prepare(ir, gc)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    # Should be just "test-strategy-v1", not an absolute path
    project_arg = cmd[2]
    assert project_arg == ir.spec_name
    assert not project_arg.startswith("/")


def test_run_passes_output_flag(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert "--output" in cmd


def test_run_passes_no_update_when_no_pull(tmp_path):
    engine = _make_prepared_engine(tmp_path, no_pull=True)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert "--no-update" in cmd


def test_run_does_not_pass_no_update_by_default(tmp_path):
    engine = _make_prepared_engine(tmp_path, no_pull=False)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert "--no-update" not in cmd


def test_run_passes_timeout_to_subprocess(tmp_path):
    engine = _make_prepared_engine(tmp_path, timeout=120)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    kwargs = mock_run.call_args[1]
    assert kwargs.get("timeout") == 120


def test_run_sets_start_time(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)):
        engine.run()
    assert engine._start_time is not None


def test_run_sets_end_time(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", return_value=_fake_proc(0)):
        engine.run()
    assert engine._end_time is not None


def test_run_sets_end_time_even_on_timeout(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("lean", 10)):
        try:
            engine.run()
        except subprocess.TimeoutExpired:
            pass
    assert engine._end_time is not None


def test_run_raises_if_prepare_not_called():
    engine = LeanBacktestEngine()
    with pytest.raises(RuntimeError, match="prepare"):
        engine.run()


def test_run_uses_custom_lean_executable(tmp_path):
    engine = LeanBacktestEngine(
        workspace_dir=tmp_path / "ws",
        projects_dir=tmp_path / "proj",
        lean_executable="/custom/path/to/lean",
    )
    ir = _make_ir()
    gc = _make_gc(ir)
    engine.prepare(ir, gc)
    with patch("subprocess.run", return_value=_fake_proc(0)) as mock_run:
        engine.run()
    cmd = mock_run.call_args[0][0]
    assert cmd[0] == "/custom/path/to/lean"


# ---------------------------------------------------------------------------
# LeanBacktestEngine — collect_results()
# ---------------------------------------------------------------------------


def test_collect_results_status_completed_on_exit_zero(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = datetime.now(timezone.utc)
    engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert result.status == BacktestStatus.COMPLETED


def test_collect_results_status_failed_on_nonzero_exit(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(1, stderr="Error: something went wrong")
    engine._start_time = datetime.now(timezone.utc)
    engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert result.status == BacktestStatus.FAILED


def test_collect_results_engine_name(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert result.engine_name == "lean"


def test_collect_results_strategy_name_matches_ir(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert result.strategy_name == "test-strategy-v1"


def test_collect_results_captures_stdout(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0, stdout="Backtest completed.")
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert "Backtest completed." in result.stdout


def test_collect_results_captures_stderr(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(1, stderr="Error: something failed")
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert "Error: something failed" in result.stderr


def test_collect_results_records_start_time(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    t = datetime.now(timezone.utc)
    engine._proc_result = _fake_proc(0)
    engine._start_time = t
    engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert result.start_time == t


def test_collect_results_records_end_time(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    t = datetime.now(timezone.utc)
    engine._proc_result = _fake_proc(0)
    engine._start_time = datetime.now(timezone.utc)
    engine._end_time = t
    result = engine.collect_results()
    assert result.end_time == t


def test_collect_results_parses_metrics_from_result_file(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)

    stats = {
        "Total Orders": "50",
        "Net Profit": "12.34%",
        "Compounding Annual Return": "8.00%",
        "Sharpe Ratio": "1.5",
        "Drawdown": "-20.00%",
    }
    _write_lean_result(engine._output_dir, stats)

    result = engine.collect_results()
    assert result.metrics["total_trades"] == pytest.approx(50.0)
    assert result.metrics["net_profit_pct"] == pytest.approx(12.34)
    assert result.metrics["cagr_pct"] == pytest.approx(8.0)
    assert result.metrics["sharpe_ratio"] == pytest.approx(1.5)
    assert result.metrics["max_drawdown_pct"] == pytest.approx(-20.0)


def test_collect_results_records_result_file_artifact(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    _write_lean_result(engine._output_dir, {"Total Orders": "1"})
    result = engine.collect_results()
    assert "result_json" in result.artifacts


def test_collect_results_no_result_file_adds_warning(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    engine._output_dir.mkdir(parents=True, exist_ok=True)
    result = engine.collect_results()
    assert any("No result JSON" in w or "result" in w.lower() for w in result.warnings)


def test_collect_results_failed_run_adds_error(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(1)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    result = engine.collect_results()
    assert len(result.errors) > 0


def test_collect_results_raises_if_run_not_called(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    with pytest.raises(RuntimeError, match="run"):
        engine.collect_results()


# ---------------------------------------------------------------------------
# LeanBacktestEngine — cleanup()
# ---------------------------------------------------------------------------


def test_cleanup_does_not_raise(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine.cleanup()  # must not raise


def test_cleanup_preserves_output_directory(tmp_path):
    engine = _make_prepared_engine(tmp_path)
    engine._proc_result = _fake_proc(0)
    engine._start_time = engine._end_time = datetime.now(timezone.utc)
    _write_lean_result(engine._output_dir, {})
    engine.cleanup()
    assert engine._output_dir.exists()


# ---------------------------------------------------------------------------
# lean_cli_available / lean_docker_image_available
# ---------------------------------------------------------------------------


def test_lean_cli_available_returns_true_when_found():
    with patch("shutil.which", return_value="/usr/bin/lean"):
        assert lean_cli_available() is True


def test_lean_cli_available_returns_false_when_not_found():
    with patch("shutil.which", return_value=None):
        assert lean_cli_available() is False


def test_lean_docker_image_available_returns_false_when_no_docker():
    with patch("shutil.which", return_value=None):
        assert lean_docker_image_available() is False


def test_lean_docker_image_available_returns_true_when_image_exists():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_fake_proc(0, stdout="abc123\n")):
            assert lean_docker_image_available() is True


def test_lean_docker_image_available_returns_false_when_no_image():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_fake_proc(0, stdout="")):
            assert lean_docker_image_available() is False


def test_lean_docker_image_available_returns_false_on_timeout():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 10)):
            assert lean_docker_image_available() is False


# ---------------------------------------------------------------------------
# Full pipeline test (mocked subprocess)
# ---------------------------------------------------------------------------


def test_full_pipeline_prepare_run_collect(tmp_path):
    """Smoke test: full prepare → run → collect cycle with mocked subprocess."""
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = LeanProjectGenerator().generate(ir)

    engine = LeanBacktestEngine(
        workspace_dir=tmp_path / "ws",
        projects_dir=tmp_path / "proj",
        no_pull=True,
    )
    engine.prepare(ir, gc)

    stats = {
        "Total Orders": "12",
        "Net Profit": "45.67%",
        "Compounding Annual Return": "6.78%",
        "Sharpe Ratio": "0.92",
        "Drawdown": "18.00%",
    }
    _write_lean_result(engine._output_dir, stats)

    with patch("subprocess.run", return_value=_fake_proc(0, stdout="Backtest complete")):
        engine.run()

    result = engine.collect_results()

    assert result.status == BacktestStatus.COMPLETED
    assert result.strategy_name == "spy-momentum-demo-v1"
    assert result.metrics["total_trades"] == pytest.approx(12.0)
    assert result.metrics["net_profit_pct"] == pytest.approx(45.67)
    assert result.metrics["sharpe_ratio"] == pytest.approx(0.92)
    assert result.start_time is not None
    assert result.end_time is not None


def test_full_pipeline_failed_backtest(tmp_path):
    """When lean exits non-zero, status is FAILED and errors are recorded."""
    ir = _make_ir()
    gc = _make_gc(ir)

    engine = LeanBacktestEngine(
        workspace_dir=tmp_path / "ws",
        projects_dir=tmp_path / "proj",
        no_pull=True,
    )
    engine.prepare(ir, gc)

    with patch("subprocess.run", return_value=_fake_proc(1, stderr="Error: Docker not running")):
        engine.run()

    result = engine.collect_results()

    assert result.status == BacktestStatus.FAILED
    assert len(result.errors) > 0
    assert "Docker not running" in result.stderr


# ---------------------------------------------------------------------------
# Integration smoke test — skips if lean/Docker not available
# ---------------------------------------------------------------------------


_LEAN_AVAILABLE = lean_cli_available()
_DOCKER_IMAGE_AVAILABLE = lean_docker_image_available()

_SKIP_INTEGRATION = not (_LEAN_AVAILABLE and _DOCKER_IMAGE_AVAILABLE)
_SKIP_REASON = (
    "lean CLI not installed" if not _LEAN_AVAILABLE
    else "quantconnect/lean Docker image not cached locally"
)


@pytest.mark.skipif(_SKIP_INTEGRATION, reason=_SKIP_REASON)
def test_integration_lean_backtest_runs(tmp_path):
    """
    Live integration test: runs a real lean backtest using Docker.

    Requirements:
      - lean CLI installed (pip install lean)
      - quantconnect/lean Docker image cached locally
      - SPY data available in the workspace data/ directory
        (backtest may succeed or fail due to data; we only check the CLI ran)

    This test will be skipped in CI environments without Docker.
    """
    from src.compiler import StrategyCompiler
    from src.strategies import load_strategy_spec

    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    gc = LeanProjectGenerator().generate(ir)

    engine = LeanBacktestEngine(
        workspace_dir=tmp_path / "ws",
        projects_dir=tmp_path / "proj",
        no_pull=True,
        timeout=300,
    )
    engine.prepare(ir, gc)

    assert (engine._project_dir / "main.py").exists()
    assert engine._lean_config_path.exists()

    engine.run()
    result = engine.collect_results()

    # lean backtest should have run (exit 0 or not — depends on data availability)
    assert result.engine_name == "lean"
    assert result.strategy_name == "spy-momentum-demo-v1"
    assert result.start_time is not None
    assert result.end_time is not None
    # stdout should have lean output
    assert len(result.stdout) > 0 or len(result.stderr) > 0
