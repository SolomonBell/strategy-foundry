import subprocess
import sys
from datetime import date

import pandas as pd
import pytest

from src.data import DataCache, MarketDataRequest
from src.scoring import compute_benchmark_return


def bars(index):
    return pd.DataFrame(
        dict(open=100.0, high=102.0, low=98.0, close=100.0, adj_close=90.0, volume=200),
        index=pd.DatetimeIndex(index, name="date"),
    )


def test_short_cache_cannot_pass_as_six_years(tmp_path):
    cache = DataCache(tmp_path)
    request = MarketDataRequest("SPY", date(2020, 1, 1), date(2025, 12, 31))
    cache.save(bars(["2025-01-02", "2025-01-03"]), request)
    assert not cache.exists(request)
    assert cache.load(request) is None
    assert (
        compute_benchmark_return("SPY", tmp_path, request.start_date, request.end_date)
        is None
    )


def test_dividend_and_holiday(tmp_path):
    req = MarketDataRequest("SPY", date(2024, 7, 3), date(2024, 7, 7))
    data = bars(["2024-07-02", "2024-07-03", "2024-07-05"])
    data.iloc[-1, data.columns.get_loc("adj_close")] = 99
    cache = DataCache(tmp_path)
    cache.save(data, req)
    assert len(cache.load(req)) == 2
    args = ("SPY", tmp_path, req.start_date, req.end_date)
    assert compute_benchmark_return(*args) == pytest.approx(10)
    assert compute_benchmark_return(*args, adjusted=False) == 0
    cache.save(data.drop(columns="adj_close"), req)
    assert compute_benchmark_return(*args) is None


def test_missing_interior_session(tmp_path):
    req = MarketDataRequest("SPY", date(2024, 7, 2), date(2024, 7, 5))
    DataCache(tmp_path).save(bars(["2024-07-02", "2024-07-05"]), req)
    assert (
        compute_benchmark_return("SPY", tmp_path, req.start_date, req.end_date) is None
    )


@pytest.mark.parametrize(
    "column,value",
    [
        ("high", 10),
        ("low", 105),
        ("volume", -1),
        ("close", float("inf")),
        ("adj_close", float("nan")),
    ],
)
def test_bad_rows_never_replace_cache(tmp_path, column, value):
    req = MarketDataRequest("SPY", date(2024, 7, 2), date(2024, 7, 5))
    data = bars(["2024-07-02", "2024-07-03", "2024-07-05"])
    cache = DataCache(tmp_path)
    path = cache.save(data, req)
    before = path.read_bytes()
    data[column] = value
    with pytest.raises(ValueError):
        cache.save(data, req)
    assert path.read_bytes() == before


def test_duplicate(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        DataCache(tmp_path).save(
            bars(["2024-07-01"] * 2),
            MarketDataRequest("SPY", date(2024, 7, 1), date(2024, 7, 2)),
        )


@pytest.mark.parametrize(
    "module", ["src.scoring", "src.pipeline", "src.backtesting", "src.analysis"]
)
def test_import_independent_of_order(module):
    subprocess.run([sys.executable, "-c", "import " + module], check=True)


def test_research_modes():
    from src.cli import build_parser

    parser = build_parser()
    args = ["strategy-from-edge", "buy SPY"]
    assert parser.parse_args(args).backtest_mode == "simulated"
    args += ["--provider", "claude"]
    assert parser.parse_args(args).backtest_mode == "real"
    assert (
        parser.parse_args(args + ["--backtest-mode", "simulated"]).backtest_mode
        == "simulated"
    )


def test_adjusted_export(tmp_path):
    from src.cli import main
    from zipfile import ZipFile

    req = MarketDataRequest("SPY", date(2024, 7, 2), date(2024, 7, 5))
    data = bars(["2024-07-02", "2024-07-03", "2024-07-05"])
    cache = DataCache(tmp_path)
    cache.save(data, req)
    args = [
        "convert-data",
        "SPY",
        "--cache-dir",
        str(tmp_path),
        "--workspace-dir",
        str(tmp_path),
        "--price-basis",
        "adjusted",
    ]
    assert main(args) == 0
    path = tmp_path / "data/equity/usa/daily/spy.zip"
    with ZipFile(path) as z:
        assert (
            z.read("spy.csv").splitlines()[0]
            == b"20240702 00:00,900000,918000,882000,900000,200"
        )
    before = path.read_bytes()
    cache.save(data.drop(data.index[1]), req)
    assert main(args) == 1 and path.read_bytes() == before
    assert main(args + ["--frequency", "weekly"]) == 1
    cache.save(data, req)
    factors = path.parent.parent / "factor_files"
    factors.mkdir()
    (factors / "spy.csv").touch()
    assert main(args) == 1
