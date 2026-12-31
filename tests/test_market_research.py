import json
from datetime import date

import pandas as pd
import pytest
import requests

from src.cli import main
from src.data import DataCache, MarketDataRequest
from src.data.baseline import baseline
from src.data.compare import alpha_daily, compare
from src.data.sessions import expected
from src.universe.history import audit

req = MarketDataRequest("SPY", date(2024, 7, 1), date(2024, 7, 8))


@pytest.fixture
def cache(tmp_path):
    data = DataCache(tmp_path)
    close = [100.0, 110.0, 220.0, 242.0, 121.0]
    frame = pd.DataFrame(
        dict(
            open=close, high=close, low=close, close=close, adj_close=close, volume=10
        ),
        index=expected(req.start_date, req.end_date),
    )
    data.save(frame, req)
    return data


def test_delayed_execution_and_cost(cache):
    # Signal on Tuesday after close. Enter on Wednesday at 220, exit at 121.
    result = baseline(cache, req, lookback=1, cost_bps=10)
    assert result["net_return_pct"] == pytest.approx(100 * (121 / 220 * 0.999**2 - 1))
    assert result["benchmark_return_pct"] == pytest.approx(21)
    assert result["round_trips"] == 1
    with pytest.raises(ValueError):
        baseline(cache, req, "QQQ", lookback=1)


def test_comparison(cache, tmp_path, capsys):
    data = cache.load(req)
    ref = pd.DataFrame({"Date": data.index, "Close": data.close})
    path = tmp_path / "ref.csv"
    ref.to_csv(path, index=False)
    assert (
        main(["compare-data", "SPY", "--csv", str(path), "--cache-dir", str(tmp_path)])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["compared"] == 5
    ref.iloc[0, 1] = 50.0
    result = compare(cache, "SPY", ref.drop(ref.index[1]))
    assert not result["passed"]
    assert result["mismatches"] == ["2024-07-01"] and result["missing_reference"] == [
        "2024-07-02"
    ]
    with pytest.raises(ValueError):
        compare(cache, "SPY", pd.concat([ref, ref]))
    assert cache.load(req).equals(data)


def test_alpha(monkeypatch, cache):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "dummy")

    def fetch(url, params, **kwargs):
        assert (
            params["function"] == "TIME_SERIES_DAILY"
            and params["outputsize"] == "compact"
        )

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "Meta Data": {"2. Symbol": "SPY"},
                    "Time Series (Daily)": {
                        "2024-07-01": {"4. close": "100"},
                        "2024-07-02": {"4. close": "110"},
                    },
                }

        return Response()

    monkeypatch.setattr(requests, "get", fetch)
    assert compare(cache, "SPY", alpha_daily("SPY"))["passed"]

    def down(*args, **kwargs):
        raise requests.Timeout("secret dummy")

    monkeypatch.setattr(requests, "get", down)
    with pytest.raises(ValueError) as exc:
        alpha_daily("SPY")
    assert "dummy" not in str(exc.value)


def test_intervals(tmp_path, cache):
    path = tmp_path / "members.csv"
    path.write_text(
        "ticker,company,start_date,end_date\nSPY,Test,2024-07-01,2024-07-03\nOLD,Gone,2024-07-01,2024-07-02\nNEW,Future,2025-01-01,\nR,One,2024-07-01,2024-07-02\nR,Two,2024-07-03,\n"
    )
    rows = list(audit(path, req.start_date, req.end_date, cache))
    assert [r["status"] for r in rows] == [
        "unavailable",
        "verify_identity",
        "verify_identity",
        "complete",
    ]
    assert rows[-1]["exited"] and rows[-1]["last"] == "2024-07-02"
    path.write_text(path.read_text() + "R,Three,2024-07-01,\n")
    with pytest.raises(ValueError):
        list(audit(path, req.start_date, req.end_date, cache))


def test_watchlist_is_scoped():
    from src.universe.catalog import approved_symbols, validate_symbols, with_watchlist

    prior = approved_symbols()
    with with_watchlist(["AAPL", "SPY"]):
        assert not validate_symbols(["aapl"])
        assert approved_symbols() == prior | {"AAPL"}
        assert validate_symbols(["NOTREAL"])
    assert approved_symbols() == prior
    with pytest.raises(ValueError):
        with with_watchlist(["NOTREAL"]):
            pass


def test_example_watchlist():
    from pathlib import Path
    from src.data.providers import checked_symbol
    from src.universe.catalog import approved_symbols

    path = Path(__file__).resolve().parents[1] / "examples" / "us-watchlist.txt"
    symbols = path.read_text().splitlines()
    assert len(symbols) == len(set(symbols)) == 262
    assert all(checked_symbol(symbol) == symbol for symbol in symbols)
    assert approved_symbols() <= set(symbols)
