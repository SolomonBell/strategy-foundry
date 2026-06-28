"""Tests for src/data/yahoo_provider.py — YahooFinanceProvider.

All tests use mocked yfinance.download so CI does not depend on Yahoo Finance
network access.  The mock returns a DataFrame matching yfinance 1.4.1's
output format: auto_adjust=False, multi_level_index=False.
"""

from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

from src.data.providers import MarketDataRequest, validate_ohlcv_dataframe
from src.data.yahoo_provider import YahooFinanceProvider, _normalize


# ---------------------------------------------------------------------------
# Mock DataFrame factory (matches yfinance 1.4.1 output format)
# ---------------------------------------------------------------------------


def _yf_raw(rows: int = 5) -> pd.DataFrame:
    """Return a DataFrame that mimics yfinance.download() output.

    Columns: Adj Close, Close, High, Low, Open, Volume
    Index:   DatetimeIndex named 'Date'
    """
    n = rows
    index = pd.DatetimeIndex(
        pd.date_range("2015-01-05", periods=n, freq="B"), name="Date"
    )
    return pd.DataFrame(
        {
            "Open":      [204.0 + i for i in range(n)],
            "High":      [206.0 + i for i in range(n)],
            "Low":       [202.0 + i for i in range(n)],
            "Close":     [205.0 + i for i in range(n)],
            "Adj Close": [186.0 + i for i in range(n)],
            "Volume":    [60_000_000 + i * 1_000 for i in range(n)],
        },
        index=index,
    )


def _yf_multiindex(rows: int = 3) -> pd.DataFrame:
    """Return a DataFrame with MultiIndex columns (yfinance edge case)."""
    raw = _yf_raw(rows)
    raw.columns = pd.MultiIndex.from_tuples(
        [(c, "SPY") for c in raw.columns]
    )
    return raw


# ---------------------------------------------------------------------------
# _normalize (unit tests — no mocking needed)
# ---------------------------------------------------------------------------


def test_normalize_renames_open():
    df = _normalize(_yf_raw())
    assert "open" in df.columns
    assert "Open" not in df.columns


def test_normalize_renames_high():
    df = _normalize(_yf_raw())
    assert "high" in df.columns


def test_normalize_renames_low():
    df = _normalize(_yf_raw())
    assert "low" in df.columns


def test_normalize_renames_close():
    df = _normalize(_yf_raw())
    assert "close" in df.columns


def test_normalize_renames_adj_close():
    df = _normalize(_yf_raw())
    assert "adj_close" in df.columns
    assert "Adj Close" not in df.columns


def test_normalize_renames_volume():
    df = _normalize(_yf_raw())
    assert "volume" in df.columns


def test_normalize_sets_date_index_name():
    df = _normalize(_yf_raw())
    assert df.index.name == "date"


def test_normalize_index_is_datetimeindex():
    df = _normalize(_yf_raw())
    assert isinstance(df.index, pd.DatetimeIndex)


def test_normalize_handles_multiindex_columns():
    df = _normalize(_yf_multiindex())
    # After flattening, columns should be lowercase OHLCV names
    assert "open" in df.columns
    assert "close" in df.columns


def test_normalize_output_passes_validate():
    df = _normalize(_yf_raw())
    validate_ohlcv_dataframe(df)  # must not raise


def test_normalize_drops_extra_columns():
    raw = _yf_raw()
    raw["Dividends"] = 0.0
    raw["Stock Splits"] = 0.0
    df = _normalize(raw)
    assert "dividends" not in df.columns
    assert "stock_splits" not in df.columns


def test_normalize_preserves_row_count():
    raw = _yf_raw(rows=10)
    df = _normalize(raw)
    assert len(df) == 10


# ---------------------------------------------------------------------------
# YahooFinanceProvider properties
# ---------------------------------------------------------------------------


def test_yahoo_provider_name():
    p = YahooFinanceProvider()
    assert p.provider_name == "yahoo"


def test_yahoo_supports_daily():
    p = YahooFinanceProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="daily")
    assert p.supports(req) is True


def test_yahoo_supports_weekly():
    p = YahooFinanceProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="weekly")
    assert p.supports(req) is True


def test_yahoo_supports_monthly():
    p = YahooFinanceProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="monthly")
    assert p.supports(req) is True


# ---------------------------------------------------------------------------
# YahooFinanceProvider.fetch — mocked
# ---------------------------------------------------------------------------


def _make_request(**kwargs) -> MarketDataRequest:
    defaults = dict(
        symbol="SPY",
        start_date=date(2015, 1, 5),
        end_date=date(2022, 12, 30),
        frequency="daily",
    )
    defaults.update(kwargs)
    return MarketDataRequest(**defaults)


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_returns_dataframe(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert isinstance(df, pd.DataFrame)


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_returns_lowercase_columns(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert all(c == c.lower() for c in df.columns)


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_has_required_ohlcv_columns(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert {"open", "high", "low", "close", "volume"} <= set(df.columns)


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_has_adj_close_column(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert "adj_close" in df.columns


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_index_is_datetimeindex(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert isinstance(df.index, pd.DatetimeIndex)


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_index_named_date(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert df.index.name == "date"


@patch("yfinance.download", return_value=_yf_raw(rows=5))
def test_fetch_correct_row_count(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert len(df) == 5


@patch("yfinance.download", return_value=pd.DataFrame())
def test_fetch_raises_on_empty_result(mock_dl):
    p = YahooFinanceProvider()
    with pytest.raises(ValueError, match="No data"):
        p.fetch(_make_request())


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_passes_auto_adjust_false(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request())
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("auto_adjust") is False


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_passes_multi_level_index_false(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request())
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("multi_level_index") is False


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_passes_progress_false(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request())
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("progress") is False


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_passes_correct_symbol(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request(symbol="QQQ"))
    call_args, _ = mock_dl.call_args
    assert "QQQ" in call_args


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_end_date_is_exclusive_plus_one(mock_dl):
    """yfinance end is exclusive — provider must add 1 day to end_date."""
    p = YahooFinanceProvider()
    end = date(2022, 12, 30)
    p.fetch(_make_request(end_date=end))
    _, call_kwargs = mock_dl.call_args
    expected_end = (end + timedelta(days=1)).isoformat()
    assert call_kwargs.get("end") == expected_end


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_start_date_passed_correctly(mock_dl):
    p = YahooFinanceProvider()
    start = date(2015, 1, 5)
    p.fetch(_make_request(start_date=start))
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("start") == start.isoformat()


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_daily_uses_1d_interval(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request(frequency="daily"))
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("interval") == "1d"


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_weekly_uses_1wk_interval(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request(frequency="weekly"))
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("interval") == "1wk"


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_monthly_uses_1mo_interval(mock_dl):
    p = YahooFinanceProvider()
    p.fetch(_make_request(frequency="monthly"))
    _, call_kwargs = mock_dl.call_args
    assert call_kwargs.get("interval") == "1mo"


@patch("yfinance.download", return_value=_yf_multiindex())
def test_fetch_handles_multiindex_columns(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    assert "open" in df.columns
    assert "close" in df.columns


@patch("yfinance.download", return_value=_yf_raw())
def test_fetch_output_passes_ohlcv_validation(mock_dl):
    p = YahooFinanceProvider()
    df = p.fetch(_make_request())
    validate_ohlcv_dataframe(df)  # must not raise
