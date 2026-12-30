"""Tests for src/data/cache.py — DataCache."""

from datetime import date

import pandas as pd

from src.data.cache import DataCache
from src.data.providers import MarketDataRequest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_request(symbol: str = "SPY", frequency: str = "daily") -> MarketDataRequest:
    return MarketDataRequest(
        symbol=symbol,
        start_date=date(2015, 1, 5),
        end_date=date(2015, 1, 9),
        frequency=frequency,
    )


def _make_ohlcv_df(rows: int = 5) -> pd.DataFrame:
    index = pd.date_range("2015-01-05", periods=rows, freq="B", name="date")
    return pd.DataFrame(
        {
            "open":      [100.0 + i for i in range(rows)],
            "high":      [102.0 + i for i in range(rows)],
            "low":       [98.0 + i for i in range(rows)],
            "close":     [101.0 + i for i in range(rows)],
            "adj_close": [101.0 + i for i in range(rows)],
            "volume":    [1_000_000 + i * 1000 for i in range(rows)],
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# DataCache construction
# ---------------------------------------------------------------------------


def test_cache_dir_stored(tmp_path):
    cache = DataCache(tmp_path)
    assert cache.cache_dir == tmp_path


def test_cache_dir_accepts_string(tmp_path):
    cache = DataCache(str(tmp_path))
    assert cache.cache_dir == tmp_path


# ---------------------------------------------------------------------------
# cache_path
# ---------------------------------------------------------------------------


def test_cache_path_symbol_uppercased(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("spy", "daily")
    assert "SPY" in p.name


def test_cache_path_includes_frequency_dir(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("SPY", "daily")
    assert "daily" in str(p)


def test_cache_path_is_parquet(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("SPY", "daily")
    assert p.suffix == ".parquet"


def test_cache_path_weekly_in_weekly_dir(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("SPY", "weekly")
    assert "weekly" in str(p)


def test_cache_path_monthly_in_monthly_dir(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("SPY", "monthly")
    assert "monthly" in str(p)


def test_cache_path_default_frequency_daily(tmp_path):
    cache = DataCache(tmp_path)
    p = cache.cache_path("SPY")
    assert "daily" in str(p)


def test_cache_path_for_request_matches_cache_path(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request(symbol="QQQ", frequency="weekly")
    assert cache.cache_path_for_request(req) == cache.cache_path("QQQ", "weekly")


# ---------------------------------------------------------------------------
# exists
# ---------------------------------------------------------------------------


def test_exists_returns_false_when_no_file(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    assert cache.exists(req) is False


def test_exists_returns_true_after_save(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    df = _make_ohlcv_df()
    cache.save(df, req)
    assert cache.exists(req) is True


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------


def test_save_returns_path(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    path = cache.save(_make_ohlcv_df(), req)
    assert path.exists()


def test_save_creates_parent_directories(tmp_path):
    cache = DataCache(tmp_path / "nested" / "cache")
    req = _make_request()
    path = cache.save(_make_ohlcv_df(), req)
    assert path.exists()


def test_save_creates_parquet_file(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    path = cache.save(_make_ohlcv_df(), req)
    assert path.suffix == ".parquet"


def test_save_different_symbols_different_files(tmp_path):
    cache = DataCache(tmp_path)
    req_spy = _make_request(symbol="SPY")
    req_qqq = _make_request(symbol="QQQ")
    cache.save(_make_ohlcv_df(), req_spy)
    cache.save(_make_ohlcv_df(), req_qqq)
    assert cache.cache_path_for_request(req_spy) != cache.cache_path_for_request(req_qqq)
    assert cache.exists(req_spy)
    assert cache.exists(req_qqq)


def test_save_different_frequencies_different_files(tmp_path):
    cache = DataCache(tmp_path)
    req_daily = _make_request(frequency="daily")
    req_weekly = _make_request(frequency="weekly")
    cache.save(_make_ohlcv_df(), req_daily)
    cache.save(_make_ohlcv_df(1), req_weekly)
    assert cache.cache_path_for_request(req_daily) != cache.cache_path_for_request(req_weekly)


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------


def test_load_returns_none_when_no_file(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    assert cache.load(req) is None


def test_load_returns_dataframe_after_save(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    df = _make_ohlcv_df()
    cache.save(df, req)
    loaded = cache.load(req)
    assert isinstance(loaded, pd.DataFrame)


def test_load_roundtrip_columns(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    df = _make_ohlcv_df()
    cache.save(df, req)
    loaded = cache.load(req)
    assert set(loaded.columns) == set(df.columns)


def test_load_roundtrip_row_count(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    req = MarketDataRequest("SPY", date(2015, 1, 5), date(2015, 1, 13))
    df = _make_ohlcv_df(rows=7)
    cache.save(df, req)
    loaded = cache.load(req)
    assert len(loaded) == 7


def test_load_roundtrip_values(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    df = _make_ohlcv_df()
    cache.save(df, req)
    loaded = cache.load(req)
    pd.testing.assert_frame_equal(loaded, df, check_freq=False)


def test_load_roundtrip_index_name(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    df = _make_ohlcv_df()
    cache.save(df, req)
    loaded = cache.load(req)
    assert loaded.index.name == "date"


def test_load_roundtrip_weekly(tmp_path):
    cache = DataCache(tmp_path)
    req = MarketDataRequest("SPY", date(2015, 1, 5), date(2015, 1, 30), frequency="weekly")
    df = _make_ohlcv_df(rows=4)
    df.index = pd.date_range("2015-01-05", periods=4, freq="W-MON")
    cache.save(df, req)
    loaded = cache.load(req)
    assert len(loaded) == 4


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


def test_delete_returns_false_when_no_file(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    assert cache.delete(req) is False


def test_delete_returns_true_when_file_exists(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    cache.save(_make_ohlcv_df(), req)
    assert cache.delete(req) is True


def test_delete_removes_file(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    cache.save(_make_ohlcv_df(), req)
    cache.delete(req)
    assert cache.exists(req) is False


def test_delete_does_not_affect_other_symbols(tmp_path):
    cache = DataCache(tmp_path)
    req_spy = _make_request(symbol="SPY")
    req_qqq = _make_request(symbol="QQQ")
    cache.save(_make_ohlcv_df(), req_spy)
    cache.save(_make_ohlcv_df(), req_qqq)
    cache.delete(req_spy)
    assert cache.exists(req_qqq) is True


def test_double_delete_returns_false(tmp_path):
    cache = DataCache(tmp_path)
    req = _make_request()
    cache.save(_make_ohlcv_df(), req)
    cache.delete(req)
    assert cache.delete(req) is False
