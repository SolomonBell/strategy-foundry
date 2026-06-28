"""Tests for src/data/providers.py — BaseDataProvider, MarketDataRequest, registry."""

from datetime import date
import pandas as pd
import pytest

from src.data.providers import (
    ALL_OHLCV_COLUMNS,
    OPTIONAL_OHLCV_COLUMNS,
    REQUIRED_OHLCV_COLUMNS,
    SUPPORTED_FREQUENCIES,
    BaseDataProvider,
    MarketDataRequest,
    available_providers,
    get_provider,
    register_provider,
    validate_ohlcv_dataframe,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ohlcv_df(rows: int = 3, include_adj_close: bool = True) -> pd.DataFrame:
    """Return a minimal valid OHLCV DataFrame."""
    data: dict = {
        "open":   [100.0 + i for i in range(rows)],
        "high":   [101.0 + i for i in range(rows)],
        "low":    [99.0 + i for i in range(rows)],
        "close":  [100.5 + i for i in range(rows)],
        "volume": [1_000_000 + i * 100 for i in range(rows)],
    }
    if include_adj_close:
        data["adj_close"] = [100.0 + i for i in range(rows)]
    index = pd.date_range("2015-01-05", periods=rows, freq="B", name="date")
    return pd.DataFrame(data, index=index)


class _ConcreteProvider(BaseDataProvider):
    """Minimal concrete implementation for testing the ABC interface."""

    @property
    def provider_name(self) -> str:
        return "test_provider"

    def fetch(self, request: MarketDataRequest) -> pd.DataFrame:
        return _make_ohlcv_df()

    def supports(self, request: MarketDataRequest) -> bool:
        return request.frequency == "daily"


# ---------------------------------------------------------------------------
# OHLCV column constants
# ---------------------------------------------------------------------------


def test_required_columns_contains_open():
    assert "open" in REQUIRED_OHLCV_COLUMNS


def test_required_columns_contains_high():
    assert "high" in REQUIRED_OHLCV_COLUMNS


def test_required_columns_contains_low():
    assert "low" in REQUIRED_OHLCV_COLUMNS


def test_required_columns_contains_close():
    assert "close" in REQUIRED_OHLCV_COLUMNS


def test_required_columns_contains_volume():
    assert "volume" in REQUIRED_OHLCV_COLUMNS


def test_optional_columns_contains_adj_close():
    assert "adj_close" in OPTIONAL_OHLCV_COLUMNS


def test_all_ohlcv_columns_is_union():
    assert REQUIRED_OHLCV_COLUMNS <= ALL_OHLCV_COLUMNS
    assert OPTIONAL_OHLCV_COLUMNS <= ALL_OHLCV_COLUMNS


def test_supported_frequencies_contains_daily():
    assert "daily" in SUPPORTED_FREQUENCIES


def test_supported_frequencies_contains_weekly():
    assert "weekly" in SUPPORTED_FREQUENCIES


def test_supported_frequencies_contains_monthly():
    assert "monthly" in SUPPORTED_FREQUENCIES


# ---------------------------------------------------------------------------
# validate_ohlcv_dataframe
# ---------------------------------------------------------------------------


def test_validate_passes_complete_ohlcv():
    validate_ohlcv_dataframe(_make_ohlcv_df())  # must not raise


def test_validate_passes_without_adj_close():
    validate_ohlcv_dataframe(_make_ohlcv_df(include_adj_close=False))


def test_validate_raises_on_missing_open():
    df = _make_ohlcv_df()
    with pytest.raises(ValueError, match="open"):
        validate_ohlcv_dataframe(df.drop(columns=["open"]))


def test_validate_raises_on_missing_close():
    df = _make_ohlcv_df()
    with pytest.raises(ValueError, match="close"):
        validate_ohlcv_dataframe(df.drop(columns=["close"]))


def test_validate_raises_on_missing_volume():
    df = _make_ohlcv_df()
    with pytest.raises(ValueError, match="volume"):
        validate_ohlcv_dataframe(df.drop(columns=["volume"]))


def test_validate_raises_on_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        validate_ohlcv_dataframe(pd.DataFrame(columns=["open", "high", "low", "close", "volume"]))


def test_validate_raises_listing_missing_columns():
    df = _make_ohlcv_df().drop(columns=["open", "close"])
    with pytest.raises(ValueError):
        validate_ohlcv_dataframe(df)


# ---------------------------------------------------------------------------
# MarketDataRequest
# ---------------------------------------------------------------------------


def test_market_data_request_basic():
    req = MarketDataRequest(
        symbol="SPY",
        start_date=date(2015, 1, 5),
        end_date=date(2022, 12, 30),
    )
    assert req.symbol == "SPY"
    assert req.start_date == date(2015, 1, 5)
    assert req.end_date == date(2022, 12, 30)
    assert req.frequency == "daily"
    assert req.adjusted is True


def test_market_data_request_symbol_uppercased():
    req = MarketDataRequest(
        symbol="spy",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 12, 31),
    )
    assert req.symbol == "SPY"


def test_market_data_request_symbol_stripped():
    req = MarketDataRequest(
        symbol="  SPY  ",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 12, 31),
    )
    assert req.symbol == "SPY"


def test_market_data_request_frozen():
    req = MarketDataRequest(
        symbol="SPY",
        start_date=date(2020, 1, 1),
        end_date=date(2020, 12, 31),
    )
    with pytest.raises(Exception):
        req.symbol = "QQQ"  # type: ignore[misc]


def test_market_data_request_equality():
    r1 = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31))
    r2 = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31))
    assert r1 == r2


def test_market_data_request_inequality_by_symbol():
    r1 = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31))
    r2 = MarketDataRequest("QQQ", date(2020, 1, 1), date(2020, 12, 31))
    assert r1 != r2


def test_market_data_request_rejects_empty_symbol():
    with pytest.raises(ValueError, match="symbol"):
        MarketDataRequest("", date(2020, 1, 1), date(2020, 12, 31))


def test_market_data_request_rejects_whitespace_symbol():
    with pytest.raises(ValueError, match="symbol"):
        MarketDataRequest("   ", date(2020, 1, 1), date(2020, 12, 31))


def test_market_data_request_rejects_start_after_end():
    with pytest.raises(ValueError, match="start_date"):
        MarketDataRequest("SPY", date(2020, 12, 31), date(2020, 1, 1))


def test_market_data_request_accepts_same_start_end():
    req = MarketDataRequest("SPY", date(2020, 6, 1), date(2020, 6, 1))
    assert req.start_date == req.end_date


def test_market_data_request_rejects_unsupported_frequency():
    with pytest.raises(ValueError, match="frequency"):
        MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="tick")


def test_market_data_request_weekly_frequency():
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="weekly")
    assert req.frequency == "weekly"


def test_market_data_request_monthly_frequency():
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="monthly")
    assert req.frequency == "monthly"


def test_market_data_request_adjusted_false():
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), adjusted=False)
    assert req.adjusted is False


# ---------------------------------------------------------------------------
# BaseDataProvider (via concrete subclass)
# ---------------------------------------------------------------------------


def test_concrete_provider_name():
    p = _ConcreteProvider()
    assert p.provider_name == "test_provider"


def test_concrete_provider_supports_daily():
    p = _ConcreteProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31))
    assert p.supports(req) is True


def test_concrete_provider_does_not_support_weekly():
    p = _ConcreteProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31), frequency="weekly")
    assert p.supports(req) is False


def test_concrete_provider_fetch_returns_dataframe():
    p = _ConcreteProvider()
    req = MarketDataRequest("SPY", date(2020, 1, 1), date(2020, 12, 31))
    df = p.fetch(req)
    assert isinstance(df, pd.DataFrame)


def test_abstract_provider_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseDataProvider()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------


def test_yahoo_registered_by_default():
    assert "yahoo" in available_providers()


def test_available_providers_returns_list():
    assert isinstance(available_providers(), list)


def test_get_provider_yahoo_returns_instance():
    provider = get_provider("yahoo")
    assert provider.provider_name == "yahoo"


def test_get_provider_unknown_raises():
    with pytest.raises(ValueError, match="Unknown"):
        get_provider("nonexistent_provider_xyz")


def test_register_provider_makes_it_available():
    class _DummyProvider(BaseDataProvider):
        @property
        def provider_name(self) -> str:
            return "dummy_test_xyz"

        def fetch(self, request: MarketDataRequest) -> pd.DataFrame:
            return _make_ohlcv_df()

        def supports(self, request: MarketDataRequest) -> bool:
            return True

    register_provider("dummy_test_xyz", _DummyProvider)
    assert "dummy_test_xyz" in available_providers()
    p = get_provider("dummy_test_xyz")
    assert p.provider_name == "dummy_test_xyz"


def test_get_provider_returns_new_instance_each_call():
    p1 = get_provider("yahoo")
    p2 = get_provider("yahoo")
    assert p1 is not p2
