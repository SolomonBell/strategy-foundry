"""Tests for src/data/lean_converter.py — LeanConverter, write_lean_daily_zip, _df_to_lean_csv."""

import zipfile

import pandas as pd
import pytest

from src.data.lean_converter import (
    LeanConverter,
    _PRICE_SCALE,
    _df_to_lean_csv,
    write_lean_daily_zip,
)
from src.data.lean_data_manager import LeanDataManager


# ---------------------------------------------------------------------------
# DataFrame factory
# ---------------------------------------------------------------------------


def _make_df(rows: int = 5, start: str = "2015-01-05") -> pd.DataFrame:
    """Return a minimal valid OHLCV DataFrame with a business-day DatetimeIndex."""
    index = pd.date_range(start, periods=rows, freq="B", name="date")
    return pd.DataFrame(
        {
            "open":      [204.0 + i for i in range(rows)],
            "high":      [206.0 + i for i in range(rows)],
            "low":       [202.0 + i for i in range(rows)],
            "close":     [205.0 + i for i in range(rows)],
            "adj_close": [186.0 + i for i in range(rows)],  # extra column — should be ignored
            "volume":    [60_000_000 + i * 1_000 for i in range(rows)],
        },
        index=index,
    )


def _parse_rows(csv: str) -> list[list[str]]:
    """Parse a LEAN CSV string into a list of column-value lists."""
    return [line.split(",") for line in csv.strip().splitlines()]


# ---------------------------------------------------------------------------
# _df_to_lean_csv — validation
# ---------------------------------------------------------------------------


def test_to_lean_csv_raises_on_empty():
    df = pd.DataFrame(
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex([], name="date"),
    )
    with pytest.raises(ValueError, match="empty"):
        _df_to_lean_csv(df)


def test_to_lean_csv_raises_on_missing_open():
    df = _make_df().drop(columns=["open"])
    with pytest.raises(ValueError, match="open"):
        _df_to_lean_csv(df)


def test_to_lean_csv_raises_on_missing_close():
    df = _make_df().drop(columns=["close"])
    with pytest.raises(ValueError, match="close"):
        _df_to_lean_csv(df)


def test_to_lean_csv_raises_on_missing_volume():
    df = _make_df().drop(columns=["volume"])
    with pytest.raises(ValueError, match="volume"):
        _df_to_lean_csv(df)


def test_to_lean_csv_raises_on_non_datetime_index():
    df = _make_df()
    df = df.reset_index(drop=True)  # integer RangeIndex
    with pytest.raises(TypeError, match="DatetimeIndex"):
        _df_to_lean_csv(df)


# ---------------------------------------------------------------------------
# _df_to_lean_csv — format
# ---------------------------------------------------------------------------


def test_to_lean_csv_row_count_matches_df():
    df = _make_df(rows=7)
    csv = _df_to_lean_csv(df)
    rows = _parse_rows(csv)
    assert len(rows) == 7


def test_to_lean_csv_has_six_columns_per_row():
    df = _make_df(rows=3)
    csv = _df_to_lean_csv(df)
    for row in _parse_rows(csv):
        assert len(row) == 6, f"Expected 6 columns, got {len(row)}: {row}"


def test_to_lean_csv_no_header_row():
    df = _make_df(rows=1)
    csv = _df_to_lean_csv(df)
    first_col = csv.splitlines()[0].split(",")[0]
    # First column is a date string like "20150105 00:00", not a header label
    assert first_col != "date"
    assert first_col[0].isdigit()


def test_to_lean_csv_adj_close_not_in_output():
    df = _make_df(rows=1)
    assert "adj_close" in df.columns
    csv = _df_to_lean_csv(df)
    # CSV must have exactly 6 columns: date, open, high, low, close, volume
    row = _parse_rows(csv)[0]
    assert len(row) == 6


# ---------------------------------------------------------------------------
# _df_to_lean_csv — date format (LEAN spec: DateFormat.TwelveCharacter = "yyyyMMdd HH:mm")
# ---------------------------------------------------------------------------


def test_to_lean_csv_date_format_is_yyyymmdd_hhmm():
    """LEAN expects 'yyyyMMdd HH:mm', verified against LeanDataTests.cs."""
    df = _make_df(rows=1, start="2015-01-05")
    csv = _df_to_lean_csv(df)
    date_col = _parse_rows(csv)[0][0]
    assert date_col == "20150105 00:00"


def test_to_lean_csv_date_format_second_row():
    """Each row carries the correct date for its bar."""
    df = _make_df(rows=2, start="2015-01-05")
    csv = _df_to_lean_csv(df)
    rows = _parse_rows(csv)
    assert rows[0][0] == "20150105 00:00"
    assert rows[1][0] == "20150106 00:00"  # next business day


def test_to_lean_csv_date_format_matches_lean_test_case():
    """Exact match against the LEAN test case from LeanDataTests.cs:
    TradeBar(2016-02-18, SPY, open=1, high=2, low=3, close=4, vol=5, 1-day)
    → '20160218 00:00,10000,20000,30000,40000,5'
    """
    index = pd.DatetimeIndex(["2016-02-18"], name="date")
    df = pd.DataFrame(
        {"open": [1.0], "high": [2.0], "low": [3.0], "close": [4.0], "volume": [5.0]},
        index=index,
    )
    csv = _df_to_lean_csv(df)
    row = csv.strip()
    assert row == "20160218 00:00,10000,20000,30000,40000,5"


def test_to_lean_csv_date_is_14_characters():
    """'yyyyMMdd HH:mm' = 14 characters."""
    df = _make_df(rows=1)
    csv = _df_to_lean_csv(df)
    date_col = _parse_rows(csv)[0][0]
    assert len(date_col) == 14


def test_to_lean_csv_date_ends_with_00_00():
    """Daily bars always have midnight time component."""
    df = _make_df(rows=3)
    csv = _df_to_lean_csv(df)
    for row in _parse_rows(csv):
        assert row[0].endswith(" 00:00"), f"Unexpected time in date: {row[0]!r}"


def test_to_lean_csv_sorted_by_date():
    """Unsorted input is sorted in output."""
    df = _make_df(rows=5, start="2015-01-05")
    df_reversed = df.iloc[::-1].copy()
    csv = _df_to_lean_csv(df_reversed)
    rows = _parse_rows(csv)
    date_values = [r[0] for r in rows]
    # "yyyyMMdd HH:mm" strings sort lexicographically in chronological order
    assert date_values == sorted(date_values)


# ---------------------------------------------------------------------------
# _df_to_lean_csv — price scaling
# ---------------------------------------------------------------------------


def test_to_lean_csv_open_scaled_by_price_scale():
    df = _make_df(rows=1)  # open = 204.0
    csv = _df_to_lean_csv(df)
    open_val = int(_parse_rows(csv)[0][1])
    assert open_val == int(round(204.0 * _PRICE_SCALE))


def test_to_lean_csv_high_scaled():
    df = _make_df(rows=1)  # high = 206.0
    csv = _df_to_lean_csv(df)
    high_val = int(_parse_rows(csv)[0][2])
    assert high_val == int(round(206.0 * _PRICE_SCALE))


def test_to_lean_csv_low_scaled():
    df = _make_df(rows=1)  # low = 202.0
    csv = _df_to_lean_csv(df)
    low_val = int(_parse_rows(csv)[0][3])
    assert low_val == int(round(202.0 * _PRICE_SCALE))


def test_to_lean_csv_close_scaled():
    df = _make_df(rows=1)  # close = 205.0
    csv = _df_to_lean_csv(df)
    close_val = int(_parse_rows(csv)[0][4])
    assert close_val == int(round(205.0 * _PRICE_SCALE))


def test_to_lean_csv_volume_not_scaled():
    df = _make_df(rows=1)  # volume = 60_000_000
    csv = _df_to_lean_csv(df)
    volume_val = int(_parse_rows(csv)[0][5])
    assert volume_val == 60_000_000


def test_to_lean_csv_price_scale_is_10000():
    assert _PRICE_SCALE == 10_000


def test_to_lean_csv_fractional_price_rounded():
    index = pd.DatetimeIndex(["2015-01-05"], name="date")
    df = pd.DataFrame(
        {"open": [204.567], "high": [206.123], "low": [202.999], "close": [205.001], "volume": [1_000_000]},
        index=index,
    )
    csv = _df_to_lean_csv(df)
    row = _parse_rows(csv)[0]
    # Columns 1-5 (open, high, low, close, volume) must be integers
    # Column 0 is the date string "yyyyMMdd HH:mm"
    for col in row[1:]:
        assert col.strip().lstrip("-").isdigit(), f"Non-integer column: {col}"


def test_to_lean_csv_price_volume_columns_are_integers():
    """Columns 1-5 (OHLCV) must be integer strings; column 0 is the date."""
    df = _make_df(rows=3)
    csv = _df_to_lean_csv(df)
    for row in _parse_rows(csv):
        for val in row[1:]:
            assert val.strip().lstrip("-").isdigit(), f"Non-integer value: {val!r}"


# ---------------------------------------------------------------------------
# write_lean_daily_zip
# ---------------------------------------------------------------------------


def test_write_lean_daily_zip_creates_file(tmp_path):
    df = _make_df()
    output = tmp_path / "daily" / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    assert output.exists()


def test_write_lean_daily_zip_creates_parent_dirs(tmp_path):
    df = _make_df()
    output = tmp_path / "data" / "equity" / "usa" / "daily" / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    assert output.exists()


def test_write_lean_daily_zip_is_valid_zip(tmp_path):
    df = _make_df()
    output = tmp_path / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    assert zipfile.is_zipfile(output)


def test_write_lean_daily_zip_contains_one_file(tmp_path):
    df = _make_df()
    output = tmp_path / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    with zipfile.ZipFile(output) as zf:
        assert len(zf.namelist()) == 1


def test_write_lean_daily_zip_inner_filename_is_lowercase_csv(tmp_path):
    df = _make_df()
    output = tmp_path / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    with zipfile.ZipFile(output) as zf:
        assert zf.namelist()[0] == "spy.csv"


def test_write_lean_daily_zip_inner_filename_uppercased_symbol(tmp_path):
    df = _make_df()
    output = tmp_path / "qqq.zip"
    write_lean_daily_zip(df, "QQQ", output)
    with zipfile.ZipFile(output) as zf:
        assert zf.namelist()[0] == "qqq.csv"


def test_write_lean_daily_zip_csv_content_has_correct_rows(tmp_path):
    df = _make_df(rows=5)
    output = tmp_path / "spy.zip"
    write_lean_daily_zip(df, "SPY", output)
    with zipfile.ZipFile(output) as zf:
        content = zf.read("spy.csv").decode()
    assert len(_parse_rows(content)) == 5


def test_write_lean_daily_zip_returns_output_path(tmp_path):
    df = _make_df()
    output = tmp_path / "spy.zip"
    result = write_lean_daily_zip(df, "SPY", output)
    assert result == output


def test_write_lean_daily_zip_overwrite_existing(tmp_path):
    df_small = _make_df(rows=2)
    df_large = _make_df(rows=10)
    output = tmp_path / "spy.zip"
    write_lean_daily_zip(df_small, "SPY", output)
    write_lean_daily_zip(df_large, "SPY", output)
    with zipfile.ZipFile(output) as zf:
        content = zf.read("spy.csv").decode()
    assert len(_parse_rows(content)) == 10


# ---------------------------------------------------------------------------
# LeanConverter.convert_daily_equity — path calculation
# ---------------------------------------------------------------------------


def test_convert_daily_equity_output_path(tmp_path):
    df = _make_df()
    converter = LeanConverter()
    result = converter.convert_daily_equity(df, "SPY", tmp_path)
    expected = tmp_path / "data" / "equity" / "usa" / "daily" / "spy.zip"
    assert result == expected


def test_convert_daily_equity_symbol_lowercased_in_path(tmp_path):
    df = _make_df()
    result = LeanConverter().convert_daily_equity(df, "QQQ", tmp_path)
    assert result.name == "qqq.zip"


def test_convert_daily_equity_creates_file(tmp_path):
    df = _make_df()
    result = LeanConverter().convert_daily_equity(df, "SPY", tmp_path)
    assert result.exists()


def test_convert_daily_equity_creates_all_parent_dirs(tmp_path):
    df = _make_df()
    workspace = tmp_path / "lean-workspace"  # doesn't exist yet
    result = LeanConverter().convert_daily_equity(df, "SPY", workspace)
    assert result.exists()


def test_convert_daily_equity_custom_market(tmp_path):
    df = _make_df()
    result = LeanConverter().convert_daily_equity(df, "SPY", tmp_path, market="uk")
    assert "uk" in str(result)


def test_convert_daily_equity_custom_security_type(tmp_path):
    df = _make_df()
    result = LeanConverter().convert_daily_equity(df, "SPY", tmp_path, security_type="forex")
    assert "forex" in str(result)


def test_convert_daily_equity_zip_is_valid(tmp_path):
    df = _make_df()
    result = LeanConverter().convert_daily_equity(df, "SPY", tmp_path)
    assert zipfile.is_zipfile(result)


def test_convert_daily_equity_inner_csv_has_correct_row_count(tmp_path):
    df = _make_df(rows=8)
    result = LeanConverter().convert_daily_equity(df, "SPY", tmp_path)
    with zipfile.ZipFile(result) as zf:
        content = zf.read("spy.csv").decode()
    assert len(_parse_rows(content)) == 8


# ---------------------------------------------------------------------------
# Integration: data-check detects converted file as FOUND
# ---------------------------------------------------------------------------


def test_converted_file_detected_by_lean_data_manager(tmp_path):
    """After convert_daily_equity(), LeanDataManager.data_exists() returns True."""
    df = _make_df(rows=5)
    workspace = tmp_path / "lean-workspace"
    LeanConverter().convert_daily_equity(df, "SPY", workspace)

    manager = LeanDataManager(workspace)
    from src.data.lean_data_manager import LeanDataRequirement

    req = LeanDataRequirement(
        symbol="SPY",
        market="usa",
        security_type="equity",
        resolution="daily",
        expected_path="data/equity/usa/daily/spy.zip",
    )
    assert manager.data_exists(req) is True


def test_converted_file_absent_before_conversion(tmp_path):
    workspace = tmp_path / "lean-workspace"
    manager = LeanDataManager(workspace)
    from src.data.lean_data_manager import LeanDataRequirement

    req = LeanDataRequirement(
        symbol="SPY",
        market="usa",
        security_type="equity",
        resolution="daily",
        expected_path="data/equity/usa/daily/spy.zip",
    )
    assert manager.data_exists(req) is False


def test_convert_two_symbols_both_detected(tmp_path):
    workspace = tmp_path / "lean-workspace"
    converter = LeanConverter()
    converter.convert_daily_equity(_make_df(rows=5), "SPY", workspace)
    converter.convert_daily_equity(_make_df(rows=5), "QQQ", workspace)

    manager = LeanDataManager(workspace)
    from src.data.lean_data_manager import LeanDataRequirement

    spy_req = LeanDataRequirement("SPY", "usa", "equity", "daily", "data/equity/usa/daily/spy.zip")
    qqq_req = LeanDataRequirement("QQQ", "usa", "equity", "daily", "data/equity/usa/daily/qqq.zip")
    assert manager.data_exists(spy_req) is True
    assert manager.data_exists(qqq_req) is True
