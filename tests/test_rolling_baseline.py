from datetime import date

import pandas as pd
import pytest

from src.cli import main
from src.data import DataCache, MarketDataRequest
from src.data.rolling import rolling
from src.data.sessions import expected


@pytest.fixture
def data(tmp_path):
    cache = DataCache(tmp_path)
    req = MarketDataRequest("SPY", date(2024, 7, 1), date(2024, 7, 10))
    series = pd.Series(
        [80.0, 90.0, 100.0, 110.0, 220.0, 242.0, 242.0],
        index=expected(req.start_date, req.end_date),
    )
    frame = pd.DataFrame(
        {key: series for key in ("open", "high", "low", "close", "adj_close")}
    )
    frame["volume"] = 100
    cache.save(frame, req)
    return cache, req


def test_windows(data):
    free, paid = rolling(*data, lookback=1, window=3, step=2, costs=[10, 0, 10])[
        "scenarios"
    ]
    first, last = free["windows"]
    assert (
        first["start"] == "2024-07-03" and first["end"] == last["start"] == "2024-07-08"
    )
    assert last["end"] == "2024-07-10"
    assert first["net_return_pct"] == pytest.approx(120)
    assert last["net_return_pct"] == pytest.approx(10)
    assert paid["windows"][1]["net_return_pct"] == pytest.approx(
        (1.1 * 0.999**2 - 1) * 100
    )
    assert paid["windows"][1]["round_trips"] == 1
    assert paid["outperforming"] == 0


@pytest.mark.parametrize(
    "opts",
    [
        dict(step=0),
        dict(window=1),
        dict(costs=[]),
        dict(costs=[float("nan")]),
        dict(costs=[-1]),
        dict(window=100),
    ],
)
def test_invalid(data, opts):
    with pytest.raises(ValueError):
        rolling(*data, **opts)


def test_output(data, tmp_path):
    path = tmp_path / "report.html"
    args = [
        "rolling-baseline",
        "SPY",
        "--start",
        "2024-07-01",
        "--end",
        "2024-07-10",
        "--lookback",
        "1",
        "--window",
        "3",
        "--step",
        "2",
        "--cache-dir",
        str(tmp_path),
        "--html",
        str(path),
    ]
    assert main(args) == 0
    html = path.read_text()
    assert "2024-07-08" in html and "Overlapping windows" in html
    assert "<script" not in html and "https://" not in html
    path.write_text("existing")
    assert main(args) == 1 and path.read_text() == "existing"
