from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from src.data.cache import DataCache
from src.data.providers import MarketDataRequest
from src.data.sessions import expected
from src.data.sync import bulk, sync

r = MarketDataRequest("SPY", date(2024, 1, 2), date(2024, 1, 12))


class Source:
    provider_name = "yahoo"

    def __init__(self):
        self.calls = []
        self.price = 100

    def supports(self, req):
        return True

    def fetch(self, req):
        self.calls.append(req)
        return pd.DataFrame(
            dict(
                open=100, high=101, low=99, close=100, adj_close=self.price, volume=55
            ),
            index=expected(req.start_date, req.end_date, req.frequency),
        )


def test_repair_and_resume(tmp_path):
    cache = DataCache(tmp_path)
    provider = Source()
    original = provider.fetch(r)
    cache.save(original.drop(original.index[3]), r)
    frame, gaps, hit = sync(cache, r, provider)
    assert not gaps and not hit
    assert provider.calls[-1] == replace(
        r, start_date=date(2024, 1, 4), end_date=date(2024, 1, 8)
    )
    pd.testing.assert_frame_equal(original, frame, check_freq=False)
    assert sync(cache, r, provider)[2] and len(provider.calls) == 2


def test_revision(tmp_path):
    cache = DataCache(tmp_path)
    provider = Source()
    sync(cache, r, provider)
    provider.price = 90
    new = replace(r, start_date=date(2024, 1, 16), end_date=date(2024, 1, 17))
    sync(cache, new, provider)
    assert provider.calls[-2].start_date == r.end_date
    assert provider.calls[-1].start_date == r.start_date
    assert cache.load(r).adj_close.eq(90).all()
    provider.price = 88
    fetch = provider.fetch
    provider.fetch = lambda req: fetch(req).iloc[1:]
    with pytest.raises(ValueError, match="retained"):
        sync(cache, new, provider, True)
    assert cache.load(r).adj_close.eq(90).all()


def test_batch(tmp_path):
    names = ["X" + str(i) for i in range(101)] + ["X0", "../bad"]
    results = list(bulk(names, r.start_date, r.end_date, tmp_path, Source(), delay=0))
    assert len(results) == 102
    assert results[-1]["status"] == "failed"
    assert all(row["status"] == "complete" for row in results[:-1])


def test_intraday(tmp_path):
    provider = Source()
    cache = DataCache(tmp_path)
    req = replace(
        r, frequency="5m", start_date=date(2024, 11, 29), end_date=date(2024, 11, 29)
    )
    fetch = provider.fetch
    provider.fetch = lambda req: fetch(req).iloc[:-2]
    frame, gaps, _ = sync(cache, req, provider)
    assert len(frame) == 40 and gaps == 2 and cache.load(req) is None
    assert len(sync(cache, req, Source())[0]) == 42
    days = expected(date(2024, 3, 8), date(2024, 3, 11), "1h")
    assert days[0].hour == 14 and days[7].hour == 13
