import json
from datetime import date

import pandas as pd
import pytest

from src.cli import main
from src.data import DataCache, MarketDataRequest
from src.data.baseline import baseline
from src.data.sessions import expected


@pytest.fixture
def sample(tmp_path):
    request = MarketDataRequest("SPY", date(2024, 7, 1), date(2024, 7, 10))
    cache = DataCache(tmp_path)
    # July 4 is closed. July 6 and 7 are a weekend.
    prices = pd.Series(
        [80.0, 90.0, 100.0, 110.0, 220.0, 242.0, 242.0],
        index=expected(request.start_date, request.end_date),
    )
    frame = pd.DataFrame(
        {key: prices for key in ("open", "high", "low", "close", "adj_close")}
    )
    frame["volume"] = 123
    cache.save(frame, request)
    return cache, request


def test_holdout_cli(sample, tmp_path, capsys):
    assert (
        main(
            [
                "baseline",
                "SPY",
                "--start",
                "2024-07-01",
                "--end",
                "2024-07-10",
                "--lookback",
                "1",
                "--cost-bps",
                "10",
                "--holdout-start",
                "2024-07-06",
                "--cache-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    training = result["in_sample"]
    evaluation = result["out_of_sample"]
    assert training["end"] == "2024-07-05" and training["sessions"] == 4
    assert evaluation["start"] == "2024-07-08" and evaluation["sessions"] == 3
    assert evaluation["round_trips"] == 1
    assert evaluation["benchmark_return_pct"] == pytest.approx(10)
    # Exclude the jump into Monday, include Monday's entry cost and Wednesday's exit.
    net = 100 * (1.1 * 0.999**2 - 1)
    assert evaluation["net_return_pct"] == pytest.approx(net)
    assert evaluation["excess_return_pct"] == pytest.approx(net - 10)
    assert evaluation["max_drawdown_pct"] == pytest.approx(0.1)


def test_future_prices_cannot_change_training(sample):
    cache, req = sample

    def evaluate():
        return baseline(cache, req, lookback=1, holdout_start=date(2024, 7, 8))

    before = evaluate()
    frame = cache.load(req)
    frame.loc[frame.index[-1], ["open", "high", "low", "close", "adj_close"]] = 20.0
    cache.save(frame, req)
    after = evaluate()
    assert after["in_sample"] == before["in_sample"]
    assert after["out_of_sample"] != before["out_of_sample"]


@pytest.mark.parametrize("day", [1, 5, 10, 11])
def test_reject_short_windows(sample, day):
    with pytest.raises(ValueError, match="training sessions"):
        baseline(*sample, lookback=1, holdout_start=date(2024, 7, day))
