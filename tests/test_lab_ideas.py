import pytest

from src.lab.ideas import draft
from src.lab.search import candidates


def test_draft():
    r = draft(
        "63-day momentum on QQQ, GLD and TLT, top 2 monthly vs SPY at 5 bps",
        {"QQQ", "GLD", "TLT", "SPY"},
    )
    assert r == {
        "style": "momentum",
        "lookback": 63,
        "symbols": ["QQQ", "GLD", "TLT"],
        "holdings": 2,
        "benchmark": "SPY",
        "rebalance": 21,
        "cost": 5,
    }
    assert len(candidates(3, 2, "momentum", 21, 63)) == 1
    for bad in (
        "short QQQ momentum",
        "QQQ and UNKNOWN reversal",
        "option QQQ",
        "QQQ reversal top 9",
    ):
        with pytest.raises(ValueError):
            draft(bad, {"QQQ"})


@pytest.mark.parametrize(
    "text",
    [
        "QQQ and Z momentum",
        "QQQ momentum at -5 bps",
        "QQQ momentum weekly every 3 days",
        "QQQ GLD SPY pairs",
        "QQQ momentum monthly weekly",
    ],
)
def test_reject_ambiguous_drafts(text):
    with pytest.raises(ValueError):
        draft(text, {"QQQ", "GLD", "SPY"})
