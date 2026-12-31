import pytest

from src.lab.campaign import campaign, expand
from src.lab.search import candidates


def test_refinement():
    initial = candidates(2, 2, "momentum")

    def select(best):
        return campaign(initial, 6, 2)(
            lambda rule: {"sharpe": -abs(rule.lookback - best), "drawdown_pct": 3},
            expand(initial),
        )

    a, b = select(21), select(126)
    assert a[6]["round"] == 2 and "21d" in a[6]["parent"]
    assert a[6]["parent"] != b[6]["parent"]
    assert {x["rule"] for x in a[6:]} != {x["rule"] for x in b[6:]}
    assert len({x["rule"] for x in a}) == len(a)
    with pytest.raises(ValueError):
        campaign(initial, 6, 10)
