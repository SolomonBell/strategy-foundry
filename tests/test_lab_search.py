import pytest

from src.lab.search import candidates, learner


def test_model_responds_to_feedback():
    rules = candidates(4, 2)

    def run(s):
        return learner(4)(lambda r: {"sharpe": s, "drawdown_pct": 5}, rules)

    a, b = run(-2), run(2)
    assert a[0]["rule"] == b[0]["rule"]
    assert a[1]["prediction"] != b[1]["prediction"]
    assert a[2]["rule"] != b[2]["rule"]
    assert len({row["rule"] for row in a}) == 4
    assert "Nonpositive" in a[0]["critique"]
    assert a == run(-2)


def test_limits():
    with pytest.raises(ValueError):
        learner(0)
    with pytest.raises(ValueError):
        candidates(2, 3)
