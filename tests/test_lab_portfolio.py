import pandas as pd
import pytest

from src.lab.portfolio import Rule, simulate


def test_prior_signal_and_both_sides():
    f = pd.DataFrame({"A": [10, 20, 10, 11, 10], "B": [10, 9, 18, 18, 36]})
    r = simulate(f, Rule(1, 1, 1), 2, 5, 10)
    assert r.turnover.tolist() == pytest.approx([1, 2, 1])
    assert (1 + r["return"]).prod() == pytest.approx(0.999 * 1.1 * 0.998 * 2 * 0.999)
    assert r.exposure.iloc[-1] == 0


def test_drift_and_cash():
    f = pd.DataFrame({"A": [10, 20, 20], "B": [10, 10, 10]})
    r = simulate(f, Rule(1, 2, 1, "equal"), 0, 3, 0)
    assert r.turnover.iloc[1] == pytest.approx(1 / 3)
    f = pd.DataFrame({"A": [10, 20, 21, 42], "B": [10, 9, 10, 16]})
    r = simulate(f, Rule(1, 2), 2, 4, 0)
    assert r.exposure.iloc[0] == 0.5
    assert r["return"].iloc[1] == pytest.approx(0.5)


def test_invalid():
    with pytest.raises(ValueError):
        simulate(pd.DataFrame({"A": [1, 2, 3]}), Rule(), 0, 3)
    with pytest.raises(ValueError):
        Rule(0)
