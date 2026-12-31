import numpy as np
import pandas as pd
import pytest

from src.lab.portfolio import Rule, simulate, target
from src.lab.search import candidates


def test_pairs_and_borrow():
    p = np.array([[10.0, 10.0], [10.0, 10.0], [20.0, 10.0], [20.0, 10.0], [18.0, 11.0]])
    r = Rule(2, 2, 10, "pairs")
    assert target(p, 3, r) == pytest.approx([-0.5, 0.5])
    result = simulate(pd.DataFrame(p), r, 3, 5, 0)
    assert result["return"].iloc[-1] == pytest.approx(0.1 - 0.015 / 252)
    with pytest.raises(ValueError):
        candidates(3, 2, "pairs")


def test_mean_and_factor():
    x = np.array([[10.0, 10.0], [10.0, 10.0], [5.0, 11.0], [1.0, 20.0]])
    assert target(x, 3, Rule(2, 1, 1, "mean_reversion")) == pytest.approx([1, 0])
    assert target(x, 3, Rule(2, 1, 1, "factor")) == pytest.approx([0, 1])
