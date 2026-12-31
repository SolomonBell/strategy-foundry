import pandas as pd
import pytest

from src.lab.execution import Execution
from src.lab.portfolio import Rule, simulate


def test_execution():
    p = pd.DataFrame(
        {"A": [100.0, 100.0, 100.0]}, index=pd.date_range("2020-02-01", periods=3)
    )
    profile = Execution(5, 10000, 10, 100, 1, p * 10000)
    path = simulate(p, Rule(1, 1, 21, "equal"), 0, 3, profile)
    assert path.participation.iloc[0] == 1
    assert path.fee.iloc[0] == pytest.approx(0.002)
    profile.limit = 0.5
    with pytest.raises(ValueError, match="above"):
        simulate(p, Rule(1, 1, 21, "equal"), 0, 3, profile)
