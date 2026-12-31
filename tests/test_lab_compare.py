import pytest

from src.lab.compare import compare
from src.lab.portfolio import Rule
from tests.test_lab_walk import prices


def test_ranking_and_matching_periods():
    f = prices()
    report = compare(f, f.A, [Rule(1, 1, 1), Rule(2, 1, 2)], 5, 3, 0)
    assert len(report["ranking"]) == 4
    assert len(report["dates"]) == 6
    assert report["curves"]["Equal weight / 21d"] == pytest.approx(
        report["curves"]["Benchmark"]
    )
    v = 1
    for fold in report["folds"]:
        v *= 1 + fold["test_metrics"]["total_pct"] / 100
    assert report["curves"]["Walk-forward"][-1] == pytest.approx(v)
