import pytest

from src.lab.scenarios import bootstrap


def test_paired_seed():
    curve = [0.9, 1.2, 1.1, 1.9]
    r = {"curves": {"Walk-forward": curve, "Benchmark": curve}}
    a = bootstrap(r, 251, 2, 16, 3)
    assert a == bootstrap(r, 251, 2, 16, 3)
    assert a["beat_pct"] == 0
    with pytest.raises(ValueError):
        bootstrap(r, 2, 5)


def test_constant_loss():
    r = {"curves": {"Walk-forward": [0.9, 0.81], "Benchmark": [1.0, 1.0]}}
    a = bootstrap(r, 50, 1, 0, 2)
    assert a["loss_pct"] == 100 and a["drawdown_p95_pct"] == pytest.approx(19)
    assert a["return_pct"] == pytest.approx([-19] * 3)
