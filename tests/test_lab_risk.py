import pytest

from src.lab.risk import metrics


def test_known_path():
    r = metrics([-0.2, 0.4, 0], [-0.1, 0.2, 0])
    assert r["beta"] == pytest.approx(2)
    assert r["drawdown_pct"] == pytest.approx(20)
    assert r["total_pct"] == pytest.approx(12)
    assert r["sortino"] == pytest.approx(84**0.5)
    assert r["calmar"] == pytest.approx(r["cagr_pct"] / 20)


def test_flat_and_mismatch():
    r = metrics([0, 0], [0, 0])
    for key in ["sharpe", "sortino", "calmar", "beta"]:
        assert r[key] is None
    with pytest.raises(ValueError):
        metrics([0.1, 0.2], [0.1])
