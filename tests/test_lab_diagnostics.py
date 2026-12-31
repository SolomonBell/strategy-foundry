import numpy as np

from src.lab.diagnostics import inference


def test_null_and_insufficient():
    assert inference(np.zeros((500, 2))) == [None, None]
    assert inference(np.arange(100)[:, None]) == [None]


def test_one_sided():
    noise = np.random.default_rng(3).normal(0, 0.001, 500)
    a = np.column_stack([noise + 0.001, noise - 0.001, noise + 0.001])
    p = inference(a)
    assert p == inference(a)
    assert p[0] == p[2] and p[0] < 0.01 and p[1] > 0.99


def test_concentration_warning():
    from src.lab.diagnostics import diagnostics

    row = {"name": "Walk-forward"}
    study = {
        "settings": {"symbols": ["X", "Y"]},
        "curves": {"Walk-forward": [1.0, 1.1], "Benchmark": [1.0, 1.0]},
        "ranking": [row],
        "folds": [
            {
                "selected": {"holdings": 1},
                "train_metrics": {"sharpe": 1.2},
                "test_metrics": {"sharpe": 0.2},
            }
        ],
    }
    checks = diagnostics(study)
    assert checks["single_position_windows"] == 1
    assert any("Single-position" in flag for flag in checks["flags"])
    assert row["adjusted_p"] is None
