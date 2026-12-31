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
