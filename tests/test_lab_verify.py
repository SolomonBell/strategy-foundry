import pandas as pd
import pytest

from src.lab.verify import compare_equity


def test_detect_divergence():
    dates = pd.date_range("2025-01-01", periods=2)
    assert compare_equity([1, 2], [1, 2], dates)["passed"]
    assert compare_equity([1, 2], [1, 1.9], dates)["first_mismatch"] == "2025-01-02"
    with pytest.raises(ValueError):
        compare_equity([1, 2], [1], dates)
