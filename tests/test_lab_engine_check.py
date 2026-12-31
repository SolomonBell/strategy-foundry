import numpy as np
import pandas as pd
import pytest

from src.lab.engine_check import SYMBOLS, check, reference


def test_reconcile_rejects_missing_fills_and_bad_marks(tmp_path):
    bars = pd.DataFrame(
        100.0, index=pd.bdate_range("2020-01-01", periods=70), columns=SYMBOLS
    )
    bars["QQQ"] += np.arange(70)
    nav, fills = reference(bars, "momentum")
    assert len(fills) == 2
    assert fills[0][0] == str(bars.index[64].date())
    assert fills[0][2] == 450000 // 163
    assert nav[-1][1] == (1000000 + 5 * (450000 // 163)) * 10000
    (tmp_path / "state.txt").write_text("Completed")
    marks = tmp_path / "nav.csv"
    marks.write_text("".join(f"{d},{v / 10000}\n" for d, v in nav))
    path = tmp_path / "fills.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="fills"):
        check(tmp_path, bars, "momentum")
    path.write_text("".join(f"{d},{s},{q},{v / 10000}\n" for d, s, q, v in fills))
    assert check(tmp_path, bars, "momentum")["passed"]
    marks.write_text(marks.read_text().replace("1000000.0", "1000000.1", 1))
    with pytest.raises(ValueError, match="account values"):
        check(tmp_path, bars, "momentum")
