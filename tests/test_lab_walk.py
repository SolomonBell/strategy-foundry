import pandas as pd
from src.lab.portfolio import Rule
from src.lab.walk import walk


def prices():
    return pd.DataFrame(
        dict(A=[10, 11, 9, 10, 11, 13, 12, 10, 8, 12, 13, 11, 12, 10, 9, 11]),
        index=pd.bdate_range("2020-01-01", periods=16),
    )


def test_no_lookahead():
    f = prices()
    rules = [Rule(1, 1, 1), Rule(2, 1, 2, "reversal")]
    a = walk(f, f.A, rules, 5, 3)
    f.iloc[8:, 0] = range(100, 108)
    b = walk(f, f.A, rules, 5, 3)
    assert a["folds"][0]["selected"] == b["folds"][0]["selected"]
    assert a["folds"][0]["train_metrics"] == b["folds"][0]["train_metrics"]
    assert a["unused"] == 2 and len(a["folds"]) == 2
    assert a["folds"][0]["end"] < a["folds"][1]["start"]
    assert a["folds"][0]["train_end"] < a["folds"][0]["start"]
