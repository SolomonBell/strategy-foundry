from src.lab.report import render
from src.lab.risk import metrics


def test_safe_report():
    row = dict(
        metrics([0, 0], [0, 0]),
        name="Walk-forward",
        excess_pp=0,
        adjusted_p=None,
        peak_participation_pct=0,
    )
    settings = {
        "symbols": ["Q"],
        "benchmark": "X",
        "start": "2015",
        "end": "2020",
        "train": 252,
        "test": 63,
        "rebalance": 21,
        "holdings": 1,
        "cost": 0,
        "spread": 0,
        "impact": 0,
        "capital": 0,
    }
    r = {
        "settings": settings,
        "ranking": [row],
        "folds": [],
        "unused": 0,
        "dates": ["a", "b"],
        "curves": {"Benchmark": [1, 1], "Walk-forward": [1, 1]},
        "diagnostics": {
            "flags": [],
            "median_sharpe_drop": None,
            "repetitions": 1,
            "tests": 1,
        },
        "scenarios": {"paths": 1000, "return_pct": [0] * 3, "loss_pct": 0, "seed": 1},
        "revision": {"name": "<script>bad</script>"},
    }
    html = render(r)
    assert "<script" not in html and "&lt;script&gt;" in html
    assert "polyline" in html and "nan" not in html
