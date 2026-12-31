"""Daily risk statistics. 252 sessions per year, zero cash rate and downside target."""

import numpy as np


def ratio(top, bottom):
    return float(top / bottom) if bottom > 1e-14 else None


def metrics(returns, market):
    x, y = (np.asarray(a, dtype=float) for a in (returns, market))
    if (
        x.ndim != 1
        or x.shape != y.shape
        or len(x) < 2
        or not np.isfinite([x, y]).all()
        or np.min([x, y]) <= -1
    ):
        raise ValueError("Require aligned finite daily returns above -100%")
    wealth = np.r_[1.0, np.cumprod(1 + x)]
    drawdown = 1 - wealth / np.maximum.accumulate(wealth)
    loss = drawdown.max()
    annual = np.expm1(np.log1p(x).mean() * 252)
    sd = x.std(ddof=1)
    if not np.isfinite(annual) or not np.isfinite(wealth).all():
        raise ValueError("Return series exceeds numeric range")
    return {
        "total_pct": float(100 * (wealth[-1] - 1)),
        "cagr_pct": float(100 * annual),
        "volatility_pct": float(sd * np.sqrt(252) * 100),
        "drawdown_pct": float(100 * loss),
        "sharpe": ratio(x.mean() * np.sqrt(252), sd),
        "sortino": ratio(
            x.mean() * np.sqrt(252), np.sqrt(np.mean(np.minimum(x, 0) ** 2))
        ),
        "calmar": ratio(annual, loss),
        "beta": ratio(np.cov(x, y)[0, 1], y.var(ddof=1)),
    }
