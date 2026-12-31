"""All windows end at the close before execution."""

import numpy as np

EXTRA = {"pairs", "mean_reversion", "factor"}


def zscore(window):
    sd = window.std(axis=0)
    return (window[-1] - window.mean(axis=0)) / np.where(sd > 1e-12, sd, np.inf)


def allocation(window, style, k):
    if len(window) < 3:
        raise ValueError("Use a lookback of at least two sessions")
    log = np.log(window)
    if style == "pairs":
        if window.shape[1] != 2 or k != 2:
            raise ValueError("Pairs require exactly two assets and two holdings")
        z = zscore(log[:, 0] - log[:, 1])
        return np.array([-0.5, 0.5]) * np.sign(z) if abs(z) >= 1 else np.zeros(2)
    weights = np.zeros(window.shape[1])
    if style == "mean_reversion":
        signal = -zscore(log)
        eligible = np.flatnonzero(signal >= 1)
        picks = eligible[np.argsort(-signal[eligible], kind="stable")[:k]]
    else:
        # Standardize each price factor across symbols at the decision time.
        def scale(x):
            return (x - x.mean()) / max(x.std(), 1e-12)

        risk = np.diff(log, axis=0).std(axis=0)
        signal = scale(log[-1] - log[0]) - scale(risk)
        picks = np.argsort(-signal, kind="stable")[:k]
    weights[picks] = 1 / k
    return weights
