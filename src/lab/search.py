"""Offline linear UCB research loop. Only training results go to the learner."""

import numpy as np

from .portfolio import Rule
from .styles import EXTRA


def candidates(n, holdings, style="both", rebalance=21, lookback=0):
    if not 1 <= holdings <= n or style not in {"both", "momentum", "reversal", *EXTRA}:
        raise ValueError("Select valid holdings and strategy family")
    if style == "pairs" and (n != 2 or holdings != 2):
        raise ValueError("Pairs require exactly two assets and two holdings")
    if style in EXTRA and lookback == 1:
        raise ValueError("Lookback too short")
    styles = ["momentum", "reversal"] if style == "both" else [style]
    return [
        Rule(days, k, rebalance, s)
        for s in styles
        for k in ([holdings] if lookback or style == "pairs" else sorted({1, holdings}))
        for days in ([lookback] if lookback else (21, 63, 126))
    ]


def learner(budget):
    if not 1 <= budget <= 24:
        raise ValueError("Trial budget must be 1 to 24")

    def select(evaluate, rules):
        features = []
        for r in rules:
            d = r.lookback / 126
            k = 1 / r.holdings
            direction = 1 if r.style == "momentum" else -1
            features.append(
                [1, d, d * d, k, direction, direction * d, direction * k, d * k]
            )
        x = np.array(features)
        gram = np.eye(x.shape[1])
        rewards = np.zeros(x.shape[1])
        remaining = list(range(len(x)))
        trace = []
        for _ in range(min(budget, len(rules))):
            model = np.linalg.solve(gram, rewards)
            prediction = x @ model
            uncertainty = np.sqrt(
                np.maximum(0, (x * np.linalg.solve(gram, x.T).T).sum(axis=1))
            )
            i = max(remaining, key=lambda j: prediction[j] + 0.65 * uncertainty[j])
            remaining.remove(i)
            result = evaluate(rules[i])
            sharpe = result["sharpe"]
            issues = []
            if sharpe is None:
                issues.append("No measurable variation")
            elif sharpe <= 0:
                issues.append("Nonpositive risk-adjusted return")
            if result["drawdown_pct"] > 20:
                issues.append("Drawdown above 20%")
            reward = (
                -3.0
                if sharpe is None
                else float(np.clip(sharpe, -3, 3)) - result["drawdown_pct"] / 100
            )
            gram += np.outer(x[i], x[i])
            rewards += reward * x[i]
            trace.append(
                {
                    "rule": rules[i].name,
                    "prediction": float(prediction[i]),
                    "training_sharpe": sharpe,
                    "reward": reward,
                    "critique": " · ".join(issues)
                    or "Positive Sharpe and drawdown within 20%",
                }
            )
        return trace

    return select
