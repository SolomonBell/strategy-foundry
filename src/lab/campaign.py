"""Bounded, deterministic refinement inside each training window."""

from dataclasses import replace

from .search import learner
from .walk import score


def expand(initial):
    return list(
        dict.fromkeys(
            [
                *initial,
                *(
                    replace(rule, lookback=d)
                    for rule in initial
                    for d in (10, 32, 42, 84, 105)
                ),
            ]
        )
    )


def campaign(initial, trials, rounds):
    if type(rounds) != int or not 1 <= rounds <= 5:
        raise ValueError("Use 1–5 campaign rounds")
    select = learner(trials)

    def search(evaluate, universe):
        trace = []
        results = {}

        def record(rule):
            result = evaluate(rule)
            results[rule] = result
            return result

        pool = initial
        parent = None
        for n in range(1, rounds + 1):
            batch = select(record, pool)
            for entry in batch:
                entry.update(round=n, parent=parent)
            trace.extend(batch)
            leader = max(results, key=lambda r: score(results[r]))
            parent = leader.name
            remaining = [r for r in universe if r not in results]
            if not remaining:
                break

            # Prefer neighboring lookbacks, preserve room for alternative position counts.
            def distance(r, leader=leader):
                return (
                    r.style != leader.style,
                    abs(r.lookback - leader.lookback)
                    + 10 * abs(r.holdings - leader.holdings),
                )

            pool = sorted(remaining, key=distance)[: max(2, trials + 1)]
        return trace

    return search
