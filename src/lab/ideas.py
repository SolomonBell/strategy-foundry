"""Bounded plain-English drafts. Never execute user text."""

import re
from datetime import date

FAMILIES = {
    "momentum": r"momentum|trend following",
    "reversal": r"reversal|buy the dip",
    "mean_reversion": r"mean[- ]reversion",
    "pairs": r"pairs?(?: trading)?",
    "factor": r"(?:multi[- ]?)?factor(?: investing)?",
}


def draft(text, available):
    if not isinstance(text, str) or not 1 <= len(text) <= 1000:
        raise ValueError("Enter a short strategy idea")
    if re.search(
        r"\b(short|leverage|options?|stop.loss|intraday|RSI|except|exclude|avoid|not)\b",
        text,
        re.IGNORECASE,
    ):
        raise ValueError(
            "Unsupported instruction. Use a supported daily strategy and explicit tickers."
        )
    if re.search(r"(?<!\w)[-−]\s*\d", text):
        raise ValueError("Negative parameters are not supported")
    if (
        len(
            re.findall(
                r"\b(?:weekly|monthly|daily|quarterly|every \d+ (?:days?|sessions?))\b",
                text,
                re.IGNORECASE,
            )
        )
        > 1
    ):
        raise ValueError("Choose one rebalance interval")
    styles = [
        k
        for k, v in FAMILIES.items()
        if re.search(r"\b(?:" + v + r")\b", text, re.IGNORECASE)
    ]
    if not styles or len(styles) > 1 and set(styles) != {"momentum", "reversal"}:
        raise ValueError("Choose one supported rule family")
    result = {"style": "both" if len(styles) > 1 else styles[0]}

    def capture(pattern):
        m = re.search(pattern, text, re.IGNORECASE)
        return m.group(1) if m else None

    benchmark = capture(
        r"\b(?:versus|vs\.?|against|benchmark(?:ed)?(?: to)?)\s+(?:the )?(S&P 500|[A-Z][\w.-]*)"
    )
    if benchmark:
        result["benchmark"] = (
            "SPY" if benchmark.upper() == "S&P 500" else benchmark.upper().rstrip(".")
        )
        text = re.sub(
            r"\b(?:versus|vs\.?|against|benchmark(?:ed)?(?: to)?)\s+(?:the )?"
            + re.escape(benchmark),
            "",
            text,
            flags=re.IGNORECASE,
        )
    names = []
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9.-]*", text):
        token = token.rstrip(".")
        if (
            token.lower()
            in {
                "a",
                "i",
                "on",
                "in",
                "at",
                "it",
                "and",
                "or",
                "the",
                "for",
                "of",
                "to",
                "by",
                "from",
                "use",
                "test",
                "buy",
                "vs",
                "cost",
                "bps",
                "hold",
                "top",
                "with",
                "as",
            }
            and token not in available
        ):
            continue
        if token.upper() in available and (token.isupper() or len(token) > 1):
            names.append(token.upper())
        elif token.isupper() and token not in {"ETF", "ETFS", "BPS", "USD"}:
            raise ValueError(f"No cached prices for {token}")
    if not names:
        raise ValueError("Include cached ticker symbols, for example QQQ, TLT and GLD")
    result["symbols"] = list(dict.fromkeys(names))
    if benchmark and result["benchmark"] not in available:
        raise ValueError("Benchmark is not cached")
    result["holdings"] = int(
        capture(r"\b(?:top|hold|pick|best)\s+(\d+)") or min(len(result["symbols"]), 2)
    )
    if result["style"] == "pairs" and (
        len(result["symbols"]) != 2 or result["holdings"] != 2
    ):
        raise ValueError("Pairs require two symbols and two holdings")
    if not 1 <= result["holdings"] <= len(result["symbols"]):
        raise ValueError("Holdings exceed available assets")
    for key, pattern, cast in [
        ("cost", r"(\d+(?:\.\d+)?)\s*(?:bps|basis points)", float),
        (
            "lookback",
            r"(\d+)[ -](?:trading )?(?:days?|sessions?)\s+(?:lookback|momentum|reversal|mean|pairs|factor)",
            int,
        ),
        ("rebalance", r"every (\d+) (?:days?|sessions?)", int),
    ]:
        value = capture(pattern)
        if value:
            result[key] = cast(value)
    for word, days in [("daily", 1), ("weekly", 5), ("monthly", 21), ("quarterly", 63)]:
        if re.search(r"\b" + word + r"\b", text, re.IGNORECASE):
            result["rebalance"] = days
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    if dates:
        if len(dates) != 2 or date.fromisoformat(dates[0]) >= date.fromisoformat(
            dates[1]
        ):
            raise ValueError("Use two ordered YYYY-MM-DD dates")
        result.update(start=dates[0], end=dates[1])
    return result
