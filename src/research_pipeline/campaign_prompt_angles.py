"""Deterministic research angle rotation for campaign prompt diversity.

Defines 10 research angles that ResearchCampaignRunner cycles through across
iterations.  Each angle steers Claude toward a distinct strategy style,
improving the diversity of candidates produced by a multi-iteration campaign.

No randomness.  No LLM calls.  No I/O.  Pure string/data utilities.

Public API:
    ResearchAngle                          — Immutable angle name + description pair.
    RESEARCH_ANGLES                        — Ordered tuple of all 10 defined angles.
    get_angle(i)                           — Return the angle for iteration index i (cyclic).
    build_iteration_prompt(original, i)    — Expand the campaign prompt for one iteration.
    build_knowledge_section(entries, max)  — Format prior findings for prompt injection.
    build_iteration_prompt_with_knowledge  — Angle-expanded prompt with knowledge section.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchAngle:
    """An immutable research angle with a short name and directive description.

    Attributes:
        name:        Short kebab-case identifier (used in metadata and logs).
        description: Full directive text injected into the iteration prompt.
    """

    name: str
    description: str


RESEARCH_ANGLES: tuple[ResearchAngle, ...] = (
    ResearchAngle(
        name="high-sharpe-trend",
        description=(
            "Design a pure trend-following strategy using a single MOMENTUM or "
            "RETURN_LOOKBACK factor. Choose a medium-term lookback (3–12 months) "
            "proven to capture momentum. Maximize Sharpe ratio through a clean, "
            "disciplined trend signal — not leverage or aggressive sizing."
        ),
    ),
    ResearchAngle(
        name="momentum-rsi-reversion",
        description=(
            "Design a strategy combining a trend signal (MOMENTUM or RETURN_LOOKBACK) "
            "with an RSI oscillator for entry filtering. Only enter when the trend is "
            "favorable AND RSI is not overbought (below 70). This selectivity typically "
            "improves Sharpe by avoiding overextended entries."
        ),
    ),
    ResearchAngle(
        name="momentum-volatility-filter",
        description=(
            "Design a strategy combining a momentum signal with a HISTORICAL_VOLATILITY "
            "filter. Reduce exposure during high-volatility regimes. A well-tuned "
            "volatility filter improves Sharpe by avoiding choppy, high-risk periods."
        ),
    ),
    ResearchAngle(
        name="low-drawdown-trend",
        description=(
            "Design a conservative trend strategy explicitly optimized for low maximum "
            "drawdown. Use a single longer-lookback momentum factor (6–12 months). Set "
            "max_position_pct ≤ 0.10 and allow_cash=True so the strategy steps aside "
            "during adverse conditions."
        ),
    ),
    ResearchAngle(
        name="low-turnover-long-lookback",
        description=(
            "Design a low-turnover trend strategy using a longer momentum lookback "
            "(200–365 days). Fewer rebalances reduce transaction costs and improve net "
            "Sharpe. Prefer monthly rebalancing. This style is robust to short-term noise."
        ),
    ),
    ResearchAngle(
        name="shorter-adaptive-lookback",
        description=(
            "Design a faster-signal trend strategy using a shorter momentum lookback "
            "(21–63 days). Combine with an RSI or ATR filter to reduce false signals. "
            "Shorter lookbacks generate more trades but need filtering to maintain a "
            "positive Sharpe."
        ),
    ),
    ResearchAngle(
        name="atr-regime-filter",
        description=(
            "Design a strategy that uses ATR as an entry filter or primary signal. High "
            "ATR often indicates trending markets; low ATR indicates choppy conditions. "
            "Use ATR alongside a MOMENTUM or RETURN_LOOKBACK signal to enter only in "
            "favorable volatility regimes."
        ),
    ),
    ResearchAngle(
        name="balanced-multi-factor",
        description=(
            "Design a balanced strategy using exactly two independent factor families: "
            "one trend factor (MOMENTUM or RETURN_LOOKBACK) and one oscillator factor "
            "(RSI, HISTORICAL_VOLATILITY, or ATR). Assign roughly equal weights "
            "(e.g. 0.6 / 0.4). Independent factors improve Sharpe through diversification."
        ),
    ),
    ResearchAngle(
        name="defensive-trend",
        description=(
            "Design a defensive trend strategy built for capital preservation. Set "
            "allow_cash=True and allow_shorting=False. Use conservative position sizing "
            "(max_position_pct ≤ 0.08). Use a longer momentum lookback. Prioritize "
            "drawdown control over return maximization."
        ),
    ),
    ResearchAngle(
        name="higher-trade-count",
        description=(
            "Design a strategy that generates at least 20 trades in the evaluation "
            "window for statistical robustness. Use a shorter momentum lookback (1–3 "
            "months) or more sensitive thresholds. Statistical significance requires "
            "enough trades to reliably estimate edge."
        ),
    ),
)


_DIVERSITY_CONSTRAINTS = """\
Constraints for this iteration (apply to all angles):
- Use at most one of MOMENTUM or RETURN_LOOKBACK unless also using RSI, HISTORICAL_VOLATILITY, or ATR.
- Do not generate multiple duplicate momentum or lookback factors.
- Prefer combining independent factor families (e.g. momentum + volatility filter).
- Avoid strategies likely to produce fewer than 10 trades in the evaluation window.
- Optimize for high Sharpe ratio through robustness and diversification, not leverage.
- Do not use shorting or margin (long_only=True, allow_shorting=False, allow_margin=False).
- Keep position sizing realistic (max_position_pct ≤ 0.20)."""


def get_angle(iteration_index: int) -> ResearchAngle:
    """Return the ResearchAngle for *iteration_index*, cycling through all angles.

    Args:
        iteration_index: Zero-based iteration counter.  Wraps cyclically so
                         every value in [0, ∞) returns a valid angle.

    Returns:
        The ResearchAngle at position ``iteration_index % len(RESEARCH_ANGLES)``.
    """
    return RESEARCH_ANGLES[iteration_index % len(RESEARCH_ANGLES)]


def build_iteration_prompt(original_prompt: str, iteration_index: int) -> str:
    """Build a diversity-enhanced prompt for one campaign iteration.

    Combines the original campaign prompt with a deterministic research angle
    and explicit diversity constraints.  The resulting string is passed to
    ``ResearchDemoRunner.run()`` as the ``hypothesis`` argument.

    Args:
        original_prompt:  The campaign-level prompt supplied by the user.
        iteration_index:  Zero-based iteration counter used to select the angle.

    Returns:
        Expanded prompt string ready for LLM consumption.
    """
    angle = get_angle(iteration_index)
    return (
        f"Original research prompt:\n"
        f"{original_prompt}\n"
        f"\n"
        f"Iteration {iteration_index + 1} — Research angle: {angle.name}\n"
        f"{angle.description}\n"
        f"\n"
        f"{_DIVERSITY_CONSTRAINTS}"
    )


def build_knowledge_section(entries: list, max_entries: int = 5) -> str:
    """Format a list of ResearchKnowledgeEntry objects as a prompt-ready section.

    Entries are presented newest-first (highest created_at first) and capped at
    *max_entries*.  Returns an empty string when *entries* is empty so callers
    can test truthiness before appending.

    Args:
        entries:     ResearchKnowledgeEntry objects accumulated so far.
                     Expected to be in oldest-first order (append order).
        max_entries: Maximum number of entries to include.

    Returns:
        Multi-line string ready for injection into an iteration prompt, or ""
        when there are no entries.
    """
    if not entries:
        return ""
    # Reverse so newest entries appear first; then cap at max_entries.
    selected = list(reversed(entries))[:max_entries]
    lines: list[str] = ["Previous Campaign Findings:"]
    for i, e in enumerate(selected, 1):
        lines.append(f"{i}. Title: {e.title}")
        lines.append(f"   Summary: {e.summary}")
        lines.append(f"   Confidence: {e.confidence:.2f}")
        if e.tags:
            lines.append(f"   Tags: {', '.join(e.tags)}")
    return "\n".join(lines)


def build_iteration_prompt_with_knowledge(
    original_prompt: str,
    iteration_index: int,
    knowledge_entries: list,
    max_knowledge_entries: int = 5,
) -> str:
    """Build a diversity-enhanced, knowledge-aware prompt for one campaign iteration.

    Extends ``build_iteration_prompt`` by appending a knowledge section derived
    from *knowledge_entries* when entries are available.  The knowledge section
    is placed after the diversity constraints so angle guidance is read first.

    Args:
        original_prompt:       The campaign-level prompt supplied by the user.
        iteration_index:       Zero-based iteration counter.
        knowledge_entries:     Entries extracted from earlier iterations (oldest-first).
        max_knowledge_entries: Maximum number of entries to include.

    Returns:
        Expanded prompt string.  Identical to ``build_iteration_prompt`` output
        when *knowledge_entries* is empty.
    """
    base = build_iteration_prompt(original_prompt, iteration_index)
    if not knowledge_entries:
        return base
    section = build_knowledge_section(knowledge_entries, max_knowledge_entries)
    return f"{base}\n\n{section}"
