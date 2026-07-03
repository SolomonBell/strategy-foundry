"""Deterministic research angle rotation for campaign prompt diversity.

Defines 13 research angles that ResearchCampaignRunner cycles through across
iterations.  Each angle steers Claude toward a distinct strategy style,
improving the diversity of candidates produced by a multi-iteration campaign.

No randomness.  No LLM calls.  No I/O.  Pure string/data utilities.

Public API:
    AVOID_MARKET_ENTIRELY                  — Sentinel lesson text for market-avoidance pattern.
    ResearchAngle                          — Immutable angle name + description pair.
    RESEARCH_ANGLES                        — Ordered tuple of all 13 defined angles.
    get_angle(i)                           — Return the angle for iteration index i (cyclic).
    get_diverse_angle(i, failed_names)     — Return an angle not in the failed set.
    build_iteration_prompt(original, i)    — Expand the campaign prompt for one iteration.
    build_knowledge_section(entries, max)  — Format prior findings for prompt injection.
    build_iteration_prompt_with_knowledge  — Angle-expanded prompt with knowledge section.
    IterationLesson                        — Compact lesson from one completed iteration.
    extract_iteration_lesson(result, idx)  — Extract a lesson from a ResearchExecutionResult.
    build_failure_lessons_section(lessons) — Format lessons into a directive prompt block.
    build_iteration_prompt_with_lessons    — Prompt with knowledge + failure lessons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.research_pipeline.research_execution_service import ResearchExecutionResult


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
    ResearchAngle(
        name="rsi-mean-reversion",
        description=(
            "Design a pure RSI-based mean-reversion strategy. Enter long when RSI drops "
            "below 35 (oversold) and exit when RSI recovers above 55. Do NOT include a "
            "momentum or return_lookback factor. Use a 14-day RSI lookback. Mean reversion "
            "captures a completely different risk premium than trend-following and can "
            "produce uncorrelated, high-Sharpe returns."
        ),
    ),
    ResearchAngle(
        name="cross-asset-confirmation",
        description=(
            "Design a strategy that uses signals from at least two different asset types "
            "in the universe (e.g. equity + bond ETFs). Require cross-asset confirmation: "
            "enter equities only when the bond trend is favorable (or vice versa). This "
            "regime filter based on inter-asset relationships reduces false signals and "
            "improves risk-adjusted returns during market stress."
        ),
    ),
    ResearchAngle(
        name="regime-switching-drawdown",
        description=(
            "Design a regime-switching strategy that uses drawdown as a regime indicator. "
            "When the portfolio drawdown from its peak exceeds 10%, reduce exposure or "
            "move to cash (allow_cash=True). Re-enter when the trend recovers. This "
            "dynamic cutoff prevents riding losing positions and keeps maximum drawdown "
            "below 15%."
        ),
    ),
)


AVOID_MARKET_ENTIRELY = "Do not solve drawdown by avoiding the market entirely."

_DIVERSITY_CONSTRAINTS = """\
Constraints for this iteration (apply to all angles):
- Use at most one of MOMENTUM or RETURN_LOOKBACK unless also using RSI, HISTORICAL_VOLATILITY, or ATR.
- Do not generate multiple duplicate momentum or lookback factors.
- Prefer combining independent factor families (e.g. momentum + volatility filter).
- Avoid strategies likely to produce fewer than 10 trades in the evaluation window.
- Optimize for high Sharpe ratio through robustness and diversification, not leverage.
- Do not use shorting or margin (long_only=True, allow_shorting=False, allow_margin=False).
- Keep position sizing realistic (max_position_pct ≤ 0.20).
- Do not set entry_threshold above 0.40; values above 0.40 force strategies into cash and produce zero or very few trades.
- Do not use HISTORICAL_VOLATILITY with direction=negative as a primary or sole signal; inverse-volatility timing avoids equity rallies and consistently underperforms in sustained uptrends.
- allow_cash=True is a risk management tool, not a strategy; combined with restrictive thresholds it causes market avoidance rather than genuine risk control."""


def get_angle(iteration_index: int) -> ResearchAngle:
    """Return the ResearchAngle for *iteration_index*, cycling through all angles.

    Args:
        iteration_index: Zero-based iteration counter.  Wraps cyclically so
                         every value in [0, ∞) returns a valid angle.

    Returns:
        The ResearchAngle at position ``iteration_index % len(RESEARCH_ANGLES)``.
    """
    return RESEARCH_ANGLES[iteration_index % len(RESEARCH_ANGLES)]


def get_diverse_angle(
    iteration_index: int,
    failed_angle_names: list[str],
) -> ResearchAngle:
    """Return an angle that has not previously failed, preferring unused ones.

    Cycles through ``RESEARCH_ANGLES`` starting at *iteration_index* and
    returns the first angle whose name is NOT in *failed_angle_names*.  When
    every angle has failed (unlikely in a short campaign), falls back to the
    normal cyclic behaviour so the campaign never stalls.

    Args:
        iteration_index:    Zero-based iteration counter.
        failed_angle_names: Names of angles that produced hard failures so far.

    Returns:
        A ResearchAngle not in *failed_angle_names*, or the cyclically
        determined angle when all angles have been exhausted.
    """
    n = len(RESEARCH_ANGLES)
    for offset in range(n):
        candidate = RESEARCH_ANGLES[(iteration_index + offset) % n]
        if candidate.name not in failed_angle_names:
            return candidate
    # All angles have failed — cycle normally rather than stalling.
    return RESEARCH_ANGLES[iteration_index % n]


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


# ---------------------------------------------------------------------------
# Failure-learning: IterationLesson, extraction, and prompt injection
# ---------------------------------------------------------------------------


@dataclass
class IterationLesson:
    """Compact lesson extracted from one completed or failed campaign iteration.

    Carries enough context for the prompt builder to warn Claude away from
    repeating a strategy's approach.  All metric fields are Optional because
    not every iteration reaches the scoring stage.

    Attributes:
        iteration:             1-based iteration number.
        strategy_name:         candidate.name, or "unknown" if not available.
        overall_assessment:    From AnalysisReport.overall_assessment, or "unknown".
        sharpe:                Sharpe ratio from the backtest, or None.
        cagr_pct:              CAGR percentage from the backtest, or None.
        trade_count:           Total trades executed, or None.
        max_drawdown_pct:      Max drawdown percentage (positive), or None.
        failure_reasons:       Hard failures from ScoringResult, or pipeline errors.
        weaknesses:            Top weaknesses from AnalysisReport.
        suggested_improvements: Top suggestions from AnalysisReport.
    """

    iteration: int
    strategy_name: str
    overall_assessment: str
    sharpe: float | None
    cagr_pct: float | None
    trade_count: int | None
    max_drawdown_pct: float | None
    failure_reasons: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    suggested_improvements: list[str] = field(default_factory=list)
    research_angle: str = ""  # angle name used for this iteration (for family tracking)


def extract_iteration_lesson(
    result: "ResearchExecutionResult",
    iteration_index: int,
    angle_name: str = "",
) -> "IterationLesson | None":
    """Extract a lesson from a completed or failed iteration result.

    Returns None only when the result carries no actionable information
    (e.g. an empty error sentinel with no metrics and no analysis).

    Args:
        result:          ResearchExecutionResult from one campaign iteration.
        iteration_index: Zero-based iteration index.

    Returns:
        An IterationLesson, or None when no useful information is available.
    """
    # Strategy name from pipeline result.
    rc = getattr(result.pipeline_run.result, "research_candidate", None)
    strategy_name: str = rc.name if rc is not None else "unknown"

    # Key metrics from the backtest execution result.
    sharpe: float | None = None
    cagr_pct: float | None = None
    trade_count: int | None = None
    max_drawdown_pct: float | None = None
    if result.execution_result is not None:
        m = result.execution_result.metrics
        if "sharpe_ratio" in m:
            sharpe = float(m["sharpe_ratio"])
        if "cagr_pct" in m:
            cagr_pct = float(m["cagr_pct"])
        if "total_trades" in m:
            trade_count = int(m["total_trades"])
        if "max_drawdown_pct" in m:
            max_drawdown_pct = float(m["max_drawdown_pct"])

    # Failure reasons: prefer score_result hard failures, fall back to errors.
    failure_reasons: list[str] = []
    if result.score_result is not None and result.score_result.failure_reasons:
        failure_reasons = list(result.score_result.failure_reasons)
    elif result.errors:
        # Cap to keep the prompt concise.
        failure_reasons = list(result.errors[:3])

    # Analysis report fields.
    weaknesses: list[str] = []
    suggested_improvements: list[str] = []
    overall_assessment = "unknown"
    if result.analysis_report is not None:
        weaknesses = list(result.analysis_report.weaknesses)
        suggested_improvements = list(result.analysis_report.suggested_improvements)
        overall_assessment = result.analysis_report.overall_assessment
    elif trade_count is not None and trade_count < 10:
        # Synthesize market-avoidance weakness when no analysis report is available
        # so the lesson always surfaces this critical signal in failure feedback.
        weaknesses.append(
            f"executed only {trade_count} trade(s); likely market-avoidance due to overly"
            " restrictive entry filters or allow_cash=True without a clear regime signal"
        )

    # Skip entirely when there is nothing actionable to feed back.
    has_metrics = sharpe is not None
    has_failures = bool(failure_reasons)
    has_analysis = bool(weaknesses)
    if not (has_metrics or has_failures or has_analysis):
        return None

    return IterationLesson(
        iteration=iteration_index + 1,
        strategy_name=strategy_name,
        overall_assessment=overall_assessment,
        sharpe=sharpe,
        cagr_pct=cagr_pct,
        trade_count=trade_count,
        max_drawdown_pct=max_drawdown_pct,
        failure_reasons=failure_reasons,
        weaknesses=weaknesses,
        suggested_improvements=suggested_improvements,
        research_angle=angle_name,
    )


def build_failure_lessons_section(
    lessons: list[IterationLesson],
    max_lessons: int = 5,
) -> str:
    """Format prior iteration lessons into a directive prompt block.

    Presents each lesson with its key metrics and failure reasons so the
    LLM can explicitly avoid repeating the same approaches.

    Args:
        lessons:     IterationLesson list, oldest-first.
        max_lessons: Maximum number of lessons to include (most recent wins).

    Returns:
        Multi-line string ready for prompt injection, or "" when lessons is empty.
    """
    if not lessons:
        return ""

    # Most recent lessons are most relevant; cap total shown.
    shown = lessons[-max_lessons:]

    lines: list[str] = [
        "## Prior Iteration Results — Avoid Repeating These Patterns",
        "",
        "The following strategies failed or underperformed. "
        "Do NOT repeat their approach in this iteration.",
        "",
    ]

    for lesson in shown:
        name_part = (
            f" [{lesson.strategy_name}]"
            if lesson.strategy_name and lesson.strategy_name != "unknown"
            else ""
        )
        lines.append(
            f"Iteration {lesson.iteration}{name_part}"
            f" — assessment: {lesson.overall_assessment}"
        )

        # Key metrics.
        metrics_parts: list[str] = []
        if lesson.sharpe is not None:
            metrics_parts.append(f"Sharpe={lesson.sharpe:.3f}")
        if lesson.cagr_pct is not None:
            metrics_parts.append(f"CAGR={lesson.cagr_pct:.1f}%")
        if lesson.trade_count is not None:
            metrics_parts.append(f"Trades={lesson.trade_count}")
        if lesson.max_drawdown_pct is not None:
            metrics_parts.append(f"Drawdown={lesson.max_drawdown_pct:.1f}%")
        if metrics_parts:
            lines.append(f"  Metrics: {', '.join(metrics_parts)}")

        # Low/no-trade warning — most actionable market-avoidance signal.
        if lesson.trade_count is not None and lesson.trade_count < 10:
            if lesson.trade_count == 0:
                lines.append(
                    "  WARNING: zero trades executed — entry thresholds are too restrictive;"
                    " use a more sensitive signal or substantially lower thresholds."
                )
            else:
                lines.append(
                    f"  WARNING: only {lesson.trade_count} trade(s) executed — strategy was"
                    " too defensive; lower entry_threshold (≤ 0.40) or ease exit criteria."
                )
            lines.append(
                f'  LESSON: "{AVOID_MARKET_ENTIRELY}"'
                " Seeking low drawdown through low market exposure is not a strategy —"
                " it avoids both risk and return. Stay invested with proper position sizing."
            )

        # Hard failures from scorer.
        if lesson.failure_reasons:
            shown_fr = lesson.failure_reasons[:3]
            lines.append(f"  Hard failures: {'; '.join(shown_fr)}")

        # Top weaknesses.
        if lesson.weaknesses:
            shown_wk = lesson.weaknesses[:2]
            lines.append(f"  Weaknesses: {'; '.join(shown_wk)}")

        # Top suggestions.
        if lesson.suggested_improvements:
            shown_si = lesson.suggested_improvements[:2]
            lines.append(f"  Suggestions: {'; '.join(shown_si)}")

        lines.append(
            "  → Choose a meaningfully different signal, lookback, or factor combination."
        )
        lines.append("")

    # Hard-constraints reminder — always appended after the lessons so the LLM
    # reads it last (recency effect) and does not treat "try something different"
    # as permission to violate non-negotiable constraints.
    lines.extend([
        "CRITICAL REMINDER — these constraints are non-negotiable and apply to every iteration:",
        "- portfolio_model.constraints.max_position_pct MUST be <= 0.20"
        " (never use 0.25, 0.30, or any value above 0.20)",
        "- portfolio_model.selection_value MUST be > 0 for top_n"
        " (use 2 for multi-symbol universes, 1 for single-symbol)",
        "- alpha_model.factors: use at most ONE factor of type 'momentum' or 'return_lookback'",
        "- risk_model.allow_margin = false; risk_model.allow_shorting = false;"
        " portfolio_model.constraints.long_only = true",
        "",
    ])

    return "\n".join(lines)


def build_iteration_prompt_with_lessons(
    original_prompt: str,
    iteration_index: int,
    knowledge_entries: list,
    prior_lessons: list[IterationLesson],
    max_knowledge_entries: int = 5,
    max_lessons: int = 5,
) -> str:
    """Build a prompt that includes both knowledge entries and failure lessons.

    Extends ``build_iteration_prompt_with_knowledge`` by appending a failure-
    lesson block derived from *prior_lessons*.  The lessons block is placed
    after the knowledge section so the LLM reads diversity guidance first,
    then accumulated knowledge, then hard failure lessons.

    When *prior_lessons* is empty (first iteration), the output is identical
    to ``build_iteration_prompt_with_knowledge``.

    Args:
        original_prompt:       The campaign-level prompt supplied by the user.
        iteration_index:       Zero-based iteration counter.
        knowledge_entries:     Entries extracted from successful prior iterations.
        prior_lessons:         Lessons extracted from ALL prior iterations.
        max_knowledge_entries: Cap on knowledge entries shown.
        max_lessons:           Cap on lessons shown.

    Returns:
        Expanded prompt string.
    """
    base = build_iteration_prompt_with_knowledge(
        original_prompt, iteration_index, knowledge_entries, max_knowledge_entries
    )
    if not prior_lessons:
        return base
    lessons_section = build_failure_lessons_section(prior_lessons, max_lessons)
    if not lessons_section:
        return base
    return f"{base}\n\n{lessons_section}"
