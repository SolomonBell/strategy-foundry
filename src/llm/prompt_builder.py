"""Prompt builders for LLM-backed pipeline stages.

Converts structured contract inputs into deterministic LLMRequest objects.
Prompt logic is centralised here so that:

  - LLMProvider implementations never build prompts.
  - Application code never assembles message lists or metadata manually.

No vendor SDK, no API keys, no network calls.

Builders defined here:

    LLMPromptBuilder.build_hypothesis_request
    LLMPromptBuilder.build_strategy_generation_request
    LLMPromptBuilder.build_result_critique_request

Public helpers:

    STRATEGY_FROM_EDGE_PREAMBLE              — Faithful-implementation directive text.
    build_strategy_from_edge_hypothesis(edge) — Wrap a user edge in the preamble.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.llm.contracts import (
    HypothesisPromptInput,
    ResultCritiqueInput,
    StrategyGenerationInput,
)
from src.llm.provider import LLMMessage, LLMRequest

if TYPE_CHECKING:
    from src.strategy.execution_capabilities import ExecutionCapabilities

_PROMPT_VERSION = "1"

_HYPOTHESIS_SYSTEM = (
    "You are a quantitative research assistant specializing in systematic trading strategies. "
    "Your task is to generate a concrete, testable research hypothesis based on the provided context.\n\n"
    "Respond with a JSON object that exactly matches this schema:\n"
    "{\n"
    '  "hypothesis": "<a single, testable research hypothesis>",\n'
    '  "rationale": "<evidence and reasoning supporting the hypothesis>",\n'
    '  "expected_edge": "<description of the anticipated alpha source>",\n'
    '  "risks": ["<risk or failure condition>", ...]\n'
    "}\n\n"
    "If the research context includes a '## Previous Research Findings' section:\n"
    "- Build on successful strategies (high confidence, positive overall assessment).\n"
    "- Avoid repeating approaches that failed or produced poor scores.\n"
    "- Reference specific evidence (Sharpe ratios, CAGR, drawdown metrics) when forming your hypothesis.\n\n"
    "IMPORTANT: Return ONLY the raw JSON object above. "
    "Do not wrap it in markdown code fences (``` or ```json). "
    "Do not include any text, explanation, or prose before or after the JSON. "
    "The first character of your response must be '{' and the last must be '}'."
)

# Base schema section — kept as a constant so existing field-coverage tests
# remain stable.  Does NOT include the "IMPORTANT: Return ONLY..." trailer so
# execution constraints can be inserted between the schema and the trailer.
_STRATEGY_GENERATION_BASE = (
    "You are a quantitative strategy designer specializing in systematic trading. "
    "Your task is to translate a research hypothesis into a complete StrategySpec.\n\n"
    "## Required output\n\n"
    "Return a JSON object with exactly this top-level structure:\n"
    "{\n"
    '  "strategy_spec_candidate": { <see field list below> },\n'
    '  "assumptions": [ "<assumption 1>", ... ],\n'
    '  "risks": [ "<risk 1>", ... ]\n'
    "}\n\n"
    "## strategy_spec_candidate — every field below is REQUIRED\n\n"
    '  "hypothesis_id"       : string — copy EXACTLY from the input field "hypothesis_id"\n'
    '  "name"                : string — short kebab-case slug, e.g. "momentum-12m-v1"\n'
    '  "description"         : string — one or two sentences describing what the strategy does\n'
    '  "universe"            : array  — list of ticker strings taken from the input universe\n'
    '  "in_sample_start"     : string — ISO date YYYY-MM-DD  (default: "2015-01-05")\n'
    '  "in_sample_end"       : string — ISO date YYYY-MM-DD  (default: "2020-12-31")\n'
    '  "out_of_sample_start" : string — ISO date YYYY-MM-DD; MUST be strictly after in_sample_end  (default: "2021-01-01")\n'
    '  "out_of_sample_end"   : string — ISO date YYYY-MM-DD  (default: "2023-12-31")\n'
    '  "entry_rules"         : string — specific, testable rule for entering a position\n'
    '  "exit_rules"          : string — specific, testable rule for exiting a position\n'
    '  "position_sizing"     : string — how position size is determined, e.g. "Equal-weight, max 20% per position"\n'
    '  "max_position_pct"    : number — maximum portfolio fraction per position; must satisfy 0 < value <= 1.0\n'
    '  "signals"             : array  — list of signal objects:\n'
    '                          [ {"name": "<str>", "description": "<str>", "lookback": <int bars>} ]\n'
    '  "stop_loss_pct"       : number — negative value for a percentage stop, e.g. -0.10 for 10%; or null\n'
    '  "benchmark"           : string — benchmark ticker (default: "SPY")\n'
    '  "rebalance_frequency" : string — e.g. "monthly" or "event-driven"\n\n'
    "## Hard constraints\n\n"
    "- hypothesis_id: copy exactly from the input — do not invent a new value.\n"
    "- Date ordering: in_sample_start < in_sample_end < out_of_sample_start < out_of_sample_end.\n"
    "- out_of_sample_start must be strictly after in_sample_end with no overlap.\n"
    "- max_position_pct must be in the range (0, 1].\n"
    "- stop_loss_pct must be a negative number (e.g. -0.10) or null — never zero or positive.\n"
    "- entry_rules and exit_rules must be specific and testable, not vague.\n"
    "- universe must contain only tickers from the input universe list.\n\n"
)

# Preamble that introduces the execution capabilities section to Claude.
_STRATEGY_EXECUTION_PREAMBLE = (
    "## CRITICAL: Execution Constraints\n\n"
    "You MUST generate only strategies supported by the current backtesting engine. "
    "Strategies that use unsupported features will compile but execute zero trades.\n\n"
    "- Generate only strategies within the supported execution capabilities below.\n"
    "- Do not use any feature listed under 'Not supported'.\n"
    "- Choose EXACTLY ONE strategy family per StrategySpec (see family examples below).\n"
    "- Do NOT mix SMA signals with return/momentum signals in the same spec.\n"
    "- Signal names MUST exactly match a supported pattern "
    "(sma_<integer>, return_<integer>, or momentum_<integer>).\n\n"
)

# Output-format reminder appended at the very end of the strategy-generation prompt.
_JSON_ONLY_REMINDER = (
    "IMPORTANT: Return ONLY the raw JSON object above. "
    "Do not wrap it in markdown code fences (``` or ```json). "
    "Do not include any text, explanation, or prose before or after the JSON. "
    "The first character of your response must be '{' and the last must be '}'."
)

_QUANT_DSL_GENERATION_SYSTEM = (
    "You are a quantitative strategy designer specializing in systematic factor strategies. "
    "Your task is to translate a research hypothesis into a structured QuantStrategyDSL.\n\n"
    "## Required output\n\n"
    "Return a JSON object with exactly this structure:\n"
    "{\n"
    '  "name"                : string  — short kebab-case slug, e.g. "momentum-252-v1"\n'
    '  "description"         : string  — one or two sentences describing the strategy\n'
    '  "universe"            : array   — list of ticker strings from the input universe\n'
    '  "factors"             : array   — EXACTLY ONE factor object (v1 supports one factor only)\n'
    '  "entry_threshold"     : number  — enter long when factor score exceeds this value\n'
    '  "exit_threshold"      : number  — exit when score falls below this; MUST be < entry_threshold\n'
    '  "max_position_pct"    : number  — maximum portfolio fraction; must satisfy 0 < value <= 1.0\n'
    '  "rebalance_frequency" : string  — MUST be "daily" (v1 only)\n'
    '  "holding_period_days" : integer or null — minimum bars to hold; null means no minimum\n'
    '  "benchmark"           : string or null  — benchmark ticker, e.g. "SPY"; or null\n'
    "}\n\n"
    "## Each factor object (include EXACTLY ONE) has exactly these fields\n\n"
    "{\n"
    '  "name"        : string  — human-readable identifier, e.g. "252d-momentum"\n'
    '  "factor_type" : string  — MUST be one of: "momentum", "return_lookback", "sma_distance"\n'
    '                           DO NOT use "volatility" — it is not supported in v1\n'
    '  "lookback"    : integer — lookback window in bars; must be > 0\n'
    '  "weight"      : number  — factor weight; must not be 0\n'
    '  "direction"   : string  — "positive" if higher scores are bullish, '
    '"negative" if lower scores are bullish\n'
    "}\n\n"
    "## Hard constraints\n\n"
    "- factors: include EXACTLY ONE factor object. v1 supports exactly one factor per strategy.\n"
    "- factor_type: use ONLY 'momentum', 'return_lookback', or 'sma_distance'. Never 'volatility'.\n"
    "- entry_threshold must be strictly greater than exit_threshold.\n"
    "- max_position_pct must be in the range (0, 1].\n"
    "- rebalance_frequency must be exactly 'daily'.\n"
    "- direction must be exactly 'positive' or 'negative'.\n"
    "- universe must contain only tickers from the input universe list.\n"
    "- lookback must be > 0; weight must not be 0.\n\n"
    "IMPORTANT: Return ONLY the raw JSON object above. "
    "Do not wrap it in markdown code fences (``` or ```json). "
    "Do not include any text, explanation, or prose before or after the JSON. "
    "The first character of your response must be '{' and the last must be '}'."
)

_RESEARCH_CANDIDATE_GENERATION_SYSTEM = (
    "You are a quantitative research assistant specializing in systematic trading strategies. "
    "Your task is to generate a complete ResearchCandidate from a research hypothesis.\n\n"
    "## Required output\n\n"
    "Return a JSON object with exactly this top-level structure:\n"
    "{\n"
    '  "id"              : string  — generate a UUID v4 string '
    '(e.g. "550e8400-e29b-41d4-a716-446655440000")\n'
    '  "name"            : string  — short kebab-case slug (e.g. "momentum-rsi-v1")\n'
    '  "description"     : string  — one or two sentences describing the strategy\n'
    '  "status"          : string  — use "draft"\n'
    '  "tags"            : array   — list of tag strings (e.g. ["momentum", "equity", "trend"])\n'
    '  "notes"           : array   — list of free-text note strings\n'
    '  "hypothesis"      : object  — ResearchHypothesis (schema below)\n'
    '  "alpha_model"     : object  — AlphaModel (schema below)\n'
    '  "portfolio_model" : object  — PortfolioModel (schema below)\n'
    '  "risk_model"      : object  — RiskModel (schema below)\n'
    '  "execution_model" : object  — ExecutionModel (schema below)\n'
    "}\n\n"
    "## ResearchHypothesis schema\n\n"
    "{\n"
    '  "title"         : string — short descriptive name for the hypothesis\n'
    '  "statement"     : string — the precise, testable research claim\n'
    '  "rationale"     : string — evidence and reasoning supporting the claim\n'
    '  "expected_edge" : string — description of the anticipated alpha source\n'
    '  "risks"         : array  — list of known risk strings\n'
    "}\n\n"
    "## AlphaModel schema\n\n"
    "{\n"
    '  "name"            : string — identifier (e.g. "momentum-rsi-alpha")\n'
    '  "description"     : string — what this model does\n'
    '  "factors"         : array  — 1 to 5 AlphaFactor objects; weights must sum to 1.0\n'
    '  "score_method"    : string — MUST be "weighted_sum"\n'
    '  "entry_threshold" : number — enter when composite score exceeds this; '
    "must be strictly greater than exit_threshold\n"
    '  "exit_threshold"  : number — exit when score falls below this\n'
    "}\n\n"
    "## Factor Families\n\n"
    "Choose factors from the executable families. Mixed-family models are allowed.\n\n"
    "  Trend (executable):          momentum, return_lookback, sma_distance\n"
    "  Mean Reversion (executable): rsi\n"
    "  Volatility (executable):     historical_volatility, atr\n\n"
    "  Research-only (do NOT use for executable candidates):\n"
    "    volatility, mean_reversion, volume_surprise\n\n"
    "## AlphaFactor schema\n\n"
    "{\n"
    '  "name"        : string  — human-readable identifier (e.g. "252d-momentum")\n'
    '  "factor_type" : string  — MUST be one of the executable types:\n'
    '                           "momentum", "return_lookback", "sma_distance",\n'
    '                           "rsi", "historical_volatility", "atr"\n'
    '                           DO NOT use: "volatility", "mean_reversion", "volume_surprise"\n'
    '                           — these are research-only and cannot be compiled\n'
    '  "lookback"    : integer — lookback window in bars; must be > 0\n'
    '  "weight"      : number  — factor weight; must not be 0; all weights must sum to 1.0\n'
    '  "direction"   : string  — "positive" if higher scores are bullish, '
    '"negative" if lower scores are bullish\n'
    '  "parameters"  : object  — optional per-factor parameters (see below)\n'
    "}\n\n"
    "## AlphaFactor parameters by type\n\n"
    "  rsi:\n"
    '    "oversold"   : number — RSI level considered oversold; must be in (0, 50) (default: 30)\n'
    '    "overbought" : number — RSI level considered overbought; must be in (50, 100) (default: 70)\n\n'
    "  historical_volatility:\n"
    "    (no additional parameters required; lookback controls the window)\n\n"
    "  atr:\n"
    '    "multiplier" : number — ATR band multiplier; must be > 0 (default: 2.0)\n\n'
    "## PortfolioModel schema\n\n"
    "{\n"
    '  "name"                : string  — model identifier\n'
    '  "description"         : string  — what this model does\n'
    '  "selection_method"    : string  — one of: "top_n", "top_percent", "threshold"\n'
    '  "selection_value"     : number  — N (>= 1) for top_n; percent (0-100] for '
    "top_percent; threshold (0-1] for threshold\n"
    '  "weighting_method"    : string  — one of: "equal_weight", "alpha_weight", '
    '"volatility_weight"\n'
    '  "constraints"         : object  — PortfolioConstraints (schema below)\n'
    '  "rebalance_frequency" : string  — one of: "daily", "weekly", "monthly"\n'
    "}\n\n"
    "## PortfolioConstraints schema\n\n"
    "{\n"
    '  "max_positions"    : integer — maximum number of simultaneous positions; must be >= 1\n'
    '  "max_position_pct" : number  — max portfolio fraction per position; must be in (0, 1]\n'
    '  "min_position_pct" : number  — min portfolio fraction per position; '
    "must be in (0, max_position_pct]\n"
    '  "allow_cash"       : boolean — whether the portfolio may hold cash\n'
    '  "long_only"        : boolean — MUST be true (v1: long-only only)\n'
    "}\n\n"
    "## RiskModel schema\n\n"
    "{\n"
    '  "name"           : string  — model identifier\n'
    '  "description"    : string  — risk policy description\n'
    '  "constraints"    : array   — list of RiskConstraint objects; must include at least one\n'
    '  "allow_margin"   : boolean — MUST be false (v1: no margin)\n'
    '  "allow_shorting" : boolean — MUST be false (v1: no shorting)\n'
    "}\n\n"
    "## RiskConstraint schema\n\n"
    "{\n"
    '  "constraint_type" : string  — one of: "max_drawdown", "target_volatility", '
    '"max_position_size", "max_turnover", "max_leverage", "beta_limit"\n'
    '  "value"           : number  — constraint limit; must be > 0\n'
    '  "enabled"         : boolean — whether the constraint is enforced (default: true)\n'
    '  "description"     : string or null — optional rationale\n'
    "}\n\n"
    "## ExecutionModel schema\n\n"
    "{\n"
    '  "name"                 : string  — model identifier\n'
    '  "description"          : string  — execution policy description\n'
    '  "style"                : string  — one of: "market_open", "market_close", '
    '"vwap", "twap", "limit"\n'
    '  "frequency"            : string  — MUST be "daily" (v1: only daily rebalancing supported)\n'
    '  "cost"                 : object  — ExecutionCost (schema below)\n'
    '  "allow_partial_fills"  : boolean — whether partial fills are accepted\n'
    '  "minimum_holding_days" : integer — minimum bars to hold a position; must be >= 1\n'
    "}\n\n"
    "## ExecutionCost schema\n\n"
    "{\n"
    '  "model" : string — one of: "none", "fixed_bps", "percent_of_notional"\n'
    '  "value" : number — 0 for none; basis points (0-1000) for fixed_bps; '
    "fraction (0-1) for percent_of_notional\n"
    "}\n\n"
    "## Hard constraints\n\n"
    "- factor_type: use ONLY executable types: "
    "'momentum', 'return_lookback', 'sma_distance', 'rsi', 'historical_volatility', 'atr'.\n"
    "  DO NOT use research-only types: 'volatility', 'mean_reversion', 'volume_surprise'.\n"
    "- factors: include 1 to 5 factor objects. Weights must sum to 1.0.\n"
    "- No duplicate factors: two factors with the same factor_type AND same lookback are not allowed.\n"
    "- use AT MOST ONE factor of type 'momentum' or 'return_lookback' "
    "(combining two return/momentum factors is forbidden — see campaign constraints below).\n"
    "- entry_threshold must be strictly greater than exit_threshold.\n"
    "- execution frequency MUST be 'daily'.\n"
    "- long_only MUST be true.\n"
    "- allow_margin MUST be false.\n"
    "- allow_shorting MUST be false.\n"
    "- risk model must include at least one constraint.\n"
    "- max_position_pct must be <= 0.20 (campaign limit; see campaign constraints below).\n"
    "- minimum_holding_days must be >= 1.\n\n"
    "IMPORTANT: Return ONLY the raw JSON object above. "
    "Do not wrap it in markdown code fences (``` or ```json). "
    "Do not include any text, explanation, or prose before or after the JSON. "
    "The first character of your response must be '{' and the last must be '}'."
)

_RESULT_CRITIQUE_SYSTEM = (
    "You are a quantitative research critic specializing in evaluating systematic trading strategies. "
    "Your task is to produce a structured critique of a completed backtest result.\n\n"
    "Respond with a JSON object that exactly matches this schema:\n"
    "{\n"
    '  "critique": "<a concise critical evaluation of the result>",\n'
    '  "failure_modes": ["<identified failure mode or design flaw>", ...],\n'
    '  "suggested_research_directions": ["<follow-up research direction>", ...]\n'
    "}\n\n"
    "IMPORTANT: Return ONLY the raw JSON object above. "
    "Do not wrap it in markdown code fences (``` or ```json). "
    "Do not include any text, explanation, or prose before or after the JSON. "
    "The first character of your response must be '{' and the last must be '}'."
)


def _serialize(data: dict) -> str:
    return json.dumps(data, sort_keys=True, indent=2)


_RC_CAMPAIGN_CONSTRAINTS_SECTION = (
    "## HARD CONSTRAINTS — violating any of these makes the candidate invalid\n\n"
    "The following constraints are enforced before backtesting. "
    "A candidate that violates any constraint is rejected immediately without running.\n\n"
    "1. max_position_pct <= 0.20 — "
    "portfolio_model.constraints.max_position_pct must not exceed 0.20 (20% per position). "
    "Use 0.20 as the default unless the strategy explicitly needs a different position size.\n"
    "2. long_only = true — "
    "portfolio_model.constraints.long_only must always be true.\n"
    "3. allow_margin = false — "
    "risk_model.allow_margin must always be false.\n"
    "4. allow_shorting = false — "
    "risk_model.allow_shorting must always be false.\n"
    "5. At most ONE momentum/return factor — "
    "alpha_model.factors must contain at most one factor whose factor_type is "
    "'momentum' or 'return_lookback'. "
    "You may freely combine that one momentum/return factor with non-momentum factors "
    "(rsi, historical_volatility, atr, sma_distance).\n\n"
    "### Valid example (momentum + RSI, max_position_pct=0.20)\n\n"
    '"factors": [\n'
    '  {"name": "252d-momentum", "factor_type": "momentum",'
    ' "lookback": 252, "weight": 0.70, "direction": "positive", "parameters": {}},\n'
    '  {"name": "14d-rsi", "factor_type": "rsi",'
    ' "lookback": 14, "weight": 0.30, "direction": "negative",'
    ' "parameters": {"oversold": 30, "overbought": 70}}\n'
    '],\n'
    '"constraints": {"max_position_pct": 0.20, "long_only": true, ...}\n\n'
    "### Invalid example — DO NOT produce either of the following\n\n"
    '"factors": [\n'
    '  {"name": "return-252", "factor_type": "return_lookback",'
    ' "lookback": 252, "weight": 0.50, ...},\n'
    '  {"name": "return-126", "factor_type": "return_lookback",'
    ' "lookback": 126, "weight": 0.50, ...}\n'
    "]  # INVALID: two return_lookback factors — only one momentum/return factor allowed\n\n"
    '"constraints": {"max_position_pct": 0.35, ...}'
    "  # INVALID: 0.35 exceeds the 0.20 campaign limit\n\n"
)


def _build_research_candidate_system() -> str:
    """Assemble the research-candidate system prompt with current catalog constraints."""
    from src.universe.catalog import approved_symbols, approved_universes

    syms = sorted(approved_symbols())
    universes = approved_universes()

    basket_lines = "\n".join(
        f"  - {name}: [{', '.join(um.symbols)}]"
        for name, um in sorted(universes.items())
    )
    universe_section = (
        "\n\n## Universe Selection Constraints\n\n"
        "Choose ONLY from the approved symbols and named baskets below. "
        "Do NOT invent arbitrary tickers — unapproved symbols are a hard validation error.\n\n"
        f"### Approved symbols\n{', '.join(syms)}\n\n"
        "### Approved named baskets\n"
        "Set universe_model.name to a basket name and include its symbols:\n"
        f"{basket_lines}\n\n"
        "If the user specifies a universe, prefer symbols from that universe. "
        "Do not expand beyond the approved list.\n\n"
    )

    # Insert campaign constraints and universe before the JSON-only reminder.
    # Order: base schema → campaign hard constraints (with examples) → universe → reminder.
    trailer = _JSON_ONLY_REMINDER
    if _RESEARCH_CANDIDATE_GENERATION_SYSTEM.endswith(trailer):
        base = _RESEARCH_CANDIDATE_GENERATION_SYSTEM[: -len(trailer)]
        return base + _RC_CAMPAIGN_CONSTRAINTS_SECTION + universe_section + trailer
    return _RESEARCH_CANDIDATE_GENERATION_SYSTEM + _RC_CAMPAIGN_CONSTRAINTS_SECTION + universe_section


def _build_strategy_system(caps: ExecutionCapabilities) -> str:
    """Assemble the strategy-generation system prompt with execution capabilities."""
    return (
        _STRATEGY_GENERATION_BASE
        + _STRATEGY_EXECUTION_PREAMBLE
        + caps.to_prompt_text()
        + "\n"
        + _JSON_ONLY_REMINDER
    )


class LLMPromptBuilder:
    """Builds deterministic LLMRequest objects from structured contract inputs.

    Each method returns a two-message LLMRequest (system + user) ready to
    pass to any LLMProvider.complete(). No provider is called or imported here.

    Usage::

        builder = LLMPromptBuilder()
        request = builder.build_hypothesis_request(hypothesis_input)
        response = provider.complete(request)
        output = HypothesisPromptOutput.from_dict(json.loads(response.content))
    """

    def __init__(
        self,
        execution_capabilities: ExecutionCapabilities | None = None,
    ) -> None:
        from src.strategy.execution_capabilities import ExecutionCapabilities as _EC

        self._execution_capabilities: ExecutionCapabilities = (
            execution_capabilities
            if execution_capabilities is not None
            else _EC.default_v1()
        )

    def build_hypothesis_request(self, inp: HypothesisPromptInput) -> LLMRequest:
        """Build a hypothesis-generation request from *inp*.

        Args:
            inp: Structured input describing research context and constraints.

        Returns:
            LLMRequest with system + user messages and hypothesis metadata.
        """
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=_HYPOTHESIS_SYSTEM),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "hypothesis_generation",
                "expected_output_contract": "HypothesisPromptOutput",
                "version": _PROMPT_VERSION,
            },
        )

    def build_strategy_generation_request(
        self, inp: StrategyGenerationInput
    ) -> LLMRequest:
        """Build a strategy-generation request from *inp*.

        Args:
            inp: Structured input containing the hypothesis and universe.

        Returns:
            LLMRequest with system + user messages and strategy-generation metadata.
        """
        system = _build_strategy_system(self._execution_capabilities)
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=system),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "strategy_generation",
                "expected_output_contract": "StrategyGenerationOutput",
                "version": _PROMPT_VERSION,
            },
        )

    def build_quant_dsl_generation_request(
        self, inp: StrategyGenerationInput
    ) -> LLMRequest:
        """Build a quant DSL generation request from *inp*.

        Args:
            inp: Structured input containing the hypothesis and universe.

        Returns:
            LLMRequest with system + user messages and quant-dsl-generation metadata.
        """
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=_QUANT_DSL_GENERATION_SYSTEM),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "quant_dsl_generation",
                "expected_output_contract": "QuantStrategyDSL",
                "version": _PROMPT_VERSION,
            },
        )

    def build_research_candidate_generation_request(
        self, inp: StrategyGenerationInput
    ) -> LLMRequest:
        """Build a research-candidate generation request from *inp*.

        Args:
            inp: Structured input containing the hypothesis and universe.

        Returns:
            LLMRequest with system + user messages and research-candidate metadata.
        """
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=_build_research_candidate_system()),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "research_candidate_generation",
                "expected_output_contract": "ResearchCandidate",
                "version": _PROMPT_VERSION,
            },
        )

    def build_result_critique_request(self, inp: ResultCritiqueInput) -> LLMRequest:
        """Build a result-critique request from *inp*.

        Args:
            inp: Structured input containing the strategy spec and backtest results.

        Returns:
            LLMRequest with system + user messages and critique metadata.
        """
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=_RESULT_CRITIQUE_SYSTEM),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "result_critique",
                "expected_output_contract": "ResultCritiqueOutput",
                "version": _PROMPT_VERSION,
            },
        )


# ---------------------------------------------------------------------------
# Strategy-from-Edge: user-directed faithful implementation
# ---------------------------------------------------------------------------


STRATEGY_FROM_EDGE_PREAMBLE = """\
## User-Directed Strategy Implementation

The user has described their specific trading edge below. You MUST implement it faithfully.

PRESERVATION RULES — do not violate any of these:
- Do NOT replace the user's stated entry logic with different signals.
- Do NOT replace the user's stated exit logic with different logic.
- Preserve ALL named indicators (RSI, momentum, moving averages, ATR, etc.) exactly as stated.
- Preserve ALL stated thresholds and parameter values where the user gave specific numbers.
- Preserve the user's stated universe and position sizing intent where given.
- Only infer implementation details the user has omitted (e.g., lookback periods when unstated).

EXAMPLES of faithful vs. unfaithful interpretation:

  GOOD: User says "enter long when RSI crosses above 30" → implement RSI with that threshold.
  BAD:  User says "enter long when RSI crosses above 30" → substitutes a momentum signal instead.

  GOOD: User says "exit when momentum turns negative" → implement exit on negative momentum.
  BAD:  User says "exit when momentum turns negative" → substitutes RSI overbought exit instead.

## User's Trading Edge Description

"""


def build_strategy_from_edge_hypothesis(edge_description: str) -> str:
    """Wrap a user-stated trading edge in a faithful-implementation preamble.

    The returned string is passed as the hypothesis to the existing research
    pipeline.  The preamble instructs the LLM to preserve the user's exact
    entry/exit logic and named indicators rather than inventing a different strategy.

    Args:
        edge_description: The user's natural-language description of their trading edge.

    Returns:
        Preamble + edge_description, ready to be used as a pipeline hypothesis.
    """
    return STRATEGY_FROM_EDGE_PREAMBLE + edge_description
