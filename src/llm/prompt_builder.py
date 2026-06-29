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
