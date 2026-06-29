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

from src.llm.contracts import (
    HypothesisPromptInput,
    ResultCritiqueInput,
    StrategyGenerationInput,
)
from src.llm.provider import LLMMessage, LLMRequest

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

_STRATEGY_GENERATION_SYSTEM = (
    "You are a quantitative strategy designer specializing in systematic trading. "
    "Your task is to translate a research hypothesis into a concrete strategy specification.\n\n"
    "Respond with a JSON object that exactly matches this schema:\n"
    "{\n"
    '  "strategy_spec_candidate": {<StrategySpec fields as a JSON object>},\n'
    '  "assumptions": ["<assumption made during generation>", ...],\n'
    '  "risks": ["<known risk or gap in the specification>", ...]\n'
    "}\n\n"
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
        return LLMRequest(
            messages=[
                LLMMessage(role="system", content=_STRATEGY_GENERATION_SYSTEM),
                LLMMessage(role="user", content=_serialize(inp.to_dict())),
            ],
            temperature=0.0,
            metadata={
                "prompt_type": "strategy_generation",
                "expected_output_contract": "StrategyGenerationOutput",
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
