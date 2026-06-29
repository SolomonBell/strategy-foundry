"""LLM task service — connects prompt contracts to a provider and parses outputs.

Orchestrates the full single-call pipeline:

    structured input
        ↓  LLMPromptBuilder.build_*_request()
    LLMRequest
        ↓  LLMProvider.complete()
    LLMResponse
        ↓  json.loads + output_contract.from_dict()
    structured output

No vendor SDK, no API keys, no network calls.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.quant.dsl import QuantStrategyDSL
    from src.research_candidate.model import ResearchCandidate

from src.llm.contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    ResultCritiqueInput,
    ResultCritiqueOutput,
    StrategyGenerationInput,
    StrategyGenerationOutput,
)
from src.llm.prompt_builder import LLMPromptBuilder
from src.llm.provider import LLMProvider

# Matches ```json ... ``` or ``` ... ``` fences that some providers wrap output in.
_FENCE_RE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n?[ \t]*```\Z", re.DOTALL)


class LLMTaskService:
    """Connects structured LLM contracts to a provider and parses the response.

    Each method runs the full three-step pipeline:
      1. Build an LLMRequest with LLMPromptBuilder.
      2. Call provider.complete(request).
      3. Parse response.content as JSON and convert to an output contract.

    The service is provider-agnostic: use MockLLMProvider for tests or any
    real LLMProvider implementation for production use.

    Usage::

        service = LLMTaskService(provider=MockLLMProvider())
        output = service.generate_hypothesis(inp)
        print(output.hypothesis)
    """

    def __init__(
        self,
        provider: LLMProvider,
        prompt_builder: LLMPromptBuilder | None = None,
    ) -> None:
        self._provider = provider
        self._builder = (
            prompt_builder if prompt_builder is not None else LLMPromptBuilder()
        )

    def generate_hypothesis(
        self, inp: HypothesisPromptInput
    ) -> HypothesisPromptOutput:
        """Generate a research hypothesis from *inp*.

        Args:
            inp: Structured context for hypothesis generation.

        Returns:
            A HypothesisPromptOutput parsed from the provider response.

        Raises:
            ValueError: If the response contains invalid JSON or is missing
                        required output fields.
        """
        request = self._builder.build_hypothesis_request(inp)
        response = self._provider.complete(request)
        data = self._parse_json(response.content, "hypothesis_generation")
        return self._parse_contract(
            HypothesisPromptOutput, data, "hypothesis_generation"
        )

    def generate_strategy(
        self, inp: StrategyGenerationInput
    ) -> StrategyGenerationOutput:
        """Generate a strategy specification from *inp*.

        Args:
            inp: Structured context containing the hypothesis and universe.

        Returns:
            A StrategyGenerationOutput parsed from the provider response.

        Raises:
            ValueError: If the response contains invalid JSON or is missing
                        required output fields.
        """
        request = self._builder.build_strategy_generation_request(inp)
        response = self._provider.complete(request)
        data = self._parse_json(response.content, "strategy_generation")
        return self._parse_contract(
            StrategyGenerationOutput, data, "strategy_generation"
        )

    def generate_quant_dsl(
        self, inp: StrategyGenerationInput
    ) -> "QuantStrategyDSL":
        """Generate a QuantStrategyDSL from *inp*.

        Args:
            inp: Structured context containing the hypothesis and universe.

        Returns:
            A QuantStrategyDSL parsed from the provider response.

        Raises:
            ValueError: If the response contains invalid JSON, is missing
                        required fields, or contains unrecognised factor types.
        """
        from src.quant.dsl import QuantStrategyDSL

        request = self._builder.build_quant_dsl_generation_request(inp)
        response = self._provider.complete(request)
        data = self._parse_json(response.content, "quant_dsl_generation")
        return self._parse_contract(QuantStrategyDSL, data, "quant_dsl_generation")

    def generate_research_candidate(
        self, inp: StrategyGenerationInput
    ) -> "ResearchCandidate":
        """Generate a ResearchCandidate from *inp*.

        Args:
            inp: Structured context containing the hypothesis and universe.

        Returns:
            A ResearchCandidate parsed from the provider response.

        Raises:
            ValueError: If the response contains invalid JSON, is missing
                        required fields, or contains unrecognised enum values.
        """
        from src.research_candidate.model import ResearchCandidate

        request = self._builder.build_research_candidate_generation_request(inp)
        response = self._provider.complete(request)
        data = self._parse_json(response.content, "research_candidate_generation")
        return self._parse_contract(
            ResearchCandidate, data, "research_candidate_generation"
        )

    def critique_results(self, inp: ResultCritiqueInput) -> ResultCritiqueOutput:
        """Critique a backtest result from *inp*.

        Args:
            inp: Structured context containing the strategy spec and results.

        Returns:
            A ResultCritiqueOutput parsed from the provider response.

        Raises:
            ValueError: If the response contains invalid JSON or is missing
                        required output fields.
        """
        request = self._builder.build_result_critique_request(inp)
        response = self._provider.complete(request)
        data = self._parse_json(response.content, "result_critique")
        return self._parse_contract(ResultCritiqueOutput, data, "result_critique")

    @staticmethod
    def _parse_json(content: str, context: str) -> dict[str, Any]:
        stripped = content.strip()
        m = _FENCE_RE.match(stripped)
        if m:
            stripped = m.group(1).strip()
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            snippet = content[:300]
            raise ValueError(
                f"Provider returned invalid JSON for '{context}': {exc}\n"
                f"Content (first 300 chars): {snippet!r}"
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"Provider response for '{context}' must be a JSON object, "
                f"got {type(data).__name__}"
            )
        return data

    @staticmethod
    def _parse_contract(cls: type, data: dict[str, Any], context: str) -> Any:
        try:
            return cls.from_dict(data)
        except (ValueError, KeyError) as exc:
            raise ValueError(
                f"Provider response for '{context}' is missing required fields: {exc}"
            ) from exc
