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


def _repair_universe_type_in_raw_data(
    data: dict[str, Any], universe: list[str]
) -> list[str]:
    """Repair missing universe_type in the universe_model sub-dict of *data*.

    Returns a list of warning strings (one entry per repair; empty when no
    repair was needed or universe_type cannot be inferred).

    Conditions for repair:
        - data["universe_model"] is a dict
        - data["universe_model"]["universe_type"] is absent
        - *universe* is non-empty (required to infer the type)

    Inference order:
        1. Catalog lookup by universe_model["name"] (authoritative).
        2. Fallback: single symbol → "single_symbol"; multiple → "etf_basket".

    Fields that cannot be safely inferred are left as-is so they raise a
    ValueError in the subsequent from_dict() call (no silent masking).
    """
    um_data = data.get("universe_model")
    if not isinstance(um_data, dict):
        return []
    if "universe_type" in um_data:
        return []
    if not universe:
        return []

    # Step 1: catalog lookup by universe model name
    um_name: str = str(um_data.get("name") or "")
    if um_name:
        from src.universe.catalog import _CATALOG  # noqa: PLC0415

        cat_entry = _CATALOG.get(um_name.lower())
        if cat_entry is not None:
            inferred = cat_entry.universe_type
            um_data["universe_type"] = inferred
            return [
                f"repaired missing universe_type from campaign universe: "
                f"{um_name!r} → {inferred!r}"
            ]

    # Step 2: infer from input universe size
    inferred = "single_symbol" if len(universe) == 1 else "etf_basket"
    um_data["universe_type"] = inferred
    return [
        f"repaired missing universe_type from campaign universe: "
        f"{universe!r} → {inferred!r}"
    ]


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

    def generate_research_candidate(
        self,
        inp: StrategyGenerationInput,
        *,
        warnings: list[str] | None = None,
    ) -> "ResearchCandidate":
        """Generate a ResearchCandidate from *inp*.

        Args:
            inp:      Structured context containing the hypothesis and universe.
            warnings: Optional list to collect repair warnings.  When provided,
                      any deterministic pre-parse repairs applied to the raw
                      provider response are appended here as human-readable
                      strings.  Pass an empty list to collect them; omit (or
                      pass None) to discard them silently.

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

        # Pre-parse repair: fill in missing universe_type when it can be inferred.
        repair_warnings = _repair_universe_type_in_raw_data(data, list(inp.universe))
        if warnings is not None:
            warnings.extend(repair_warnings)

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
