"""Deterministic mock LLM provider for local testing and dry-run development.

Returns canned JSON responses keyed on request.metadata["prompt_type"].
No network calls, no API keys, no randomness.

Supported prompt types:

    hypothesis_generation  → HypothesisPromptOutput-compatible JSON
    strategy_generation    → StrategyGenerationOutput-compatible JSON
    result_critique        → ResultCritiqueOutput-compatible JSON
"""

from __future__ import annotations

import json

from src.llm.provider import LLMProvider, LLMRequest, LLMResponse

_VALID_ROLES = frozenset({"system", "user", "assistant"})

_CANNED: dict[str, dict] = {
    "hypothesis_generation": {
        "expected_edge": (
            "Systematic long-only exposure to recent 12-month winners "
            "captures the momentum premium."
        ),
        "hypothesis": (
            "Momentum in large-cap equities persists over 12-month lookback periods."
        ),
        "rationale": (
            "Academic literature and empirical evidence support the existence of "
            "time-series momentum in equity markets."
        ),
        "risks": [
            "regime change may reverse the momentum factor",
            "crowded trade risk in momentum strategies",
        ],
    },
    "strategy_generation": {
        "assumptions": [
            "daily bar data available",
            "no transaction costs modelled",
        ],
        "risks": [
            "momentum reversal in bear markets",
            "data snooping bias",
        ],
        "strategy_spec_candidate": {
            "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
            "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
            "name": "momentum-v1",
            "stop_loss_pct": -0.10,
            "universe": ["SPY"],
        },
    },
    "result_critique": {
        "critique": (
            "The strategy shows moderate performance but falls short on "
            "risk-adjusted returns relative to benchmark."
        ),
        "failure_modes": [
            "excessive drawdown under trending conditions",
            "low Sharpe in sideways markets",
        ],
        "suggested_research_directions": [
            "explore volatility-adjusted momentum signals",
            "add a regime filter based on market breadth",
        ],
    },
}


class MockLLMProvider(LLMProvider):
    """Deterministic mock LLM provider for local testing and dry-run development.

    Returns fixed canned JSON responses without any network call. Intended for:
      - Pipeline integration tests that require a real LLMProvider in the call chain.
      - Dry-run development before a real vendor provider is wired up.

    No sleeping, no randomness, no environment variables required.

    Usage::

        provider = MockLLMProvider()
        request = LLMPromptBuilder().build_hypothesis_request(inp)
        response = provider.complete(request)
        output = HypothesisPromptOutput.from_dict(json.loads(response.content))
    """

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return a canned JSON response for *request*.

        Args:
            request: The LLMRequest to process.

        Returns:
            An LLMResponse whose content is a JSON string matching the
            expected output contract for the request's prompt_type.

        Raises:
            ValueError: If the request has no messages, a message has an
                        unrecognised role, prompt_type is absent from metadata,
                        or prompt_type is not one of the supported values.
        """
        self._validate(request)

        prompt_type: str = request.metadata["prompt_type"]
        if prompt_type not in _CANNED:
            raise ValueError(
                f"Unknown prompt_type '{prompt_type}'. "
                f"Supported: {sorted(_CANNED)}"
            )

        content = json.dumps(_CANNED[prompt_type], sort_keys=True)

        input_chars = sum(len(m.content) for m in request.messages)
        output_chars = len(content)

        return LLMResponse(
            content=content,
            model="mock-llm",
            usage={
                "input_chars": input_chars,
                "output_chars": output_chars,
                "total_chars": input_chars + output_chars,
            },
            metadata={
                "deterministic": True,
                "prompt_type": prompt_type,
                "provider": "mock",
            },
        )

    @staticmethod
    def _validate(request: LLMRequest) -> None:
        if not request.messages:
            raise ValueError(
                "request must have at least one message"
            )
        for msg in request.messages:
            if msg.role not in _VALID_ROLES:
                raise ValueError(
                    f"Invalid role '{msg.role}'. "
                    f"Valid roles: {sorted(_VALID_ROLES)}"
                )
        if "prompt_type" not in request.metadata:
            raise ValueError(
                "request.metadata must include 'prompt_type'"
            )
