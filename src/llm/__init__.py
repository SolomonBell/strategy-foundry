"""LLM provider interface and prompt contracts for Strategy Foundry."""

from .contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    ResultCritiqueInput,
    ResultCritiqueOutput,
    StrategyGenerationInput,
    StrategyGenerationOutput,
)
from .provider import LLMMessage, LLMProvider, LLMRequest, LLMResponse

__all__ = [
    "HypothesisPromptInput",
    "HypothesisPromptOutput",
    "LLMMessage",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "ResultCritiqueInput",
    "ResultCritiqueOutput",
    "StrategyGenerationInput",
    "StrategyGenerationOutput",
]
