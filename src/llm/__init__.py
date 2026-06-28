"""LLM provider interface, prompt contracts, and prompt builders for Strategy Foundry."""

from .contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    ResultCritiqueInput,
    ResultCritiqueOutput,
    StrategyGenerationInput,
    StrategyGenerationOutput,
)
from .prompt_builder import LLMPromptBuilder
from .provider import LLMMessage, LLMProvider, LLMRequest, LLMResponse

__all__ = [
    "HypothesisPromptInput",
    "HypothesisPromptOutput",
    "LLMMessage",
    "LLMPromptBuilder",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "ResultCritiqueInput",
    "ResultCritiqueOutput",
    "StrategyGenerationInput",
    "StrategyGenerationOutput",
]
