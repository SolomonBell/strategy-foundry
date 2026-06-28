"""Abstract LLM provider interface and structured request/response types.

Defines the contract for interacting with language models. No vendor SDK
is imported here. Concrete implementations (Claude, Gemini, OpenAI, or any
future provider) subclass LLMProvider and implement complete().

No network calls, no API keys, no autonomous looping.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMMessage:
    """A single message in an LLM conversation.

    Attributes:
        role:    Speaker role — typically "system", "user", or "assistant".
        content: Text of the message.
    """

    role: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMMessage:
        return cls(role=str(data["role"]), content=str(data["content"]))


@dataclass
class LLMRequest:
    """All inputs needed to make a single LLM completion call.

    Attributes:
        messages:    Ordered list of messages forming the conversation context.
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens:  Upper bound on response length; None means provider default.
        metadata:    Arbitrary caller-defined key/value pairs passed through
                     to the provider for logging, tracing, or routing.
    """

    messages: list[LLMMessage]
    temperature: float = 0.0
    max_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": [m.to_dict() for m in self.messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMRequest:
        return cls(
            messages=[LLMMessage.from_dict(m) for m in data["messages"]],
            temperature=float(data.get("temperature", 0.0)),
            max_tokens=(
                int(data["max_tokens"]) if data.get("max_tokens") is not None else None
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class LLMResponse:
    """The text content and metadata returned by an LLM provider.

    Attributes:
        content:  The generated text.
        model:    Identifier of the model that produced this response.
        usage:    Token counts or other billing/quota metadata from the provider.
        metadata: Arbitrary provider-defined or caller-defined key/value pairs.
    """

    content: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "usage": dict(self.usage),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMResponse:
        return cls(
            content=str(data["content"]),
            model=str(data["model"]),
            usage=dict(data.get("usage", {})),
            metadata=dict(data.get("metadata", {})),
        )


class LLMProvider(ABC):
    """Abstract base class for LLM completion providers.

    Subclasses connect to a specific vendor (Claude, Gemini, OpenAI, etc.)
    and translate LLMRequest → vendor API → LLMResponse.

    No network calls, API keys, or vendor dependencies belong in this module.
    """

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send *request* to the provider and return the completion.

        Args:
            request: The LLMRequest containing messages, temperature, and options.

        Returns:
            An LLMResponse with the generated content and provider metadata.
        """
