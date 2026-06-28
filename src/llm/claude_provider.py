"""Anthropic Claude implementation of the LLMProvider interface.

Translates LLMRequest → Anthropic Messages API → LLMResponse.

No autonomous looping, no proprietary data forwarding by default, no API key
required at import time.  Inject a fake client for testing:

    provider = ClaudeProvider(model="claude-sonnet-4-6", client=fake_client)

Real usage reads ANTHROPIC_API_KEY from the environment when no api_key
argument is supplied:

    provider = ClaudeProvider(model="claude-sonnet-4-6")
"""

from __future__ import annotations

from typing import Any

from src.llm.provider import LLMProvider, LLMRequest, LLMResponse

_DEFAULT_MAX_TOKENS: int = 4096

_VALID_ROLES = frozenset({"system", "user", "assistant"})


class ClaudeProvider(LLMProvider):
    """Anthropic Claude provider for the Strategy Foundry LLM pipeline.

    System messages are routed to the Anthropic ``system`` parameter;
    user and assistant messages form the ``messages`` list. Multiple
    system messages are joined with "\\n\\n".

    Args:
        model:       Claude model identifier, e.g. ``"claude-sonnet-4-6"``.
        api_key:     Anthropic API key. Defaults to ``ANTHROPIC_API_KEY`` in
                     the environment when constructing a real client.
        client:      Pre-constructed Anthropic-compatible client. When given,
                     no real client is created — use this for testing.
        timeout:     Per-request timeout in seconds forwarded to the SDK.
        max_retries: Maximum retries on transient errors forwarded to the SDK.

    Usage::

        provider = ClaudeProvider(model="claude-sonnet-4-6")
        response = provider.complete(request)
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: Any | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("ClaudeProvider requires a non-empty model name")
        self._model = model
        self._client: Any = (
            client if client is not None
            else self._build_client(api_key, timeout, max_retries)
        )

    # ------------------------------------------------------------------
    # LLMProvider implementation
    # ------------------------------------------------------------------

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send *request* to the Claude Messages API and return the result.

        Args:
            request: Structured LLM request with messages and sampling config.

        Returns:
            An LLMResponse with the generated text and provider metadata.

        Raises:
            ValueError: If the request is empty, contains unsupported roles,
                        or has no user/assistant messages after system extraction.
        """
        self._validate(request)

        system_text, conversation = self._partition_messages(request)
        max_tokens = (
            request.max_tokens if request.max_tokens is not None else _DEFAULT_MAX_TOKENS
        )

        create_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": request.temperature,
            "messages": conversation,
        }
        if system_text:
            create_kwargs["system"] = system_text

        raw = self._client.messages.create(**create_kwargs)

        return LLMResponse(
            content=self._extract_text(raw),
            model=raw.model,
            usage=self._extract_usage(raw),
            metadata={
                "provider": "anthropic",
                "model": self._model,
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_client(
        api_key: str | None,
        timeout: float | None,
        max_retries: int | None,
    ) -> Any:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required to use ClaudeProvider. "
                "Install it with: pip install anthropic"
            ) from exc

        kwargs: dict[str, Any] = {}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return anthropic.Anthropic(**kwargs)

    @staticmethod
    def _validate(request: LLMRequest) -> None:
        if not request.messages:
            raise ValueError("request must have at least one message")
        for msg in request.messages:
            if msg.role not in _VALID_ROLES:
                raise ValueError(
                    f"Unsupported role '{msg.role}'. "
                    f"Supported roles: {sorted(_VALID_ROLES)}"
                )

    @staticmethod
    def _partition_messages(
        request: LLMRequest,
    ) -> tuple[str, list[dict[str, str]]]:
        """Split messages into (system_text, conversation_list).

        Raises:
            ValueError: If there are no user or assistant messages.
        """
        system_parts: list[str] = []
        conversation: list[dict[str, str]] = []

        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                conversation.append({"role": msg.role, "content": msg.content})

        if not conversation:
            raise ValueError(
                "request must contain at least one user or assistant message; "
                "system-only requests are not supported by the Anthropic Messages API"
            )

        return "\n\n".join(system_parts), conversation

    @staticmethod
    def _extract_text(raw: Any) -> str:
        """Concatenate text from all TextBlock-like content blocks."""
        return "".join(
            block.text for block in raw.content if hasattr(block, "text")
        )

    @staticmethod
    def _extract_usage(raw: Any) -> dict[str, Any]:
        """Map Anthropic usage fields to a plain dict."""
        usage = getattr(raw, "usage", None)
        if usage is None:
            return {}
        result: dict[str, Any] = {}
        for fname in ("input_tokens", "output_tokens"):
            val = getattr(usage, fname, None)
            if val is not None:
                result[fname] = val
        return result
