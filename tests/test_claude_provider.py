"""Tests for src/llm/claude_provider.py — ClaudeProvider.

All tests inject a fake client; no network calls, no ANTHROPIC_API_KEY required.

The fake client hierarchy mirrors what the real Anthropic SDK provides:
  _FakeClient.messages  →  _FakeMessages (records create() kwargs)
  _FakeMessages.create() → _FakeMessage (mock anthropic.types.Message)
  _FakeMessage.content  →  list of _FakeTextBlock objects
  _FakeMessage.usage    →  _FakeUsage with input_tokens / output_tokens
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from typing import Any

import pytest

from src.llm.claude_provider import ClaudeProvider, _DEFAULT_MAX_TOKENS
from src.llm.contracts import HypothesisPromptInput
from src.llm.mock_provider import MockLLMProvider
from src.llm.prompt_builder import LLMPromptBuilder
from src.llm.provider import LLMMessage, LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService


# ---------------------------------------------------------------------------
# Fake Anthropic client / response objects
# ---------------------------------------------------------------------------


@dataclass
class _FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class _FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50


@dataclass
class _FakeMessage:
    content: list = field(default_factory=list)
    model: str = "claude-sonnet-4-6"
    usage: _FakeUsage = field(default_factory=_FakeUsage)


class _FakeMessages:
    """Mimics anthropic.resources.messages.Messages — records create() kwargs."""

    def __init__(self, response: _FakeMessage) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _FakeMessage:
        self.calls.append(dict(kwargs))
        return self._response


class _FakeClient:
    """Mimics anthropic.Anthropic — exposes a fake messages resource."""

    def __init__(self, response: _FakeMessage | None = None) -> None:
        resp = response if response is not None else _FakeMessage(
            content=[_FakeTextBlock(text="default response")]
        )
        self.messages = _FakeMessages(resp)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_provider(
    text: str = "response text",
    model_id: str = "claude-sonnet-4-6",
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> tuple[ClaudeProvider, _FakeClient]:
    fake_resp = _FakeMessage(
        content=[_FakeTextBlock(text=text)],
        model=model_id,
        usage=_FakeUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )
    client = _FakeClient(fake_resp)
    provider = ClaudeProvider(model=model_id, client=client)
    return provider, client


def _simple_user_request(content: str = "hello") -> LLMRequest:
    return LLMRequest(messages=[LLMMessage(role="user", content=content)])


# ---------------------------------------------------------------------------
# Interface compliance
# ---------------------------------------------------------------------------


def test_claude_provider_is_subclass_of_llm_provider():
    assert issubclass(ClaudeProvider, LLMProvider)


def test_claude_provider_instantiates_with_fake_client():
    provider, _ = _make_provider()
    assert provider is not None


def test_import_does_not_require_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Re-importing should not raise
    import importlib
    import src.llm.claude_provider as mod
    importlib.reload(mod)
    assert mod.ClaudeProvider is not None


# ---------------------------------------------------------------------------
# complete() — response content
# ---------------------------------------------------------------------------


def test_complete_returns_llm_response():
    provider, _ = _make_provider()
    result = provider.complete(_simple_user_request())
    assert isinstance(result, LLMResponse)


def test_complete_content_matches_fake_text():
    provider, _ = _make_provider(text="the generated text")
    result = provider.complete(_simple_user_request())
    assert result.content == "the generated text"


def test_complete_model_comes_from_api_response():
    provider, _ = _make_provider(model_id="claude-haiku-4-5-20251001")
    result = provider.complete(_simple_user_request())
    assert result.model == "claude-haiku-4-5-20251001"


def test_complete_metadata_provider_is_anthropic():
    provider, _ = _make_provider()
    result = provider.complete(_simple_user_request())
    assert result.metadata["provider"] == "anthropic"


def test_complete_metadata_includes_model():
    model_id = "claude-opus-4-8"
    fake_resp = _FakeMessage(content=[_FakeTextBlock("ok")], model=model_id)
    client = _FakeClient(fake_resp)
    provider = ClaudeProvider(model=model_id, client=client)
    result = provider.complete(_simple_user_request())
    assert result.metadata["model"] == model_id


def test_complete_usage_input_tokens():
    provider, _ = _make_provider(input_tokens=123)
    result = provider.complete(_simple_user_request())
    assert result.usage["input_tokens"] == 123


def test_complete_usage_output_tokens():
    provider, _ = _make_provider(output_tokens=77)
    result = provider.complete(_simple_user_request())
    assert result.usage["output_tokens"] == 77


# ---------------------------------------------------------------------------
# Message routing — system parameter
# ---------------------------------------------------------------------------


def test_system_message_sent_as_system_param():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[
        LLMMessage(role="system", content="You are a quant researcher."),
        LLMMessage(role="user", content="hi"),
    ]))
    call = fake.messages.calls[0]
    assert call["system"] == "You are a quant researcher."


def test_system_message_not_in_messages_list():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[
        LLMMessage(role="system", content="System prompt."),
        LLMMessage(role="user", content="hi"),
    ]))
    call = fake.messages.calls[0]
    roles = [m["role"] for m in call["messages"]]
    assert "system" not in roles


def test_no_system_message_omits_system_param():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[LLMMessage(role="user", content="hi")]))
    call = fake.messages.calls[0]
    assert "system" not in call


def test_multiple_system_messages_joined():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[
        LLMMessage(role="system", content="Part A."),
        LLMMessage(role="system", content="Part B."),
        LLMMessage(role="user", content="question"),
    ]))
    call = fake.messages.calls[0]
    assert "Part A." in call["system"]
    assert "Part B." in call["system"]


def test_user_message_in_messages_list():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[LLMMessage(role="user", content="my query")]))
    call = fake.messages.calls[0]
    assert any(m["role"] == "user" and m["content"] == "my query" for m in call["messages"])


def test_assistant_message_in_messages_list():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[
        LLMMessage(role="user", content="q"),
        LLMMessage(role="assistant", content="a"),
        LLMMessage(role="user", content="follow-up"),
    ]))
    call = fake.messages.calls[0]
    roles = [m["role"] for m in call["messages"]]
    assert "assistant" in roles


def test_conversation_order_preserved():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(messages=[
        LLMMessage(role="user", content="first"),
        LLMMessage(role="assistant", content="second"),
        LLMMessage(role="user", content="third"),
    ]))
    call = fake.messages.calls[0]
    contents = [m["content"] for m in call["messages"]]
    assert contents == ["first", "second", "third"]


# ---------------------------------------------------------------------------
# API parameters passed to client
# ---------------------------------------------------------------------------


def test_model_id_passed_to_api():
    provider, fake = _make_provider(model_id="claude-opus-4-8")
    provider.complete(_simple_user_request())
    assert fake.messages.calls[0]["model"] == "claude-opus-4-8"


def test_temperature_passed_to_api():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(
        messages=[LLMMessage(role="user", content="hi")],
        temperature=0.5,
    ))
    assert fake.messages.calls[0]["temperature"] == pytest.approx(0.5)


def test_explicit_max_tokens_passed_to_api():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(
        messages=[LLMMessage(role="user", content="hi")],
        max_tokens=1024,
    ))
    assert fake.messages.calls[0]["max_tokens"] == 1024


def test_none_max_tokens_uses_default():
    provider, fake = _make_provider()
    provider.complete(LLMRequest(
        messages=[LLMMessage(role="user", content="hi")],
        max_tokens=None,
    ))
    assert fake.messages.calls[0]["max_tokens"] == _DEFAULT_MAX_TOKENS


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


def test_empty_messages_raises_value_error():
    provider, _ = _make_provider()
    with pytest.raises(ValueError, match="message"):
        provider.complete(LLMRequest(messages=[]))


def test_unsupported_role_raises_value_error():
    provider, _ = _make_provider()
    with pytest.raises(ValueError, match="role"):
        provider.complete(LLMRequest(messages=[LLMMessage(role="tool", content="x")]))


def test_unsupported_role_error_names_bad_role():
    provider, _ = _make_provider()
    with pytest.raises(ValueError, match="bad_role"):
        provider.complete(LLMRequest(messages=[LLMMessage(role="bad_role", content="x")]))


def test_system_only_messages_raises_value_error():
    provider, _ = _make_provider()
    with pytest.raises(ValueError):
        provider.complete(LLMRequest(messages=[LLMMessage(role="system", content="only")]))


def test_empty_model_name_raises_value_error():
    client = _FakeClient()
    with pytest.raises(ValueError, match="model"):
        ClaudeProvider(model="", client=client)


# ---------------------------------------------------------------------------
# Multi-block text extraction
# ---------------------------------------------------------------------------


def test_multiple_text_blocks_concatenated():
    resp = _FakeMessage(
        content=[_FakeTextBlock("hello"), _FakeTextBlock(" world")],
    )
    provider = ClaudeProvider(model="claude-sonnet-4-6", client=_FakeClient(resp))
    result = provider.complete(_simple_user_request())
    assert result.content == "hello world"


def test_non_text_blocks_skipped():
    class _NonTextBlock:
        type = "image"

    resp = _FakeMessage(
        content=[_NonTextBlock(), _FakeTextBlock("text only")],
    )
    provider = ClaudeProvider(model="claude-sonnet-4-6", client=_FakeClient(resp))
    result = provider.complete(_simple_user_request())
    assert result.content == "text only"


def test_empty_content_list_yields_empty_string():
    resp = _FakeMessage(content=[])
    provider = ClaudeProvider(model="claude-sonnet-4-6", client=_FakeClient(resp))
    result = provider.complete(_simple_user_request())
    assert result.content == ""


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_call_with_fake_client():
    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args: Any, **kwargs: Any) -> int:
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket  # type: ignore[misc]
    try:
        provider, _ = _make_provider()
        result = provider.complete(_simple_user_request())
        assert isinstance(result, LLMResponse)
    finally:
        socket.socket = original_socket


# ---------------------------------------------------------------------------
# Integration with LLMTaskService
# ---------------------------------------------------------------------------


def _canned_hypothesis_json() -> str:
    """Return canned hypothesis JSON from MockLLMProvider (guaranteed valid)."""
    mock = MockLLMProvider()
    builder = LLMPromptBuilder()
    inp = HypothesisPromptInput(research_context="momentum research")
    req = builder.build_hypothesis_request(inp)
    return mock.complete(req).content


def test_llm_task_service_with_fake_claude_client():
    canned = _canned_hypothesis_json()
    resp = _FakeMessage(content=[_FakeTextBlock(text=canned)])
    provider = ClaudeProvider(model="claude-sonnet-4-6", client=_FakeClient(resp))
    service = LLMTaskService(provider=provider)
    inp = HypothesisPromptInput(research_context="momentum research")
    output = service.generate_hypothesis(inp)
    assert isinstance(output.hypothesis, str) and output.hypothesis


def test_llm_task_service_fake_claude_is_deterministic():
    canned = _canned_hypothesis_json()
    resp = _FakeMessage(content=[_FakeTextBlock(text=canned)])
    provider = ClaudeProvider(model="claude-sonnet-4-6", client=_FakeClient(resp))
    service = LLMTaskService(provider=provider)
    inp = HypothesisPromptInput(research_context="volatility research")
    r1 = service.generate_hypothesis(inp)
    r2 = service.generate_hypothesis(inp)
    assert r1.hypothesis == r2.hypothesis
    assert r1.rationale == r2.rationale
