"""Tests for src/llm/provider.py — LLM interface, dataclasses, and fake provider."""

from __future__ import annotations

import pytest

from src.llm import LLMMessage, LLMProvider, LLMRequest, LLMResponse


# ---------------------------------------------------------------------------
# Fake provider (test-only deterministic double)
# ---------------------------------------------------------------------------


class FakeLLMProvider(LLMProvider):
    """Returns a fixed response without any network call or side effects."""

    def __init__(self, response_content: str = "ok", model: str = "fake-model") -> None:
        self._response_content = response_content
        self._model = model
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        return LLMResponse(content=self._response_content, model=self._model)


# ---------------------------------------------------------------------------
# LLMMessage
# ---------------------------------------------------------------------------


def test_llm_message_fields():
    msg = LLMMessage(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"


def test_llm_message_to_dict():
    d = LLMMessage(role="system", content="You are helpful.").to_dict()
    assert d == {"role": "system", "content": "You are helpful."}


def test_llm_message_from_dict():
    msg = LLMMessage.from_dict({"role": "assistant", "content": "Sure."})
    assert msg.role == "assistant"
    assert msg.content == "Sure."


def test_llm_message_round_trip():
    original = LLMMessage(role="user", content="Tell me something.")
    assert LLMMessage.from_dict(original.to_dict()) == original


def test_llm_message_empty_content_round_trip():
    original = LLMMessage(role="user", content="")
    assert LLMMessage.from_dict(original.to_dict()) == original


# ---------------------------------------------------------------------------
# LLMRequest
# ---------------------------------------------------------------------------


def test_llm_request_temperature_default():
    req = LLMRequest(messages=[])
    assert req.temperature == 0.0


def test_llm_request_max_tokens_default():
    req = LLMRequest(messages=[])
    assert req.max_tokens is None


def test_llm_request_metadata_default():
    req = LLMRequest(messages=[])
    assert req.metadata == {}


def test_llm_request_metadata_default_factory_is_independent():
    req1 = LLMRequest(messages=[])
    req2 = LLMRequest(messages=[])
    req1.metadata["key"] = "value"
    assert "key" not in req2.metadata


def test_llm_request_to_dict_temperature():
    req = LLMRequest(messages=[], temperature=0.7)
    assert req.to_dict()["temperature"] == 0.7


def test_llm_request_to_dict_max_tokens():
    req = LLMRequest(messages=[], max_tokens=100)
    assert req.to_dict()["max_tokens"] == 100


def test_llm_request_to_dict_max_tokens_none():
    req = LLMRequest(messages=[])
    assert req.to_dict()["max_tokens"] is None


def test_llm_request_to_dict_messages():
    req = LLMRequest(messages=[LLMMessage(role="user", content="hi")])
    d = req.to_dict()
    assert len(d["messages"]) == 1
    assert d["messages"][0]["role"] == "user"


def test_llm_request_round_trip():
    original = LLMRequest(
        messages=[
            LLMMessage(role="system", content="Be concise."),
            LLMMessage(role="user", content="What is 2+2?"),
        ],
        temperature=0.2,
        max_tokens=50,
        metadata={"caller": "test"},
    )
    restored = LLMRequest.from_dict(original.to_dict())
    assert restored.temperature == original.temperature
    assert restored.max_tokens == original.max_tokens
    assert restored.metadata == original.metadata
    assert len(restored.messages) == 2
    assert restored.messages[0].role == "system"
    assert restored.messages[1].content == "What is 2+2?"


def test_llm_request_round_trip_max_tokens_none():
    original = LLMRequest(messages=[LLMMessage(role="user", content="x")])
    assert LLMRequest.from_dict(original.to_dict()).max_tokens is None


# ---------------------------------------------------------------------------
# LLMResponse
# ---------------------------------------------------------------------------


def test_llm_response_fields():
    resp = LLMResponse(content="The answer is 4.", model="gpt-x")
    assert resp.content == "The answer is 4."
    assert resp.model == "gpt-x"


def test_llm_response_usage_default():
    resp = LLMResponse(content="hi", model="m")
    assert resp.usage == {}


def test_llm_response_metadata_default():
    resp = LLMResponse(content="hi", model="m")
    assert resp.metadata == {}


def test_llm_response_usage_default_factory_is_independent():
    r1 = LLMResponse(content="a", model="m")
    r2 = LLMResponse(content="b", model="m")
    r1.usage["tokens"] = 10
    assert "tokens" not in r2.usage


def test_llm_response_metadata_default_factory_is_independent():
    r1 = LLMResponse(content="a", model="m")
    r2 = LLMResponse(content="b", model="m")
    r1.metadata["x"] = 1
    assert "x" not in r2.metadata


def test_llm_response_to_dict():
    resp = LLMResponse(
        content="42",
        model="test-model",
        usage={"input_tokens": 5, "output_tokens": 2},
        metadata={"latency_ms": 100},
    )
    d = resp.to_dict()
    assert d["content"] == "42"
    assert d["model"] == "test-model"
    assert d["usage"]["input_tokens"] == 5
    assert d["metadata"]["latency_ms"] == 100


def test_llm_response_from_dict():
    resp = LLMResponse.from_dict(
        {"content": "hello", "model": "m1", "usage": {"tokens": 3}, "metadata": {}}
    )
    assert resp.content == "hello"
    assert resp.model == "m1"
    assert resp.usage == {"tokens": 3}


def test_llm_response_round_trip():
    original = LLMResponse(
        content="Some generated text.",
        model="fake-v1",
        usage={"input_tokens": 10, "output_tokens": 20},
        metadata={"request_id": "abc-123"},
    )
    restored = LLMResponse.from_dict(original.to_dict())
    assert restored.content == original.content
    assert restored.model == original.model
    assert restored.usage == original.usage
    assert restored.metadata == original.metadata


def test_llm_response_round_trip_empty_dicts():
    original = LLMResponse(content="x", model="m")
    restored = LLMResponse.from_dict(original.to_dict())
    assert restored.usage == {}
    assert restored.metadata == {}


# ---------------------------------------------------------------------------
# LLMProvider — abstract enforcement
# ---------------------------------------------------------------------------


def test_llm_provider_cannot_be_instantiated():
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]


def test_llm_provider_subclass_missing_complete_cannot_be_instantiated():
    class Incomplete(LLMProvider):
        pass

    with pytest.raises(TypeError):
        Incomplete()


# ---------------------------------------------------------------------------
# FakeLLMProvider — interface compliance
# ---------------------------------------------------------------------------


def test_fake_provider_is_subclass_of_llm_provider():
    assert issubclass(FakeLLMProvider, LLMProvider)


def test_fake_provider_can_be_instantiated():
    assert FakeLLMProvider() is not None


def test_fake_provider_complete_returns_llm_response():
    provider = FakeLLMProvider()
    req = LLMRequest(messages=[LLMMessage(role="user", content="hello")])
    assert isinstance(provider.complete(req), LLMResponse)


def test_fake_provider_returns_configured_content():
    provider = FakeLLMProvider(response_content="the answer")
    req = LLMRequest(messages=[LLMMessage(role="user", content="?")])
    assert provider.complete(req).content == "the answer"


def test_fake_provider_returns_configured_model():
    provider = FakeLLMProvider(model="test-model-v1")
    req = LLMRequest(messages=[LLMMessage(role="user", content="x")])
    assert provider.complete(req).model == "test-model-v1"


def test_fake_provider_is_deterministic():
    provider = FakeLLMProvider(response_content="fixed")
    req = LLMRequest(messages=[LLMMessage(role="user", content="x")])
    assert provider.complete(req).content == provider.complete(req).content


def test_fake_provider_records_calls():
    provider = FakeLLMProvider()
    req = LLMRequest(messages=[LLMMessage(role="user", content="x")])
    provider.complete(req)
    assert len(provider.calls) == 1
    assert provider.calls[0] is req


def test_fake_provider_no_network():
    """FakeLLMProvider must complete without any socket activity."""
    import socket

    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        provider = FakeLLMProvider()
        req = LLMRequest(messages=[LLMMessage(role="user", content="hello")])
        resp = provider.complete(req)
        assert resp.content == "ok"
    finally:
        socket.socket = original_socket
