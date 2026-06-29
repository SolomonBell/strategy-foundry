"""Tests for AIQuantStrategyGenerationService and AIQuantStrategyGenerationResult
(Phase 11C).

All tests use fake LLMProvider implementations that return canned JSON without
any network call.  No real Claude/Anthropic calls are made.

Coverage:
  • Happy-path generation for MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE.
  • Invalid DSL (failing QuantStrategyDSLValidator) → structured errors.
  • Unsupported VOLATILITY factor → adapter ValueError → structured errors.
  • Multiple factors → adapter ValueError → structured errors.
  • Malformed provider JSON → parse ValueError → structured errors.
  • AIQuantStrategyGenerationResult.valid property.
  • AIQuantStrategyGenerationResult.to_dict / from_dict.
  • Adapter injection and default-adapter creation.
  • Determinism with fixed fake provider.
  • Package-level imports from src.llm.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.llm.ai_quant_service import (
    AIQuantStrategyGenerationResult,
    AIQuantStrategyGenerationService,
)
from src.llm.contracts import StrategyGenerationInput
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantFactorType, QuantStrategyDSL


# ---------------------------------------------------------------------------
# Fake provider helpers
# ---------------------------------------------------------------------------


class _FixedProvider(LLMProvider):
    """Returns the same canned content for every call — no network."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="test-model")


def _make_service(
    content: str,
    adapter: QuantDSLToStrategySpecAdapter | None = None,
) -> AIQuantStrategyGenerationService:
    task_service = LLMTaskService(provider=_FixedProvider(content))
    return AIQuantStrategyGenerationService(task_service=task_service, adapter=adapter)


def _make_input(**overrides) -> StrategyGenerationInput:
    defaults: dict = dict(
        hypothesis="Momentum in SPY persists over 252-bar lookback periods.",
        universe=["SPY"],
        constraints={},
        hypothesis_id="hyp-test-123",
    )
    defaults.update(overrides)
    return StrategyGenerationInput(**defaults)


# ---------------------------------------------------------------------------
# Canned DSL JSON fixtures
# ---------------------------------------------------------------------------

_MOMENTUM_DSL: dict = {
    "name": "momentum-252-v1",
    "description": "252-day price momentum strategy on SPY.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "252d-momentum",
            "factor_type": "momentum",
            "lookback": 252,
            "weight": 1.0,
            "direction": "positive",
        }
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_RETURN_LOOKBACK_DSL: dict = {
    "name": "return-126-v1",
    "description": "126-day return lookback strategy.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "126d-return",
            "factor_type": "return_lookback",
            "lookback": 126,
            "weight": 1.0,
            "direction": "positive",
        }
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_SMA_DISTANCE_DSL: dict = {
    "name": "sma-distance-200-v1",
    "description": "200-bar SMA distance regime filter.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "200d-sma",
            "factor_type": "sma_distance",
            "lookback": 200,
            "weight": 1.0,
            "direction": "positive",
        }
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_VOLATILITY_DSL: dict = {
    "name": "vol-20-v1",
    "description": "20-bar realised volatility strategy.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "20d-vol",
            "factor_type": "volatility",
            "lookback": 20,
            "weight": 1.0,
            "direction": "negative",
        }
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_MULTI_FACTOR_DSL: dict = {
    "name": "multi-factor-v1",
    "description": "Two-factor strategy (invalid in v1).",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "252d-momentum",
            "factor_type": "momentum",
            "lookback": 252,
            "weight": 1.0,
            "direction": "positive",
        },
        {
            "name": "63d-return",
            "factor_type": "return_lookback",
            "lookback": 63,
            "weight": 0.5,
            "direction": "positive",
        },
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_INVALID_NAME_DSL: dict = {
    "name": "",  # empty name → DSL validation error
    "description": "Empty name strategy.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "252d-momentum",
            "factor_type": "momentum",
            "lookback": 252,
            "weight": 1.0,
            "direction": "positive",
        }
    ],
    "entry_threshold": 0.5,
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_INVALID_THRESHOLD_DSL: dict = {
    "name": "bad-thresholds-v1",
    "description": "entry_threshold <= exit_threshold.",
    "universe": ["SPY"],
    "factors": [
        {
            "name": "252d-momentum",
            "factor_type": "momentum",
            "lookback": 252,
            "weight": 1.0,
            "direction": "positive",
        }
    ],
    "entry_threshold": 0.0,  # same as exit → invalid
    "exit_threshold": 0.0,
    "max_position_pct": 0.10,
    "rebalance_frequency": "daily",
    "holding_period_days": None,
    "benchmark": "SPY",
}

_MALFORMED_JSON = "not { valid json"

_MISSING_FIELDS_JSON = json.dumps({"description": "missing required keys"})


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_result_importable_from_src_llm():
    from src.llm import AIQuantStrategyGenerationResult as R
    assert R is AIQuantStrategyGenerationResult


def test_service_importable_from_src_llm():
    from src.llm import AIQuantStrategyGenerationService as S
    assert S is AIQuantStrategyGenerationService


# ---------------------------------------------------------------------------
# Happy path — MOMENTUM
# ---------------------------------------------------------------------------


def test_momentum_result_is_valid():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.valid


def test_momentum_result_has_no_errors():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.errors == []


def test_momentum_result_has_quant_dsl():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.quant_dsl is not None


def test_momentum_result_dsl_is_quant_strategy_dsl():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert isinstance(result.quant_dsl, QuantStrategyDSL)


def test_momentum_result_has_strategy_spec():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is not None


def test_momentum_spec_signal_name():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec.signals[0].name == "momentum_252"


def test_momentum_dsl_factor_type():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.quant_dsl.factors[0].factor_type == QuantFactorType.MOMENTUM


# ---------------------------------------------------------------------------
# Happy path — RETURN_LOOKBACK
# ---------------------------------------------------------------------------


def test_return_lookback_result_is_valid():
    result = _make_service(json.dumps(_RETURN_LOOKBACK_DSL)).generate_quant_strategy(_make_input())
    assert result.valid


def test_return_lookback_result_has_strategy_spec():
    result = _make_service(json.dumps(_RETURN_LOOKBACK_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is not None


def test_return_lookback_spec_signal_name():
    result = _make_service(json.dumps(_RETURN_LOOKBACK_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec.signals[0].name == "return_126"


# ---------------------------------------------------------------------------
# Happy path — SMA_DISTANCE
# ---------------------------------------------------------------------------


def test_sma_distance_result_is_valid():
    result = _make_service(json.dumps(_SMA_DISTANCE_DSL)).generate_quant_strategy(_make_input())
    assert result.valid


def test_sma_distance_result_has_strategy_spec():
    result = _make_service(json.dumps(_SMA_DISTANCE_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is not None


def test_sma_distance_spec_signal_name():
    result = _make_service(json.dumps(_SMA_DISTANCE_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec.signals[0].name == "sma_200"


# ---------------------------------------------------------------------------
# Invalid DSL — QuantStrategyDSLValidator failures
# ---------------------------------------------------------------------------


def test_invalid_name_result_is_not_valid():
    result = _make_service(json.dumps(_INVALID_NAME_DSL)).generate_quant_strategy(_make_input())
    assert not result.valid


def test_invalid_name_result_has_errors():
    result = _make_service(json.dumps(_INVALID_NAME_DSL)).generate_quant_strategy(_make_input())
    assert len(result.errors) > 0


def test_invalid_name_strategy_spec_is_none():
    result = _make_service(json.dumps(_INVALID_NAME_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is None


def test_invalid_name_quant_dsl_is_set():
    # DSL is parsed successfully before validation fails; quant_dsl should be present
    result = _make_service(json.dumps(_INVALID_NAME_DSL)).generate_quant_strategy(_make_input())
    assert result.quant_dsl is not None


def test_invalid_threshold_result_is_not_valid():
    result = _make_service(json.dumps(_INVALID_THRESHOLD_DSL)).generate_quant_strategy(_make_input())
    assert not result.valid


def test_invalid_threshold_error_mentions_threshold():
    result = _make_service(json.dumps(_INVALID_THRESHOLD_DSL)).generate_quant_strategy(_make_input())
    combined = " ".join(result.errors).lower()
    assert "threshold" in combined


# ---------------------------------------------------------------------------
# Adapter failures — VOLATILITY and multiple factors
# ---------------------------------------------------------------------------


def test_volatility_result_is_not_valid():
    result = _make_service(json.dumps(_VOLATILITY_DSL)).generate_quant_strategy(_make_input())
    assert not result.valid


def test_volatility_result_has_errors():
    result = _make_service(json.dumps(_VOLATILITY_DSL)).generate_quant_strategy(_make_input())
    assert len(result.errors) > 0


def test_volatility_error_mentions_volatility():
    result = _make_service(json.dumps(_VOLATILITY_DSL)).generate_quant_strategy(_make_input())
    combined = " ".join(result.errors).lower()
    assert "volatility" in combined


def test_volatility_strategy_spec_is_none():
    result = _make_service(json.dumps(_VOLATILITY_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is None


def test_volatility_quant_dsl_is_set():
    # DSL parsed and validated OK; only adapter fails
    result = _make_service(json.dumps(_VOLATILITY_DSL)).generate_quant_strategy(_make_input())
    assert result.quant_dsl is not None


def test_multi_factor_result_is_not_valid():
    result = _make_service(json.dumps(_MULTI_FACTOR_DSL)).generate_quant_strategy(_make_input())
    assert not result.valid


def test_multi_factor_result_has_errors():
    result = _make_service(json.dumps(_MULTI_FACTOR_DSL)).generate_quant_strategy(_make_input())
    assert len(result.errors) > 0


def test_multi_factor_strategy_spec_is_none():
    result = _make_service(json.dumps(_MULTI_FACTOR_DSL)).generate_quant_strategy(_make_input())
    assert result.strategy_spec is None


def test_multi_factor_quant_dsl_is_set():
    result = _make_service(json.dumps(_MULTI_FACTOR_DSL)).generate_quant_strategy(_make_input())
    assert result.quant_dsl is not None


# ---------------------------------------------------------------------------
# Parse failures — malformed JSON and missing required fields
# ---------------------------------------------------------------------------


def test_malformed_json_result_is_not_valid():
    result = _make_service(_MALFORMED_JSON).generate_quant_strategy(_make_input())
    assert not result.valid


def test_malformed_json_result_has_errors():
    result = _make_service(_MALFORMED_JSON).generate_quant_strategy(_make_input())
    assert len(result.errors) > 0


def test_malformed_json_quant_dsl_is_none():
    result = _make_service(_MALFORMED_JSON).generate_quant_strategy(_make_input())
    assert result.quant_dsl is None


def test_malformed_json_strategy_spec_is_none():
    result = _make_service(_MALFORMED_JSON).generate_quant_strategy(_make_input())
    assert result.strategy_spec is None


def test_missing_fields_json_result_is_not_valid():
    result = _make_service(_MISSING_FIELDS_JSON).generate_quant_strategy(_make_input())
    assert not result.valid


def test_missing_fields_json_quant_dsl_is_none():
    result = _make_service(_MISSING_FIELDS_JSON).generate_quant_strategy(_make_input())
    assert result.quant_dsl is None


# ---------------------------------------------------------------------------
# AIQuantStrategyGenerationResult — valid property
# ---------------------------------------------------------------------------


def test_valid_property_true_when_no_errors():
    r = AIQuantStrategyGenerationResult(quant_dsl=None, strategy_spec=None, errors=[], warnings=[])
    assert r.valid is True


def test_valid_property_false_when_errors_present():
    r = AIQuantStrategyGenerationResult(
        quant_dsl=None, strategy_spec=None, errors=["something failed"], warnings=[]
    )
    assert r.valid is False


# ---------------------------------------------------------------------------
# AIQuantStrategyGenerationResult — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_to_dict_has_quant_dsl_key():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert "quant_dsl" in d


def test_to_dict_has_strategy_spec_key():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert "strategy_spec" in d


def test_to_dict_has_errors_key():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert "errors" in d


def test_to_dict_has_warnings_key():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert "warnings" in d


def test_to_dict_quant_dsl_none_when_parse_fails():
    result = _make_service(_MALFORMED_JSON).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert d["quant_dsl"] is None


def test_to_dict_strategy_spec_none_when_invalid():
    result = _make_service(json.dumps(_INVALID_NAME_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    assert d["strategy_spec"] is None


def test_from_dict_reconstructs_quant_dsl():
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    reconstructed = AIQuantStrategyGenerationResult.from_dict(d)
    assert reconstructed.quant_dsl is not None
    assert reconstructed.quant_dsl.name == "momentum-252-v1"


def test_from_dict_strategy_spec_is_none():
    # StrategySpec has no from_dict; from_dict always sets strategy_spec=None
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    d = result.to_dict()
    reconstructed = AIQuantStrategyGenerationResult.from_dict(d)
    assert reconstructed.strategy_spec is None


def test_from_dict_preserves_errors():
    d = {"quant_dsl": None, "strategy_spec": None, "errors": ["err1", "err2"], "warnings": []}
    r = AIQuantStrategyGenerationResult.from_dict(d)
    assert r.errors == ["err1", "err2"]


def test_from_dict_preserves_warnings():
    d = {"quant_dsl": None, "strategy_spec": None, "errors": [], "warnings": ["w1"]}
    r = AIQuantStrategyGenerationResult.from_dict(d)
    assert r.warnings == ["w1"]


def test_from_dict_quant_dsl_none_when_absent():
    d = {"quant_dsl": None, "strategy_spec": None, "errors": [], "warnings": []}
    r = AIQuantStrategyGenerationResult.from_dict(d)
    assert r.quant_dsl is None


# ---------------------------------------------------------------------------
# Adapter injection and default creation
# ---------------------------------------------------------------------------


def test_default_adapter_created_when_not_supplied():
    task_service = LLMTaskService(provider=_FixedProvider(json.dumps(_MOMENTUM_DSL)))
    service = AIQuantStrategyGenerationService(task_service=task_service)
    assert service._adapter is not None
    assert isinstance(service._adapter, QuantDSLToStrategySpecAdapter)


def test_injected_adapter_is_called():
    mock_adapter = MagicMock(spec=QuantDSLToStrategySpecAdapter)
    mock_adapter.to_strategy_spec.return_value = MagicMock()

    service = _make_service(json.dumps(_MOMENTUM_DSL), adapter=mock_adapter)
    service.generate_quant_strategy(_make_input())

    mock_adapter.to_strategy_spec.assert_called_once()


def test_injected_adapter_receives_quant_dsl():
    captured: list = []

    class _SpyAdapter(QuantDSLToStrategySpecAdapter):
        def to_strategy_spec(self, dsl):
            captured.append(dsl)
            return super().to_strategy_spec(dsl)

    service = _make_service(json.dumps(_MOMENTUM_DSL), adapter=_SpyAdapter())
    service.generate_quant_strategy(_make_input())

    assert len(captured) == 1
    assert captured[0].name == "momentum-252-v1"


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_same_input_same_result_twice():
    service = _make_service(json.dumps(_MOMENTUM_DSL))
    inp = _make_input()
    r1 = service.generate_quant_strategy(inp)
    r2 = service.generate_quant_strategy(inp)
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors
    assert r1.quant_dsl.name == r2.quant_dsl.name


def test_no_network_call_needed():
    # Provider is a local _FixedProvider — no real network call is possible.
    # This test just asserts the service can complete without raising
    # any network-related exception.
    result = _make_service(json.dumps(_MOMENTUM_DSL)).generate_quant_strategy(_make_input())
    assert result.valid
