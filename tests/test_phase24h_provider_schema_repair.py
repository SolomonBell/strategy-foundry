"""Phase 24H — provider response schema repair for research_candidate_generation.

Tests that:
  A. _repair_universe_type_in_raw_data() unit tests (pure function).
  B. LLMTaskService.generate_research_candidate integration (provider-level).
  C. AIResearchCandidateGenerationService end-to-end (warning propagation).
"""

from __future__ import annotations

import copy
import json

import pytest

from src.llm.contracts import StrategyGenerationInput
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService, _repair_universe_type_in_raw_data


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

# Minimal valid universe_model dict (with universe_type present).
_VALID_UM: dict = {
    "name": "spy-universe",
    "description": "Single-symbol universe: SPY.",
    "universe_type": "single_symbol",
    "symbols": ["SPY"],
    "benchmark": "SPY",
    "selection_rules": {},
    "tags": [],
}

# Base research-candidate JSON from the mock provider (includes universe_model).
_BASE_RC: dict = {
    "id": "test-rc-001",
    "name": "test-momentum-v1",
    "description": "Test candidate for Phase 24H.",
    "status": "draft",
    "tags": ["test"],
    "notes": ["Phase 24H test."],
    "hypothesis": {
        "title": "Momentum Test",
        "statement": "Momentum persists.",
        "rationale": "Academic evidence.",
        "expected_edge": "Trend persistence.",
        "risks": [],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single momentum factor.",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
                "parameters": {},
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "equal-weight",
        "description": "Equal weight.",
        "selection_method": "top_n",
        "selection_value": 1,
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 1,
            "max_position_pct": 1.0,
            "min_position_pct": 0.01,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "monthly",
        "universe": ["SPY"],
    },
    "risk_model": {
        "name": "conservative-risk",
        "description": "No margin, no shorting.",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-market-close",
        "description": "Daily execution at market close.",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
    "universe_model": {
        "name": "spy-universe",
        "description": "Single-symbol universe: SPY.",
        "universe_type": "single_symbol",
        "symbols": ["SPY"],
        "benchmark": "SPY",
        "selection_rules": {},
        "tags": [],
    },
}


def _rc_without_universe_type(universe_name: str = "spy-universe", symbols: list | None = None) -> dict:
    """Return a deep copy of _BASE_RC with universe_type removed from universe_model."""
    rc = copy.deepcopy(_BASE_RC)
    rc["universe_model"]["name"] = universe_name
    if symbols is not None:
        rc["universe_model"]["symbols"] = symbols
        rc["universe_model"]["benchmark"] = symbols[0] if symbols else None
    del rc["universe_model"]["universe_type"]
    return rc


class _FixedProvider(LLMProvider):
    """Returns a fixed JSON content regardless of the request."""

    def __init__(self, payload: dict) -> None:
        self._content = json.dumps(payload)

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed-test")


def _make_inp(universe: list[str] | None = None) -> StrategyGenerationInput:
    return StrategyGenerationInput(
        hypothesis="test hypothesis",
        universe=universe or ["SPY"],
    )


# ---------------------------------------------------------------------------
# Section A: _repair_universe_type_in_raw_data unit tests
# ---------------------------------------------------------------------------


class TestRepairUniverseTypeInRawData:
    def test_no_repair_when_universe_type_present(self):
        data = {"universe_model": copy.deepcopy(_VALID_UM)}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY"])
        assert warnings == []
        assert data["universe_model"]["universe_type"] == "single_symbol"

    def test_no_repair_when_universe_model_absent(self):
        data: dict = {}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY"])
        assert warnings == []

    def test_no_repair_when_universe_model_not_dict(self):
        data = {"universe_model": "single_symbol"}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY"])
        assert warnings == []

    def test_no_repair_when_universe_is_empty(self):
        data = {"universe_model": {"name": "spy-universe", "symbols": ["SPY"]}}
        warnings = _repair_universe_type_in_raw_data(data, [])
        assert warnings == []
        assert "universe_type" not in data["universe_model"]

    def test_repair_single_symbol_universe_infers_single_symbol(self):
        data = {"universe_model": {"name": "unknown-universe", "symbols": ["SPY"]}}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY"])
        assert data["universe_model"]["universe_type"] == "single_symbol"
        assert len(warnings) == 1

    def test_repair_multi_symbol_universe_infers_etf_basket(self):
        syms = ["SPY", "QQQ", "TLT", "GLD"]
        data = {"universe_model": {"name": "unknown-basket", "symbols": syms}}
        warnings = _repair_universe_type_in_raw_data(data, syms)
        assert data["universe_model"]["universe_type"] == "etf_basket"
        assert len(warnings) == 1

    def test_repair_via_catalog_lookup_etf_basket(self):
        syms = ["SPY", "QQQ", "TLT", "GLD"]
        data = {"universe_model": {"name": "risk_on_off", "symbols": syms}}
        warnings = _repair_universe_type_in_raw_data(data, syms)
        assert data["universe_model"]["universe_type"] == "etf_basket"
        assert len(warnings) == 1
        assert "risk_on_off" in warnings[0]

    def test_repair_via_catalog_lookup_sector_etf(self):
        syms = ["XLK", "XLF", "XLE"]
        data = {"universe_model": {"name": "sector_rotation", "symbols": syms}}
        warnings = _repair_universe_type_in_raw_data(data, syms)
        assert data["universe_model"]["universe_type"] == "sector_etf"
        assert "sector_rotation" in warnings[0]

    def test_catalog_lookup_takes_precedence_over_symbol_count(self):
        # "core_us_equity" has etf_basket type with 4 symbols.
        # Even if we only pass 1 symbol in universe, the catalog name wins.
        data = {"universe_model": {"name": "core_us_equity", "symbols": ["SPY", "QQQ", "IWM", "DIA"]}}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY"])  # 1 symbol in universe arg
        assert data["universe_model"]["universe_type"] == "etf_basket"
        assert "core_us_equity" in warnings[0]

    def test_warning_contains_repaired_text(self):
        data = {"universe_model": {"name": "risk_on_off", "symbols": ["SPY", "QQQ", "TLT", "GLD"]}}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY", "QQQ", "TLT", "GLD"])
        assert any("repaired missing universe_type" in w for w in warnings)

    def test_data_dict_is_mutated_in_place(self):
        um_inner = {"name": "spy-universe", "symbols": ["SPY"]}
        data = {"universe_model": um_inner}
        _repair_universe_type_in_raw_data(data, ["SPY"])
        assert "universe_type" in um_inner  # same object mutated

    def test_non_inferable_missing_field_symbols_not_repaired(self):
        # Missing 'symbols' is not our responsibility — left for from_dict() to reject.
        data = {"universe_model": {"name": "spy-universe"}}
        _repair_universe_type_in_raw_data(data, ["SPY"])
        # We repaired universe_type but did NOT add symbols.
        assert "symbols" not in data["universe_model"]

    def test_non_inferable_missing_name_uses_symbol_count_fallback(self):
        data = {"universe_model": {"symbols": ["SPY", "QQQ"]}}
        warnings = _repair_universe_type_in_raw_data(data, ["SPY", "QQQ"])
        assert data["universe_model"]["universe_type"] == "etf_basket"
        assert len(warnings) == 1


# ---------------------------------------------------------------------------
# Section B: LLMTaskService.generate_research_candidate integration
# ---------------------------------------------------------------------------


class TestTaskServiceRepair:
    def _svc(self, payload: dict) -> LLMTaskService:
        return LLMTaskService(provider=_FixedProvider(payload))

    def test_missing_universe_type_repaired_single_symbol(self):
        payload = _rc_without_universe_type("spy-universe", ["SPY"])
        candidate = self._svc(payload).generate_research_candidate(_make_inp(["SPY"]))
        assert candidate.universe_model is not None
        assert candidate.universe_model.universe_type == "single_symbol"

    def test_missing_universe_type_repaired_multi_symbol_via_catalog(self):
        payload = _rc_without_universe_type("risk_on_off", ["SPY", "QQQ", "TLT", "GLD"])
        candidate = self._svc(payload).generate_research_candidate(
            _make_inp(["SPY", "QQQ", "TLT", "GLD"])
        )
        assert candidate.universe_model is not None
        assert candidate.universe_model.universe_type == "etf_basket"

    def test_warning_collected_when_universe_type_repaired(self):
        payload = _rc_without_universe_type("risk_on_off", ["SPY", "QQQ", "TLT", "GLD"])
        collected: list[str] = []
        self._svc(payload).generate_research_candidate(
            _make_inp(["SPY", "QQQ", "TLT", "GLD"]),
            warnings=collected,
        )
        assert len(collected) == 1
        assert "repaired missing universe_type" in collected[0]

    def test_no_warning_when_universe_type_already_present(self):
        payload = copy.deepcopy(_BASE_RC)  # has universe_type
        collected: list[str] = []
        self._svc(payload).generate_research_candidate(
            _make_inp(["SPY"]),
            warnings=collected,
        )
        assert collected == []

    def test_missing_symbols_still_raises_value_error(self):
        payload = copy.deepcopy(_BASE_RC)
        del payload["universe_model"]["symbols"]
        del payload["universe_model"]["universe_type"]
        with pytest.raises(ValueError, match="research_candidate_generation"):
            self._svc(payload).generate_research_candidate(_make_inp(["SPY"]))

    def test_backwards_compat_no_warnings_arg_does_not_raise(self):
        payload = _rc_without_universe_type("spy-universe", ["SPY"])
        # No warnings= kwarg — must not raise.
        candidate = self._svc(payload).generate_research_candidate(_make_inp(["SPY"]))
        assert candidate is not None

    def test_missing_non_inferable_field_still_fails(self):
        # Remove 'name' from the candidate (top-level required field).
        payload = copy.deepcopy(_BASE_RC)
        del payload["name"]
        with pytest.raises(ValueError, match="research_candidate_generation"):
            self._svc(payload).generate_research_candidate(_make_inp(["SPY"]))

    def test_valid_response_returned_unchanged(self):
        # Full valid payload → no repair, candidate fields intact.
        payload = copy.deepcopy(_BASE_RC)
        candidate = self._svc(payload).generate_research_candidate(_make_inp(["SPY"]))
        assert candidate.universe_model is not None
        assert candidate.universe_model.universe_type == "single_symbol"
        assert candidate.universe_model.symbols == ["SPY"]


# ---------------------------------------------------------------------------
# Section C: AIResearchCandidateGenerationService end-to-end
# ---------------------------------------------------------------------------


class TestAIServiceRepairWarningPropagation:
    def _make_service_with_payload(self, payload: dict):
        from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService

        svc = LLMTaskService(provider=_FixedProvider(payload))
        return AIResearchCandidateGenerationService(task_service=svc)

    def test_pre_parse_repair_warning_appears_in_result_warnings(self):
        payload = _rc_without_universe_type("risk_on_off", ["SPY", "QQQ", "TLT", "GLD"])
        svc = self._make_service_with_payload(payload)
        result = svc.generate_research_candidate(_make_inp(["SPY", "QQQ", "TLT", "GLD"]))
        repair_warnings = [w for w in result.warnings if "repaired missing universe_type" in w]
        assert len(repair_warnings) == 1

    def test_valid_candidate_produces_no_repair_warnings(self):
        payload = copy.deepcopy(_BASE_RC)
        svc = self._make_service_with_payload(payload)
        result = svc.generate_research_candidate(_make_inp(["SPY"]))
        repair_warnings = [w for w in result.warnings if "repaired missing universe_type" in w]
        assert repair_warnings == []

    def test_non_inferable_missing_field_still_produces_error_result(self):
        payload = copy.deepcopy(_BASE_RC)
        del payload["universe_model"]["symbols"]
        del payload["universe_model"]["universe_type"]
        svc = self._make_service_with_payload(payload)
        result = svc.generate_research_candidate(_make_inp(["SPY"]))
        assert not result.valid
        assert any("missing required fields" in e for e in result.errors)

    def test_repaired_candidate_passes_validation(self):
        # A candidate missing only universe_type should parse and validate OK.
        payload = _rc_without_universe_type("spy-universe", ["SPY"])
        svc = self._make_service_with_payload(payload)
        result = svc.generate_research_candidate(_make_inp(["SPY"]))
        # candidate should be set (parsed successfully)
        assert result.candidate is not None
        assert result.candidate.universe_model is not None
        assert result.candidate.universe_model.universe_type == "single_symbol"
