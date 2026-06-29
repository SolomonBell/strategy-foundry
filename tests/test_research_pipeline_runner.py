"""Tests for ResearchPipelineRunner — Phase 13G.

All tests use duck-typed fake services and stores — no network calls,
no file I/O, no real LLM providers.

Coverage:
  - Successful pipeline result produces a successful run.
  - Failed pipeline result produces a failed run.
  - Metadata is preserved in the run.
  - Warnings are preserved in the run.
  - Errors are preserved in the run.
  - store.save() is called exactly once per runner.run() call.
  - service.generate_strategy() is called exactly once per runner.run() call.
  - Returned run is the run that was saved (same id).
  - Store errors propagate without swallowing.
  - Injected service and store are honoured.
  - Deterministic behavior with fixed fakes.
  - Package-level imports from src.research_pipeline.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.core.models import StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_runner import ResearchPipelineRunner
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_BASE_RC: dict = {
    "id": "runner-test-cand-001",
    "name": "momentum-252-v1",
    "description": "12-month price momentum strategy",
    "status": "draft",
    "tags": [],
    "notes": [],
    "hypothesis": {
        "title": "Price Momentum",
        "statement": "High past-12-month return securities continue to outperform",
        "rationale": "Jegadeesh and Titman (1993)",
        "expected_edge": "Systematic momentum premium",
        "risks": [],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single 12-month momentum factor",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "top-20-equal-weight",
        "description": "Top 20 assets, equal weight",
        "selection_method": "top_n",
        "selection_value": 20,
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 20,
            "max_position_pct": 0.10,
            "min_position_pct": 0.02,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "monthly",
    },
    "risk_model": {
        "name": "basic-risk",
        "description": "20% max drawdown",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-close",
        "description": "Daily market close",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
}

_CANDIDATE = ResearchCandidate.from_dict(_BASE_RC)

_HYP_OUTPUT = HypothesisPromptOutput(
    hypothesis="Securities with high past returns continue to outperform.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=["Crowding risk"],
)

_SPEC = StrategySpec(
    hypothesis_id="runner-test-hyp-001",
    name="momentum-252-v1",
    description="12-month price momentum strategy",
    universe=["SPY"],
    in_sample_start=date(2010, 1, 1),
    in_sample_end=date(2020, 12, 31),
    out_of_sample_start=date(2021, 1, 1),
    out_of_sample_end=date(2023, 12, 31),
    entry_rules="buy when momentum_252 > 0",
    exit_rules="sell when momentum_252 < 0",
    position_sizing="equal-weight",
    max_position_pct=0.10,
    rebalance_frequency="daily",
)


def _valid_result(warnings: list[str] | None = None) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=_CANDIDATE,
        strategy_spec=_SPEC,
        errors=[],
        warnings=list(warnings) if warnings is not None else [],
    )


def _failed_result(
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=list(errors) if errors is not None else ["pipeline failed"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _input(**overrides) -> StrategyGenerationInput:
    defaults = {
        "hypothesis": "Momentum persists over 252-day lookback windows.",
        "universe": ["SPY"],
        "constraints": {},
    }
    defaults.update(overrides)
    return StrategyGenerationInput(**defaults)


# ---------------------------------------------------------------------------
# Fake services (duck-typed — no network, no file I/O)
# ---------------------------------------------------------------------------


class _FixedPipelineService:
    """Returns a canned ResearchPipelineResult without calling any LLM."""

    def __init__(self, result: ResearchPipelineResult | None = None) -> None:
        self._result = result or _valid_result()
        self.call_count = 0
        self.received_input: StrategyGenerationInput | None = None

    def generate_strategy(
        self, input: StrategyGenerationInput
    ) -> ResearchPipelineResult:
        self.call_count += 1
        self.received_input = input
        return self._result


class _CapturingStore:
    """Records every save() call without touching the filesystem."""

    def __init__(self, *, raises: bool = False) -> None:
        self._raises = raises
        self.saved_runs: list[ResearchPipelineRun] = []

    def save(self, run: ResearchPipelineRun) -> None:
        if self._raises:
            raise OSError("disk full")
        self.saved_runs.append(run)

    @property
    def save_count(self) -> int:
        return len(self.saved_runs)

    @property
    def last_saved(self) -> ResearchPipelineRun | None:
        return self.saved_runs[-1] if self.saved_runs else None


def _make_runner(
    service: _FixedPipelineService | None = None,
    store: _CapturingStore | None = None,
) -> ResearchPipelineRunner:
    return ResearchPipelineRunner(
        service=service or _FixedPipelineService(),
        store=store or _CapturingStore(),
    )


# ---------------------------------------------------------------------------
# Successful pipeline result
# ---------------------------------------------------------------------------


def test_successful_result_returns_run() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert isinstance(run, ResearchPipelineRun)


def test_successful_result_run_is_valid() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert run.valid is True


def test_successful_result_status_is_success() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert run.status == "success"


def test_successful_result_has_no_errors() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert run.errors == []


def test_successful_result_has_result_set() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert run.result is not None


# ---------------------------------------------------------------------------
# Failed pipeline result
# ---------------------------------------------------------------------------


def test_failed_result_returns_run() -> None:
    svc = _FixedPipelineService(result=_failed_result())
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert isinstance(run, ResearchPipelineRun)


def test_failed_result_run_is_invalid() -> None:
    svc = _FixedPipelineService(result=_failed_result())
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert run.valid is False


def test_failed_result_status_is_failed() -> None:
    svc = _FixedPipelineService(result=_failed_result())
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert run.status == "failed"


def test_failed_result_does_not_raise() -> None:
    svc = _FixedPipelineService(result=_failed_result())
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert run is not None


# ---------------------------------------------------------------------------
# Errors preserved
# ---------------------------------------------------------------------------


def test_errors_from_result_preserved() -> None:
    svc = _FixedPipelineService(result=_failed_result(errors=["err1", "err2"]))
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert run.errors == ["err1", "err2"]


def test_empty_errors_on_success() -> None:
    runner = _make_runner()
    run = runner.run(_input())
    assert run.errors == []


# ---------------------------------------------------------------------------
# Warnings preserved
# ---------------------------------------------------------------------------


def test_warnings_from_successful_result_preserved() -> None:
    svc = _FixedPipelineService(result=_valid_result(warnings=["w1", "w2"]))
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert run.warnings == ["w1", "w2"]


def test_warnings_from_failed_result_preserved() -> None:
    svc = _FixedPipelineService(
        result=_failed_result(errors=["e"], warnings=["corpus empty"])
    )
    runner = _make_runner(service=svc)
    run = runner.run(_input())
    assert "corpus empty" in run.warnings


# ---------------------------------------------------------------------------
# Metadata preserved
# ---------------------------------------------------------------------------


def test_metadata_none_produces_empty_dict() -> None:
    runner = _make_runner()
    run = runner.run(_input(), metadata=None)
    assert run.metadata == {}


def test_metadata_preserved() -> None:
    runner = _make_runner()
    run = runner.run(_input(), metadata={"env": "test", "version": "1"})
    assert run.metadata == {"env": "test", "version": "1"}


def test_metadata_not_aliased_to_original() -> None:
    original = {"key": "value"}
    runner = _make_runner()
    run = runner.run(_input(), metadata=original)
    original["key"] = "mutated"
    assert run.metadata["key"] == "value"


# ---------------------------------------------------------------------------
# Service called exactly once
# ---------------------------------------------------------------------------


def test_service_called_exactly_once() -> None:
    svc = _FixedPipelineService()
    runner = _make_runner(service=svc)
    runner.run(_input())
    assert svc.call_count == 1


def test_service_receives_correct_input() -> None:
    svc = _FixedPipelineService()
    runner = _make_runner(service=svc)
    inp = _input(hypothesis="specific hypothesis")
    runner.run(inp)
    assert svc.received_input.hypothesis == "specific hypothesis"


def test_service_receives_correct_universe() -> None:
    svc = _FixedPipelineService()
    runner = _make_runner(service=svc)
    runner.run(_input(universe=["QQQ", "IWM"]))
    assert svc.received_input.universe == ["QQQ", "IWM"]


# ---------------------------------------------------------------------------
# Store called exactly once
# ---------------------------------------------------------------------------


def test_store_save_called_exactly_once() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    runner.run(_input())
    assert store.save_count == 1


def test_store_receives_the_run() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    run = runner.run(_input())
    assert store.last_saved is not None
    assert store.last_saved.id == run.id


# ---------------------------------------------------------------------------
# Returned run is the run that was saved
# ---------------------------------------------------------------------------


def test_returned_run_id_matches_saved_run_id() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    run = runner.run(_input())
    assert run.id == store.last_saved.id


def test_returned_run_status_matches_saved_run_status() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    run = runner.run(_input())
    assert run.status == store.last_saved.status


# ---------------------------------------------------------------------------
# Store errors propagate
# ---------------------------------------------------------------------------


def test_store_error_propagates() -> None:
    store = _CapturingStore(raises=True)
    runner = _make_runner(store=store)
    with pytest.raises(OSError, match="disk full"):
        runner.run(_input())


def test_store_error_does_not_swallow() -> None:
    store = _CapturingStore(raises=True)
    runner = _make_runner(store=store)
    try:
        runner.run(_input())
        assert False, "expected OSError"
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Injected service and store are honoured
# ---------------------------------------------------------------------------


def test_injected_service_is_used() -> None:
    svc = _FixedPipelineService(result=_valid_result())
    runner = _make_runner(service=svc)
    runner.run(_input())
    assert svc.call_count == 1


def test_injected_store_is_used() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    runner.run(_input())
    assert store.save_count == 1


# ---------------------------------------------------------------------------
# Deterministic behavior
# ---------------------------------------------------------------------------


def test_two_runs_with_same_input_produce_distinct_run_ids() -> None:
    runner = _make_runner()
    run1 = runner.run(_input())
    run2 = runner.run(_input())
    assert run1.id != run2.id


def test_two_runs_both_saved() -> None:
    store = _CapturingStore()
    runner = _make_runner(store=store)
    runner.run(_input())
    runner.run(_input())
    assert store.save_count == 2


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_runner() -> None:
    from src.research_pipeline import ResearchPipelineRunner as R
    assert R is ResearchPipelineRunner
