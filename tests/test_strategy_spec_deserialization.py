"""Tests for StrategySpec.from_dict() and downstream deserialization — Phase 14D.

TDD: these tests are written before the implementation.
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_spec(*, signals: list[SignalDefinition] | None = None) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-deser-001",
        name="deser-test-strategy-v1",
        description="StrategySpec for from_dict round-trip tests.",
        universe=["SPY", "QQQ"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Buy on golden cross signal.",
        exit_rules="Sell on death cross signal.",
        position_sizing="Equal-weight; max 50% per asset.",
        max_position_pct=0.5,
        benchmark="QQQ",
        stop_loss_pct=-0.08,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=signals if signals is not None else [
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        notes="Deserialization test note.",
    )


def _make_minimal_spec() -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-minimal-001",
        name="minimal-spec",
        description="Minimal spec with no optional fields.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 4),
        out_of_sample_end=date(2023, 12, 29),
        entry_rules="Buy when signal fires.",
        exit_rules="Sell when signal clears.",
        position_sizing="100% SPY.",
        max_position_pct=1.0,
    )


_BASE_RC: dict = {
    "id": "deser-cand-001",
    "name": "momentum-252-deser",
    "description": "Deserialization test candidate",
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


def _valid_pipeline_result(spec: StrategySpec) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=_CANDIDATE,
        strategy_spec=spec,
        errors=[],
        warnings=[],
    )


def _failed_pipeline_result() -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=["stage 1 failed"],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — round-trip: scalar fields
# ---------------------------------------------------------------------------


def test_from_dict_returns_strategy_spec():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert isinstance(restored, StrategySpec)


def test_from_dict_preserves_id():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.id == spec.id


def test_from_dict_preserves_hypothesis_id():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.hypothesis_id == spec.hypothesis_id


def test_from_dict_preserves_name():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.name == spec.name


def test_from_dict_preserves_description():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.description == spec.description


def test_from_dict_preserves_universe():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.universe == spec.universe


def test_from_dict_preserves_entry_rules():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.entry_rules == spec.entry_rules


def test_from_dict_preserves_exit_rules():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.exit_rules == spec.exit_rules


def test_from_dict_preserves_position_sizing():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.position_sizing == spec.position_sizing


def test_from_dict_preserves_max_position_pct():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.max_position_pct == spec.max_position_pct


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — round-trip: date fields
# ---------------------------------------------------------------------------


def test_from_dict_preserves_in_sample_start():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.in_sample_start == spec.in_sample_start


def test_from_dict_preserves_in_sample_end():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.in_sample_end == spec.in_sample_end


def test_from_dict_preserves_out_of_sample_start():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.out_of_sample_start == spec.out_of_sample_start


def test_from_dict_preserves_out_of_sample_end():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.out_of_sample_end == spec.out_of_sample_end


def test_from_dict_dates_are_date_objects():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert isinstance(restored.in_sample_start, date)
    assert isinstance(restored.in_sample_end, date)
    assert isinstance(restored.out_of_sample_start, date)
    assert isinstance(restored.out_of_sample_end, date)


def test_from_dict_preserves_created_at():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert isinstance(restored.created_at, datetime)
    assert restored.created_at == spec.created_at


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — round-trip: optional config fields
# ---------------------------------------------------------------------------


def test_from_dict_preserves_benchmark():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.benchmark == spec.benchmark


def test_from_dict_preserves_stop_loss_pct():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.stop_loss_pct == spec.stop_loss_pct


def test_from_dict_preserves_data_frequency():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.data_frequency == spec.data_frequency


def test_from_dict_preserves_rebalance_frequency():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.rebalance_frequency == spec.rebalance_frequency


def test_from_dict_preserves_notes():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.notes == spec.notes


def test_from_dict_preserves_version():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.version == spec.version


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — round-trip: signals
# ---------------------------------------------------------------------------


def test_from_dict_preserves_signal_count():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert len(restored.signals) == len(spec.signals)


def test_from_dict_preserves_signal_names():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert [s.name for s in restored.signals] == [s.name for s in spec.signals]


def test_from_dict_preserves_signal_descriptions():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert [s.description for s in restored.signals] == [
        s.description for s in spec.signals
    ]


def test_from_dict_preserves_signal_lookbacks():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert [s.lookback for s in restored.signals] == [s.lookback for s in spec.signals]


def test_from_dict_signals_are_signal_definition_instances():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    for sig in restored.signals:
        assert isinstance(sig, SignalDefinition)


def test_from_dict_multiple_signals_round_trip():
    spec = _make_spec(signals=[
        SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
        SignalDefinition(name="macd_12", description="12-26-9 MACD", lookback=26),
        SignalDefinition(name="vol_20", description="20-day volatility", lookback=20),
    ])
    restored = StrategySpec.from_dict(spec.to_dict())
    assert len(restored.signals) == 3
    assert restored.signals[1].name == "macd_12"
    assert restored.signals[2].lookback == 20


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — minimal (no optional fields)
# ---------------------------------------------------------------------------


def test_from_dict_minimal_spec_round_trip():
    spec = _make_minimal_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.name == spec.name
    assert restored.stop_loss_pct is None
    assert restored.signals == []


def test_from_dict_minimal_spec_no_signals():
    spec = _make_minimal_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.signals == []


def test_from_dict_minimal_spec_no_stop_loss():
    spec = _make_minimal_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.stop_loss_pct is None


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — to_dict() equality
# ---------------------------------------------------------------------------


def test_from_dict_to_dict_equality():
    spec = _make_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.to_dict() == spec.to_dict()


def test_from_dict_minimal_to_dict_equality():
    spec = _make_minimal_spec()
    restored = StrategySpec.from_dict(spec.to_dict())
    assert restored.to_dict() == spec.to_dict()


# ---------------------------------------------------------------------------
# StrategySpec.from_dict() — invalid / missing required fields
# ---------------------------------------------------------------------------


def test_from_dict_missing_name_raises():
    spec = _make_spec()
    d = spec.to_dict()
    del d["name"]
    with pytest.raises(KeyError):
        StrategySpec.from_dict(d)


def test_from_dict_missing_hypothesis_id_raises():
    spec = _make_spec()
    d = spec.to_dict()
    del d["hypothesis_id"]
    with pytest.raises(KeyError):
        StrategySpec.from_dict(d)


def test_from_dict_missing_universe_raises():
    spec = _make_spec()
    d = spec.to_dict()
    del d["universe"]
    with pytest.raises(KeyError):
        StrategySpec.from_dict(d)


def test_from_dict_missing_in_sample_start_raises():
    spec = _make_spec()
    d = spec.to_dict()
    del d["in_sample_start"]
    with pytest.raises(KeyError):
        StrategySpec.from_dict(d)


def test_from_dict_invalid_date_format_raises():
    spec = _make_spec()
    d = spec.to_dict()
    d["in_sample_start"] = "not-a-date"
    with pytest.raises(ValueError):
        StrategySpec.from_dict(d)


def test_from_dict_invalid_max_position_pct_raises():
    spec = _make_spec()
    d = spec.to_dict()
    d["max_position_pct"] = 0.0  # must be > 0
    with pytest.raises(ValueError):
        StrategySpec.from_dict(d)


def test_from_dict_missing_entry_rules_raises():
    spec = _make_spec()
    d = spec.to_dict()
    del d["entry_rules"]
    with pytest.raises(KeyError):
        StrategySpec.from_dict(d)


# ---------------------------------------------------------------------------
# ResearchPipelineResult.from_dict() restores strategy_spec
# ---------------------------------------------------------------------------


def test_pipeline_result_from_dict_restores_strategy_spec():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert restored.strategy_spec is not None


def test_pipeline_result_from_dict_strategy_spec_name_matches():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert restored.strategy_spec.name == spec.name


def test_pipeline_result_from_dict_strategy_spec_id_matches():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert restored.strategy_spec.id == spec.id


def test_pipeline_result_from_dict_strategy_spec_to_dict_equal():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert restored.strategy_spec.to_dict() == spec.to_dict()


def test_pipeline_result_from_dict_strategy_spec_is_strategy_spec():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert isinstance(restored.strategy_spec, StrategySpec)


def test_pipeline_result_from_dict_null_strategy_spec_stays_none():
    result = _failed_pipeline_result()
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert restored.strategy_spec is None


def test_pipeline_result_from_dict_restores_signals():
    spec = _make_spec()
    result = _valid_pipeline_result(spec)
    restored = ResearchPipelineResult.from_dict(result.to_dict())
    assert len(restored.strategy_spec.signals) == len(spec.signals)


# ---------------------------------------------------------------------------
# ResearchPipelineRun save/load restores result.strategy_spec
# ---------------------------------------------------------------------------


def _make_run(spec: StrategySpec) -> ResearchPipelineRun:
    return ResearchPipelineRun.create(
        input=StrategyGenerationInput(
            hypothesis="Momentum persists over 252-day lookback windows.",
            universe=["SPY"],
            constraints={},
        ),
        result=_valid_pipeline_result(spec),
    )


def test_pipeline_run_from_dict_restores_strategy_spec():
    spec = _make_spec()
    run = _make_run(spec)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec is not None


def test_pipeline_run_from_dict_strategy_spec_id_matches():
    spec = _make_spec()
    run = _make_run(spec)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec.id == spec.id


def test_pipeline_run_from_dict_strategy_spec_name_matches():
    spec = _make_spec()
    run = _make_run(spec)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec.name == spec.name


def test_pipeline_run_from_dict_strategy_spec_to_dict_equal():
    spec = _make_spec()
    run = _make_run(spec)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec.to_dict() == spec.to_dict()


def test_pipeline_run_from_dict_strategy_spec_signals_preserved():
    spec = _make_spec()
    run = _make_run(spec)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert len(restored.result.strategy_spec.signals) == len(spec.signals)


def test_pipeline_run_failed_result_strategy_spec_stays_none():
    run = ResearchPipelineRun.create(
        input=StrategyGenerationInput(hypothesis="test", universe=["SPY"]),
        result=_failed_pipeline_result(),
    )
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec is None
