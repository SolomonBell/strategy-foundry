"""Tests for ResearchPipelineRun — Phase 13F.

No network calls.  No LLM providers.  No file I/O.

Coverage:
  - create(): id, created_at, input, result, status, errors, warnings, metadata.
  - Status derivation: "success" / "failed".
  - valid property.
  - Mutable default isolation.
  - to_dict(): all fields, ISO datetime, nested serialization.
  - from_dict(): all fields, datetime reconstruction, nested deserialization.
  - StrategySpec is restored from from_dict when present in serialized data.
  - Full to_dict/from_dict round-trip.
  - Two create() calls produce distinct ids.
  - created_at is timezone-aware UTC.
  - metadata handling: None default, preservation, copy-on-create.
  - Package-level imports from src.research_pipeline.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from src.core.models import StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_BASE_RC: dict = {
    "id": "run-test-cand-001",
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
    hypothesis_id="run-test-hyp-001",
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


def _valid_result(
    warnings: list[str] | None = None,
) -> ResearchPipelineResult:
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
        errors=list(errors) if errors is not None else ["something failed"],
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
# ResearchPipelineRun: mutable default isolation
# ---------------------------------------------------------------------------


def test_errors_default_not_shared() -> None:
    r1 = ResearchPipelineRun(
        id="a", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r2 = ResearchPipelineRun(
        id="b", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r1.errors.append("oops")
    assert r2.errors == []


def test_warnings_default_not_shared() -> None:
    r1 = ResearchPipelineRun(
        id="a", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r2 = ResearchPipelineRun(
        id="b", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r1.warnings.append("note")
    assert r2.warnings == []


def test_metadata_default_not_shared() -> None:
    r1 = ResearchPipelineRun(
        id="a", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r2 = ResearchPipelineRun(
        id="b", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    r1.metadata["key"] = "val"
    assert r2.metadata == {}


# ---------------------------------------------------------------------------
# ResearchPipelineRun: valid property
# ---------------------------------------------------------------------------


def test_valid_true_when_no_errors() -> None:
    run = ResearchPipelineRun(
        id="x", created_at=datetime.now(timezone.utc),
        input=_input(), result=_valid_result(), status="success",
    )
    assert run.valid is True


def test_valid_false_when_errors_present() -> None:
    run = ResearchPipelineRun(
        id="x", created_at=datetime.now(timezone.utc),
        input=_input(), result=_failed_result(), status="failed",
        errors=["something went wrong"],
    )
    assert run.valid is False


# ---------------------------------------------------------------------------
# ResearchPipelineRun.create(): id, created_at, basic fields
# ---------------------------------------------------------------------------


def test_create_sets_nonempty_id() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.id != ""


def test_create_sets_created_at() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert isinstance(run.created_at, datetime)


def test_create_created_at_is_utc() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.created_at.tzinfo is not None
    assert run.created_at.utcoffset().total_seconds() == 0


def test_create_preserves_input() -> None:
    inp = _input(hypothesis="test hyp")
    run = ResearchPipelineRun.create(input=inp, result=_valid_result())
    assert run.input.hypothesis == "test hyp"


def test_create_preserves_result() -> None:
    result = _valid_result()
    run = ResearchPipelineRun.create(input=_input(), result=result)
    assert run.result is result


# ---------------------------------------------------------------------------
# ResearchPipelineRun.create(): status derivation
# ---------------------------------------------------------------------------


def test_create_status_success_when_result_valid() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.status == "success"


def test_create_status_failed_when_result_invalid() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_failed_result())
    assert run.status == "failed"


def test_create_valid_true_when_result_valid() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.valid is True


def test_create_valid_false_when_result_invalid() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_failed_result())
    assert run.valid is False


# ---------------------------------------------------------------------------
# ResearchPipelineRun.create(): errors and warnings
# ---------------------------------------------------------------------------


def test_create_copies_errors_from_result() -> None:
    result = _failed_result(errors=["err1", "err2"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    assert run.errors == ["err1", "err2"]


def test_create_copies_warnings_from_result() -> None:
    result = _valid_result(warnings=["w1", "w2"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    assert run.warnings == ["w1", "w2"]


def test_create_errors_not_same_list_as_result() -> None:
    result = _failed_result(errors=["err"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    run.errors.append("extra")
    assert result.errors == ["err"]


def test_create_warnings_not_same_list_as_result() -> None:
    result = _valid_result(warnings=["w"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    run.warnings.append("extra")
    assert result.warnings == ["w"]


# ---------------------------------------------------------------------------
# ResearchPipelineRun.create(): metadata
# ---------------------------------------------------------------------------


def test_create_default_metadata_is_empty() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.metadata == {}


def test_create_preserves_metadata() -> None:
    run = ResearchPipelineRun.create(
        input=_input(), result=_valid_result(), metadata={"tag": "v1"}
    )
    assert run.metadata["tag"] == "v1"


def test_create_metadata_is_copy_not_alias() -> None:
    original = {"tag": "v1"}
    run = ResearchPipelineRun.create(
        input=_input(), result=_valid_result(), metadata=original
    )
    original["tag"] = "mutated"
    assert run.metadata["tag"] == "v1"


# ---------------------------------------------------------------------------
# ResearchPipelineRun.create(): uniqueness
# ---------------------------------------------------------------------------


def test_two_creates_produce_distinct_ids() -> None:
    r1 = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    r2 = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert r1.id != r2.id


# ---------------------------------------------------------------------------
# to_dict: field presence
# ---------------------------------------------------------------------------


def test_to_dict_has_id() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert "id" in run.to_dict()


def test_to_dict_id_matches() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.to_dict()["id"] == run.id


def test_to_dict_has_created_at_as_string() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert isinstance(run.to_dict()["created_at"], str)


def test_to_dict_created_at_is_iso_format() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    parsed = datetime.fromisoformat(run.to_dict()["created_at"])
    assert parsed is not None


def test_to_dict_has_input() -> None:
    inp = _input(hypothesis="specific hyp")
    run = ResearchPipelineRun.create(input=inp, result=_valid_result())
    assert run.to_dict()["input"]["hypothesis"] == "specific hyp"


def test_to_dict_has_result() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    d = run.to_dict()
    assert "result" in d
    assert isinstance(d["result"], dict)


def test_to_dict_has_status() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    assert run.to_dict()["status"] == "success"


def test_to_dict_has_errors() -> None:
    result = _failed_result(errors=["e1"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    assert run.to_dict()["errors"] == ["e1"]


def test_to_dict_has_warnings() -> None:
    result = _valid_result(warnings=["w1"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    assert run.to_dict()["warnings"] == ["w1"]


def test_to_dict_has_metadata() -> None:
    run = ResearchPipelineRun.create(
        input=_input(), result=_valid_result(), metadata={"env": "test"}
    )
    assert run.to_dict()["metadata"] == {"env": "test"}


# ---------------------------------------------------------------------------
# from_dict
# ---------------------------------------------------------------------------


def test_from_dict_restores_id() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.id == run.id


def test_from_dict_restores_created_at() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.created_at == run.created_at


def test_from_dict_restores_input_hypothesis() -> None:
    inp = _input(hypothesis="round-trip hyp")
    run = ResearchPipelineRun.create(input=inp, result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.input.hypothesis == "round-trip hyp"


def test_from_dict_restores_input_universe() -> None:
    inp = _input(universe=["QQQ", "IWM"])
    run = ResearchPipelineRun.create(input=inp, result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.input.universe == ["QQQ", "IWM"]


def test_from_dict_restores_result_hypothesis() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.hypothesis is not None
    assert restored.result.hypothesis.hypothesis == _HYP_OUTPUT.hypothesis


def test_from_dict_restores_result_candidate_name() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.research_candidate is not None
    assert restored.result.research_candidate.name == _CANDIDATE.name


def test_from_dict_strategy_spec_is_restored() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.result.strategy_spec is not None
    assert restored.result.strategy_spec.id == _SPEC.id


def test_from_dict_restores_status() -> None:
    run = ResearchPipelineRun.create(input=_input(), result=_valid_result())
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.status == "success"


def test_from_dict_restores_errors() -> None:
    result = _failed_result(errors=["err1", "err2"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.errors == ["err1", "err2"]


def test_from_dict_restores_warnings() -> None:
    result = _valid_result(warnings=["w1", "w2"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.warnings == ["w1", "w2"]


def test_from_dict_restores_metadata() -> None:
    run = ResearchPipelineRun.create(
        input=_input(), result=_valid_result(), metadata={"k": "v"}
    )
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.metadata == {"k": "v"}


def test_from_dict_failed_run_round_trip() -> None:
    result = _failed_result(errors=["stage 1 failed"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.status == "failed"
    assert restored.errors == ["stage 1 failed"]
    assert restored.valid is False


def test_full_valid_round_trip() -> None:
    inp = _input(hypothesis="full round-trip test", universe=["SPY"])
    result = _valid_result(warnings=["minor warning"])
    run = ResearchPipelineRun.create(
        input=inp, result=result, metadata={"version": "1"}
    )
    restored = ResearchPipelineRun.from_dict(run.to_dict())
    assert restored.id == run.id
    assert restored.status == "success"
    assert restored.input.hypothesis == "full round-trip test"
    assert restored.warnings == ["minor warning"]
    assert restored.metadata == {"version": "1"}
    assert restored.valid is True


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_run() -> None:
    from src.research_pipeline import ResearchPipelineRun as R
    assert R is ResearchPipelineRun
