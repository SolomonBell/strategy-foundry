"""Tests for ResearchPipelineStore — Phase 13F.

All tests use pytest's tmp_path fixture for isolated, temporary directories.
No network calls.  No LLM providers.

Coverage:
  - save(): file created, path returned, filename is {id}.json.
  - load(): round-trip restore of all fields.
  - load() missing run: raises FileNotFoundError with clear message.
  - exists(): True after save, False before save.
  - list_runs(): empty dir, single run, multiple runs, ordering by created_at.
  - Store creates root directory if absent.
  - Save overwrites an existing run with the same id.
  - Saved file contains valid JSON.
  - StrategySpec serialization follows existing project pattern (always None after load).
  - Errors, warnings, and metadata are preserved through save/load.
  - Package-level imports from src.research_pipeline.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.core.models import StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.research_pipeline.research_pipeline_store import ResearchPipelineStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_BASE_RC: dict = {
    "id": "store-test-cand-001",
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
    hypothesis_id="store-test-hyp-001",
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


def _make_run(
    *,
    result: ResearchPipelineResult | None = None,
    metadata: dict | None = None,
    created_at: datetime | None = None,
) -> ResearchPipelineRun:
    run = ResearchPipelineRun.create(
        input=_input(),
        result=result if result is not None else _valid_result(),
        metadata=metadata,
    )
    if created_at is not None:
        object.__setattr__(run, "created_at", created_at)
    return run


# ---------------------------------------------------------------------------
# ResearchPipelineStore: directory creation
# ---------------------------------------------------------------------------


def test_store_creates_root_dir_if_missing(tmp_path: Path) -> None:
    store_dir = tmp_path / "new_subdir" / "store"
    ResearchPipelineStore(store_dir)
    assert store_dir.exists()


def test_store_accepts_existing_directory(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    assert store is not None


def test_store_accepts_string_path(tmp_path: Path) -> None:
    store = ResearchPipelineStore(str(tmp_path))
    assert store is not None


# ---------------------------------------------------------------------------
# ResearchPipelineStore.save()
# ---------------------------------------------------------------------------


def test_save_returns_path(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    result = store.save(run)
    assert isinstance(result, Path)


def test_save_creates_file(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    path = store.save(run)
    assert path.exists()


def test_save_filename_is_run_id_dot_json(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    path = store.save(run)
    assert path.name == f"{run.id}.json"


def test_save_file_contains_valid_json(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    path = store.save(run)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)


def test_save_overwrites_existing_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(metadata={"v": "1"})
    store.save(run)
    run.metadata["v"] = "2"
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.metadata["v"] == "2"


# ---------------------------------------------------------------------------
# ResearchPipelineStore.load()
# ---------------------------------------------------------------------------


def test_load_restores_id(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.id == run.id


def test_load_restores_status_success(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.status == "success"


def test_load_restores_status_failed(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_failed_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.status == "failed"


def test_load_restores_errors(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_failed_result(errors=["err1", "err2"]))
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.errors == ["err1", "err2"]


def test_load_restores_warnings(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result(warnings=["w1", "w2"]))
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.warnings == ["w1", "w2"]


def test_load_restores_metadata(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(metadata={"env": "ci", "version": "2"})
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.metadata == {"env": "ci", "version": "2"}


def test_load_restores_input_hypothesis(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = ResearchPipelineRun.create(
        input=_input(hypothesis="stored hypothesis"),
        result=_valid_result(),
    )
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.input.hypothesis == "stored hypothesis"


def test_load_restores_input_universe(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = ResearchPipelineRun.create(
        input=_input(universe=["QQQ", "IWM"]),
        result=_valid_result(),
    )
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.input.universe == ["QQQ", "IWM"]


def test_load_restores_hypothesis_text(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.result.hypothesis is not None
    assert loaded.result.hypothesis.hypothesis == _HYP_OUTPUT.hypothesis


def test_load_restores_candidate_name(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.result.research_candidate is not None
    assert loaded.result.research_candidate.name == _CANDIDATE.name


def test_load_strategy_spec_is_restored(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.result.strategy_spec is not None
    assert loaded.result.strategy_spec.id == _SPEC.id


def test_load_created_at_preserved(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.created_at == run.created_at


def test_load_valid_true_for_success_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_valid_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.valid is True


def test_load_valid_false_for_failed_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run(result=_failed_result())
    store.save(run)
    loaded = store.load(run.id)
    assert loaded.valid is False


# ---------------------------------------------------------------------------
# ResearchPipelineStore.load(): missing run
# ---------------------------------------------------------------------------


def test_load_missing_raises_file_not_found(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load("nonexistent-run-id")


def test_load_missing_error_mentions_run_id(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    with pytest.raises(FileNotFoundError, match="ghost-run-id"):
        store.load("ghost-run-id")


# ---------------------------------------------------------------------------
# ResearchPipelineStore.exists()
# ---------------------------------------------------------------------------


def test_exists_true_after_save(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    store.save(run)
    assert store.exists(run.id) is True


def test_exists_false_before_save(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    assert store.exists("no-such-run") is False


def test_exists_false_for_different_id(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    store.save(run)
    assert store.exists("different-id") is False


# ---------------------------------------------------------------------------
# ResearchPipelineStore.list_runs()
# ---------------------------------------------------------------------------


def test_list_runs_empty_directory(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    assert store.list_runs() == []


def test_list_runs_single_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run = _make_run()
    store.save(run)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0].id == run.id


def test_list_runs_count_matches_saved(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    for _ in range(3):
        store.save(_make_run())
    assert len(store.list_runs()) == 3


def test_list_runs_ordered_oldest_first(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 3, tzinfo=timezone.utc)
    t3 = datetime(2026, 1, 2, tzinfo=timezone.utc)

    run_a = _make_run(created_at=t1)
    run_b = _make_run(created_at=t2)
    run_c = _make_run(created_at=t3)

    store.save(run_b)
    store.save(run_c)
    store.save(run_a)

    runs = store.list_runs()
    assert runs[0].created_at == t1
    assert runs[1].created_at == t3
    assert runs[2].created_at == t2


def test_list_runs_contains_saved_ids(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    run1 = _make_run()
    run2 = _make_run()
    store.save(run1)
    store.save(run2)
    ids = {r.id for r in store.list_runs()}
    assert run1.id in ids
    assert run2.id in ids


def test_list_runs_ignores_non_matching_json(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    (tmp_path / "unrelated.json").write_text('{"not": "a run"}', encoding="utf-8")
    run = _make_run()
    store.save(run)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0].id == run.id


def test_list_runs_ignores_corrupt_json(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    (tmp_path / "corrupt.json").write_text("not json {{{", encoding="utf-8")
    run = _make_run()
    store.save(run)
    runs = store.list_runs()
    assert len(runs) == 1


# ---------------------------------------------------------------------------
# Full round-trip
# ---------------------------------------------------------------------------


def test_round_trip_valid_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    inp = _input(hypothesis="round-trip valid run", universe=["SPY"])
    result = _valid_result(warnings=["minor"])
    run = ResearchPipelineRun.create(input=inp, result=result, metadata={"x": "1"})
    store.save(run)
    loaded = store.load(run.id)

    assert loaded.id == run.id
    assert loaded.status == "success"
    assert loaded.input.hypothesis == "round-trip valid run"
    assert loaded.warnings == ["minor"]
    assert loaded.metadata == {"x": "1"}
    assert loaded.result.research_candidate.name == _CANDIDATE.name
    assert loaded.valid is True


def test_round_trip_failed_run(tmp_path: Path) -> None:
    store = ResearchPipelineStore(tmp_path)
    result = _failed_result(errors=["stage 1 failed"], warnings=["corpus empty"])
    run = ResearchPipelineRun.create(input=_input(), result=result)
    store.save(run)
    loaded = store.load(run.id)

    assert loaded.status == "failed"
    assert loaded.errors == ["stage 1 failed"]
    assert loaded.warnings == ["corpus empty"]
    assert loaded.result.hypothesis is None
    assert loaded.result.research_candidate is None
    assert loaded.valid is False


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_store() -> None:
    from src.research_pipeline import ResearchPipelineStore as S
    assert S is ResearchPipelineStore
