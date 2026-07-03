"""Phase 24D — Knowledge-Guided Mutation in Optimization Loop (TDD).

Tests written before implementation.

Sections:
  A. No-knowledge path — generic mutation behavior unchanged
  B. Knowledge-guided path — entries trigger guided mutation
  C. Fallback — unrecognised tags fall back to generic mutation
  D. Iteration metadata — knowledge fields on ResearchOptimizationIteration
  E. Serialization — to_dict / from_dict with and without knowledge fields
  F. Determinism
  G. Loop-level correctness
  H. Regression — existing optimization tests unaffected
"""

from __future__ import annotations

import uuid
from typing import Any

from src.alpha.model import AlphaFactorType
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.knowledge_guided_mutation import KnowledgeGuidedMutationService
from src.research_pipeline.research_candidate_mutation_service import (
    ResearchCandidateMutationResult,
    ResearchCandidateMutationService,
)
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_optimization_loop import (
    ResearchOptimizationIteration,
    ResearchOptimizationLoop,
    ResearchOptimizationLoopResult,
)
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _candidate_dict(lookback: int = 252, factor_type: str = "momentum") -> dict:
    return {
        "id": str(uuid.uuid4()),
        "name": "opt-knowledge-test",
        "description": "Test candidate for Phase 24D.",
        "status": "draft",
        "tags": [],
        "notes": [],
        "hypothesis": {
            "title": "Momentum test",
            "statement": "Momentum predicts returns.",
            "rationale": "Academic evidence.",
            "expected_edge": "Momentum premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "alpha",
            "description": "single factor",
            "factors": [
                {
                    "name": f"{factor_type}-{lookback}",
                    "factor_type": factor_type,
                    "lookback": lookback,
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
            "name": "pm",
            "description": "test",
            "selection_method": "top_n",
            "selection_value": 5.0,
            "weighting_method": "equal_weight",
            "constraints": {
                "max_positions": 5,
                "max_position_pct": 0.20,
                "min_position_pct": 0.05,
                "allow_cash": False,
                "long_only": True,
            },
            "rebalance_frequency": "monthly",
            "universe": ["SPY"],
        },
        "risk_model": {
            "name": "rm",
            "description": "test",
            "constraints": [
                {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
            ],
            "allow_margin": False,
            "allow_shorting": False,
        },
        "execution_model": {
            "name": "em",
            "description": "test",
            "style": "market_close",
            "frequency": "daily",
            "cost": {"model": "fixed_bps", "value": 5.0},
            "allow_partial_fills": True,
            "minimum_holding_days": 1,
        },
        "universe_model": None,
    }


def _make_candidate(lookback: int = 252) -> ResearchCandidate:
    return ResearchCandidate.from_dict(_candidate_dict(lookback=lookback))


def _make_execution_result(
    candidate: ResearchCandidate,
    sharpe: float = 0.8,
    trades: float = 5.0,
    valid: bool = True,
) -> ResearchExecutionResult:
    inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
    pipeline_result = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=candidate,
        strategy_spec=None,
        errors=[] if valid else ["simulated failure"],
    )
    run = ResearchPipelineRun.create(input=inp, result=pipeline_result)
    if valid:
        bt = BacktestExecutionResult(
            engine_name="simulated",
            strategy_name="test",
            status=BacktestStatus.COMPLETED,
            metrics={"sharpe_ratio": sharpe, "total_trades": trades},
        )
    else:
        bt = BacktestExecutionResult(
            engine_name="simulated",
            strategy_name="test",
            status=BacktestStatus.FAILED,
            metrics={},
        )
    return ResearchExecutionResult(
        pipeline_run=run,
        execution_result=bt,
        score_result=None,
        analysis_report=None,
        errors=[] if valid else ["simulated failure"],
    )


def _make_knowledge_entry(tags: list[str], confidence: float = 0.8) -> object:
    from datetime import datetime, timezone

    from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry

    return ResearchKnowledgeEntry(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        source="test",
        title="Test finding",
        summary="Volatility regime matters.",
        hypothesis="test",
        supporting_evidence={},
        confidence=confidence,
        tags=list(tags),
    )


class _FakeExecutionService:
    """Always returns a valid execution result with configurable Sharpe."""

    def __init__(self, sharpe: float = 0.8, trades: float = 5.0) -> None:
        self._sharpe = sharpe
        self._trades = trades
        self.calls: list[ResearchCandidate] = []

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchExecutionResult:
        self.calls.append(candidate)
        return _make_execution_result(candidate, sharpe=self._sharpe, trades=self._trades)


class _ObservingMutationService:
    """Wraps the real mutation service and records each call."""

    def __init__(self, inner: ResearchCandidateMutationService) -> None:
        self._inner = inner
        self.calls: list[tuple[ResearchCandidate, ResearchExecutionResult]] = []

    def mutate(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> ResearchCandidateMutationResult:
        self.calls.append((candidate, execution_result))
        return self._inner.mutate(candidate, execution_result)


def _factor_types(candidate: ResearchCandidate) -> set[AlphaFactorType]:
    return {f.factor_type for f in candidate.alpha_model.factors}


# ===========================================================================
# Section A: No-knowledge path
# ===========================================================================


class TestNoKnowledgePath:
    def _make_loop(self, observing_service: _ObservingMutationService) -> ResearchOptimizationLoop:
        return ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=observing_service,
            max_iterations=2,
        )

    def test_no_knowledge_uses_generic_mutation(self):
        """Without knowledge entries, generic mutation service is called."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        loop = self._make_loop(obs)
        candidate = _make_candidate(lookback=200)
        loop.run(candidate)
        assert len(obs.calls) == 1  # one mutation for 2 iterations (last doesn't mutate)

    def test_no_knowledge_service_configured_uses_generic(self):
        """No knowledge_mutation_service argument → generic service used."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=obs,
            max_iterations=2,
            knowledge_mutation_service=None,
            knowledge_entries=None,
        )
        candidate = _make_candidate(lookback=200)
        loop.run(candidate)
        assert len(obs.calls) == 1

    def test_empty_knowledge_list_uses_generic(self):
        """Empty knowledge_entries list → generic service used."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=obs,
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[],
        )
        candidate = _make_candidate(lookback=200)
        loop.run(candidate)
        assert len(obs.calls) == 1


# ===========================================================================
# Section B: Knowledge-guided path
# ===========================================================================


class TestKnowledgeGuidedPath:
    def test_high_volatility_entry_adds_hvol(self):
        """With high_volatility entry, mutated candidate gains HISTORICAL_VOLATILITY."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=252)
        result = loop.run(candidate)

        assert result.valid
        assert len(result.iterations) == 2
        # Second iteration's candidate (produced by mutation) should have HVOL
        second_iter_candidate = result.iterations[1].candidate
        assert AlphaFactorType.HISTORICAL_VOLATILITY in _factor_types(second_iter_candidate)

    def test_knowledge_guided_candidate_differs_from_original(self):
        """The mutated candidate is structurally different from the initial candidate."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate()
        result = loop.run(candidate)

        first_iter_candidate = result.iterations[0].candidate
        second_iter_candidate = result.iterations[1].candidate
        assert first_iter_candidate.id != second_iter_candidate.id
        assert len(first_iter_candidate.alpha_model.factors) < len(
            second_iter_candidate.alpha_model.factors
        )

    def test_generic_mutation_not_called_when_knowledge_fires(self):
        """When knowledge mutation succeeds, the generic service is NOT called."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=obs,
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=252)
        loop.run(candidate)
        # Generic mutation service should NOT have been called
        assert len(obs.calls) == 0

    def test_negative_cagr_entry_adds_rsi(self):
        entry = _make_knowledge_entry(["negative_cagr"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=252)
        result = loop.run(candidate)

        second_iter_candidate = result.iterations[1].candidate
        assert AlphaFactorType.RSI in _factor_types(second_iter_candidate)


# ===========================================================================
# Section C: Fallback behavior
# ===========================================================================


class TestFallbackBehavior:
    def test_unrecognised_tags_fall_back_to_generic(self):
        """Knowledge entries with no matching rules → loop uses generic mutation."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        entry = _make_knowledge_entry(["unknown_tag_xyz"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=obs,
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=200)
        result = loop.run(candidate)

        # Generic service was called as fallback
        assert len(obs.calls) == 1
        assert result.valid

    def test_fallback_loop_still_completes(self):
        """Even with an unrecognised-tag fallback, the loop runs to completion."""
        entry = _make_knowledge_entry(["unknown_tag_xyz"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=3,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=126)  # can step up/down
        result = loop.run(candidate)
        assert len(result.iterations) == 3

    def test_positive_only_tags_fall_back_to_generic(self):
        """positive_rsi / positive_hvol are informational; falls back to generic."""
        base = ResearchCandidateMutationService()
        obs = _ObservingMutationService(base)
        entry = _make_knowledge_entry(["positive_rsi", "positive_hvol"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=obs,
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        candidate = _make_candidate(lookback=200)
        loop.run(candidate)
        assert len(obs.calls) == 1


# ===========================================================================
# Section D: Iteration metadata
# ===========================================================================


class TestIterationMetadata:
    def test_knowledge_ids_recorded_on_iteration(self):
        """knowledge_entry_ids_used is set to the entry IDs on the mutated iteration."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        first_iter = result.iterations[0]
        assert entry.id in first_iter.knowledge_entry_ids_used

    def test_knowledge_count_recorded_on_iteration(self):
        """knowledge_entry_count_used equals the number of entries supplied."""
        entry1 = _make_knowledge_entry(["high_volatility"])
        entry2 = _make_knowledge_entry(["negative_cagr"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry1, entry2],
        )
        result = loop.run(_make_candidate())
        first_iter = result.iterations[0]
        assert first_iter.knowledge_entry_count_used == 2

    def test_no_knowledge_iteration_has_zero_count(self):
        """Without knowledge entries, knowledge_entry_count_used = 0."""
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
        )
        result = loop.run(_make_candidate(lookback=200))
        for it in result.iterations:
            assert it.knowledge_entry_count_used == 0

    def test_no_knowledge_iteration_has_empty_ids(self):
        """Without knowledge entries, knowledge_entry_ids_used = []."""
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
        )
        result = loop.run(_make_candidate(lookback=200))
        for it in result.iterations:
            assert it.knowledge_entry_ids_used == []

    def test_last_iteration_has_no_mutation(self):
        """Last iteration always records mutation_result=None regardless of knowledge."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        last_iter = result.iterations[-1]
        assert last_iter.mutation_result is None

    def test_fallback_iteration_has_zero_knowledge_count(self):
        """When fallback to generic is used, knowledge_entry_count_used = 0."""
        entry = _make_knowledge_entry(["unknown_tag_xyz"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate(lookback=200))
        first_iter = result.iterations[0]
        assert first_iter.knowledge_entry_count_used == 0
        assert first_iter.knowledge_entry_ids_used == []


# ===========================================================================
# Section E: Serialization
# ===========================================================================


class TestSerialization:
    def _make_iteration(
        self,
        k_ids: list[str] | None = None,
        k_count: int = 0,
    ) -> ResearchOptimizationIteration:
        candidate = _make_candidate()
        er = _make_execution_result(candidate)
        return ResearchOptimizationIteration(
            iteration_number=0,
            candidate=candidate,
            execution_result=er,
            mutation_result=None,
            knowledge_entry_ids_used=k_ids if k_ids is not None else [],
            knowledge_entry_count_used=k_count,
        )

    def test_to_dict_includes_knowledge_fields(self):
        ids = [str(uuid.uuid4())]
        it = self._make_iteration(k_ids=ids, k_count=1)
        d = it.to_dict()
        assert "knowledge_entry_ids_used" in d
        assert "knowledge_entry_count_used" in d
        assert d["knowledge_entry_ids_used"] == ids
        assert d["knowledge_entry_count_used"] == 1

    def test_from_dict_round_trip_with_knowledge_fields(self):
        ids = [str(uuid.uuid4()), str(uuid.uuid4())]
        it = self._make_iteration(k_ids=ids, k_count=2)
        restored = ResearchOptimizationIteration.from_dict(it.to_dict())
        assert restored.knowledge_entry_ids_used == ids
        assert restored.knowledge_entry_count_used == 2

    def test_from_dict_old_json_no_knowledge_fields(self):
        """Old JSON without knowledge fields deserializes with safe defaults."""
        candidate = _make_candidate()
        er = _make_execution_result(candidate)
        it = ResearchOptimizationIteration(
            iteration_number=0,
            candidate=candidate,
            execution_result=er,
            mutation_result=None,
        )
        d = it.to_dict()
        # Simulate old JSON by removing knowledge fields
        d.pop("knowledge_entry_ids_used", None)
        d.pop("knowledge_entry_count_used", None)

        restored = ResearchOptimizationIteration.from_dict(d)
        assert restored.knowledge_entry_ids_used == []
        assert restored.knowledge_entry_count_used == 0

    def test_empty_knowledge_fields_round_trip(self):
        it = self._make_iteration(k_ids=[], k_count=0)
        restored = ResearchOptimizationIteration.from_dict(it.to_dict())
        assert restored.knowledge_entry_ids_used == []
        assert restored.knowledge_entry_count_used == 0


# ===========================================================================
# Section F: Determinism
# ===========================================================================


class TestDeterminism:
    def test_same_entries_same_mutation_result(self):
        """Two runs with the same candidate and entries produce the same mutation."""
        entry = _make_knowledge_entry(["high_volatility"])

        def _run():
            loop = ResearchOptimizationLoop(
                execution_service=_FakeExecutionService(),
                mutation_service=ResearchCandidateMutationService(),
                max_iterations=2,
                knowledge_mutation_service=KnowledgeGuidedMutationService(),
                knowledge_entries=[entry],
            )
            result = loop.run(_make_candidate())
            second = result.iterations[1].candidate
            return _factor_types(second)

        r1 = _run()
        r2 = _run()
        assert r1 == r2

    def test_same_entries_same_metadata(self):
        """knowledge_entry_ids_used is consistent across runs."""
        entry = _make_knowledge_entry(["high_volatility"])

        def _run():
            loop = ResearchOptimizationLoop(
                execution_service=_FakeExecutionService(),
                mutation_service=ResearchCandidateMutationService(),
                max_iterations=2,
                knowledge_mutation_service=KnowledgeGuidedMutationService(),
                knowledge_entries=[entry],
            )
            return loop.run(_make_candidate()).iterations[0].knowledge_entry_ids_used

        assert _run() == _run()


# ===========================================================================
# Section G: Loop-level correctness
# ===========================================================================


class TestLoopCorrectness:
    def test_loop_result_valid_with_knowledge(self):
        """Loop completes successfully when knowledge-guided mutation fires."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=3,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        assert result.valid
        assert len(result.iterations) == 3

    def test_best_candidate_set_with_knowledge(self):
        """best_candidate is set after a knowledge-guided optimization run."""
        entry = _make_knowledge_entry(["negative_cagr"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(sharpe=1.2),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        assert result.best_candidate is not None
        assert result.best_execution_result is not None

    def test_loop_result_is_optimization_loop_result_type(self):
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        assert isinstance(result, ResearchOptimizationLoopResult)

    def test_three_iterations_two_mutations(self):
        """3-iteration loop with knowledge fires mutation twice (last is never mutated)."""
        entry = _make_knowledge_entry(["high_volatility"])
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=3,
            knowledge_mutation_service=KnowledgeGuidedMutationService(),
            knowledge_entries=[entry],
        )
        result = loop.run(_make_candidate())
        mutations = [it.mutation_result for it in result.iterations]
        assert mutations[-1] is None
        assert all(m is not None for m in mutations[:-1])


# ===========================================================================
# Section H: Regression
# ===========================================================================


class TestRegression:
    def test_basic_loop_without_knowledge_unchanged(self):
        """Basic 3-iteration loop without knowledge behaves as before."""
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=3,
        )
        candidate = _make_candidate(lookback=100)
        result = loop.run(candidate)
        assert result.valid
        assert len(result.iterations) == 3
        assert result.best_candidate is not None

    def test_early_stop_on_execution_failure_unchanged(self):
        """Execution failure still stops the loop early."""

        class _FailOnSecondCall:
            def __init__(self) -> None:
                self._calls = 0

            def execute_candidate(self, candidate, metadata=None):
                self._calls += 1
                if self._calls > 1:
                    return _make_execution_result(candidate, valid=False)
                return _make_execution_result(candidate, valid=True)

        loop = ResearchOptimizationLoop(
            execution_service=_FailOnSecondCall(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=3,
        )
        candidate = _make_candidate(lookback=100)
        result = loop.run(candidate)
        assert len(result.iterations) == 2
        assert len(result.errors) > 0

    def test_existing_iteration_fields_still_present(self):
        """Existing ResearchOptimizationIteration fields are all still present."""
        loop = ResearchOptimizationLoop(
            execution_service=_FakeExecutionService(),
            mutation_service=ResearchCandidateMutationService(),
            max_iterations=2,
        )
        result = loop.run(_make_candidate(lookback=200))
        it = result.iterations[0]
        assert hasattr(it, "iteration_number")
        assert hasattr(it, "candidate")
        assert hasattr(it, "execution_result")
        assert hasattr(it, "mutation_result")
        assert hasattr(it, "walk_forward_result")
        # New fields also present
        assert hasattr(it, "knowledge_entry_ids_used")
        assert hasattr(it, "knowledge_entry_count_used")
