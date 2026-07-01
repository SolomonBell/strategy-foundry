"""Tests for ResearchCampaignRunner and ResearchCampaignResult.

Sections:
    A. ResearchCampaignResult — construction, properties, serialization
    B. ResearchCampaignRunner unit tests — fakes, no I/O
    C. Integration — mock provider, 1–2 real iterations
    D. Ranking correctness
    E. Knowledge integration
    F. Serialization round-trips
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.research_pipeline.research_campaign_runner import (
    ResearchCampaignResult,
    ResearchCampaignRunner,
)


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_fake_pipeline_run(hypothesis: str = "test hypothesis"):
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

    inp = StrategyGenerationInput(hypothesis=hypothesis, universe=["SPY"])
    result = ResearchPipelineResult(
        hypothesis=None, research_candidate=None, strategy_spec=None
    )
    return ResearchPipelineRun.create(input=inp, result=result)


def _make_execution_result(
    valid: bool = True,
    sharpe: float = 0.85,
    drawdown: float = 18.0,
    net_profit: float = 35.0,
    score: float = 60.0,
    passed: bool = True,
    hypothesis: str = "test hypothesis",
):
    """Build a minimal ResearchExecutionResult for ranking/unit tests."""
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.scoring.score_engine import ScoringResult

    pipeline_run = _make_fake_pipeline_run(hypothesis)

    if not valid:
        return ResearchExecutionResult(
            pipeline_run=pipeline_run,
            execution_result=None,
            score_result=None,
            analysis_report=None,
            errors=["fake error"],
        )

    bt = BacktestExecutionResult(
        engine_name="simulated",
        strategy_name="test-strategy",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": drawdown,
            "net_profit_pct": net_profit,
            "cagr_pct": net_profit / 5.0,
            "total_trades": 10.0,
        },
    )
    sr = ScoringResult(
        score=score,
        passed=passed,
        metric_scores={},
        failure_reasons=[] if passed else ["below threshold"],
        warnings=[],
        strategy_return_pct=net_profit,
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt,
        score_result=sr,
        analysis_report=None,
        errors=[],
    )


class _FakeDemoRunner:
    """Returns a pre-programmed sequence of ResearchExecutionResults."""

    def __init__(self, results: list):
        self._results = list(results)
        self._index = 0
        self.calls: list = []

    def run(self, hypothesis: str, universe: list, metadata=None):
        self.calls.append((hypothesis, universe, metadata))
        if self._index < len(self._results):
            result = self._results[self._index]
            self._index += 1
            return result
        # If exhausted, return a generic valid result
        return _make_execution_result()


class _FakeKnowledgeStore:
    """Records save() calls."""

    def __init__(self):
        self.saved: list = []

    def save(self, entry):
        self.saved.append(entry)
        return Path("/fake") / f"{entry.id}.json"


# ---------------------------------------------------------------------------
# Section A: ResearchCampaignResult
# ---------------------------------------------------------------------------


class TestResearchCampaignResult:
    def test_construction_with_defaults(self):
        result = ResearchCampaignResult(
            campaign_id="c-001",
            created_at=datetime.now(timezone.utc),
            prompt="test",
            total_iterations=3,
            completed_iterations=2,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=None,
            average_sharpe=None,
            errors=[],
            warnings=[],
        )
        assert result.campaign_id == "c-001"
        assert result.total_iterations == 3
        assert result.completed_iterations == 2
        assert result.failed_iterations == 1

    def test_valid_when_completed_iterations_positive(self):
        result = ResearchCampaignResult(
            campaign_id="x",
            created_at=datetime.now(timezone.utc),
            prompt="p",
            total_iterations=3,
            completed_iterations=2,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=None,
            average_sharpe=None,
            errors=[],
            warnings=[],
        )
        assert result.valid is True

    def test_invalid_when_no_completed_iterations(self):
        result = ResearchCampaignResult(
            campaign_id="x",
            created_at=datetime.now(timezone.utc),
            prompt="p",
            total_iterations=2,
            completed_iterations=0,
            failed_iterations=2,
            best_result=None,
            top_results=[],
            average_score=None,
            average_sharpe=None,
            errors=["all failed"],
            warnings=[],
        )
        assert result.valid is False

    def test_to_dict_contains_required_keys(self):
        result = ResearchCampaignResult(
            campaign_id="c-001",
            created_at=datetime.now(timezone.utc),
            prompt="test prompt",
            total_iterations=5,
            completed_iterations=4,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=62.5,
            average_sharpe=0.88,
            errors=["one error"],
            warnings=["one warning"],
        )
        d = result.to_dict()
        for key in (
            "campaign_id", "created_at", "prompt", "total_iterations",
            "completed_iterations", "failed_iterations", "best_result",
            "top_results", "average_score", "average_sharpe", "errors", "warnings",
        ):
            assert key in d, f"Missing key: {key}"

    def test_to_dict_average_score(self):
        result = ResearchCampaignResult(
            campaign_id="x",
            created_at=datetime.now(timezone.utc),
            prompt="p",
            total_iterations=1,
            completed_iterations=1,
            failed_iterations=0,
            best_result=None,
            top_results=[],
            average_score=72.3,
            average_sharpe=None,
            errors=[],
            warnings=[],
        )
        d = result.to_dict()
        assert d["average_score"] == 72.3

    def test_to_dict_none_fields_serialized(self):
        result = ResearchCampaignResult(
            campaign_id="x",
            created_at=datetime.now(timezone.utc),
            prompt="p",
            total_iterations=1,
            completed_iterations=0,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=None,
            average_sharpe=None,
            errors=["fail"],
            warnings=[],
        )
        d = result.to_dict()
        assert d["best_result"] is None
        assert d["average_score"] is None
        assert d["average_sharpe"] is None


# ---------------------------------------------------------------------------
# Section B: ResearchCampaignRunner unit tests
# ---------------------------------------------------------------------------


class TestResearchCampaignRunnerUnit:
    def test_run_campaign_calls_demo_runner_n_times(self):
        results = [_make_execution_result()] * 3
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        campaign.run_campaign("test prompt", iterations=3)
        assert len(fake_runner.calls) == 3

    def test_run_campaign_returns_campaign_result(self):
        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test prompt", iterations=1)
        assert isinstance(result, ResearchCampaignResult)

    def test_run_campaign_total_iterations_matches_requested(self):
        results = [_make_execution_result()] * 4
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=4)
        assert result.total_iterations == 4

    def test_run_campaign_counts_completed_iterations(self):
        results = [
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
            _make_execution_result(valid=False),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=3)
        assert result.completed_iterations == 2

    def test_run_campaign_counts_failed_iterations(self):
        results = [
            _make_execution_result(valid=True),
            _make_execution_result(valid=False),
            _make_execution_result(valid=False),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=3)
        assert result.failed_iterations == 2

    def test_run_campaign_failure_does_not_stop_campaign(self):
        results = [
            _make_execution_result(valid=False),
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=3)
        assert len(fake_runner.calls) == 3
        assert result.completed_iterations == 2

    def test_run_campaign_with_all_failures_is_invalid(self):
        results = [_make_execution_result(valid=False)] * 2
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.valid is False

    def test_run_campaign_passes_prompt_to_runner(self):
        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, universe=["SPY"])
        campaign.run_campaign("momentum predicts returns", iterations=1)
        # Each iteration receives an angle-expanded prompt that includes the original.
        assert "momentum predicts returns" in fake_runner.calls[0][0]

    def test_run_campaign_passes_universe_to_runner(self):
        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, universe=["QQQ", "IWM"])
        campaign.run_campaign("test", iterations=1)
        assert fake_runner.calls[0][1] == ["QQQ", "IWM"]

    def test_run_campaign_stores_prompt_on_result(self):
        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("find momentum strategies", iterations=1)
        assert result.prompt == "find momentum strategies"

    def test_run_campaign_best_result_is_set(self):
        results = [_make_execution_result(score=50.0), _make_execution_result(score=80.0)]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is not None

    def test_run_campaign_best_result_none_when_all_fail(self):
        results = [_make_execution_result(valid=False)] * 2
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is None

    def test_run_campaign_computes_average_score(self):
        results = [
            _make_execution_result(score=60.0),
            _make_execution_result(score=80.0),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.average_score is not None
        assert abs(result.average_score - 70.0) < 0.01

    def test_run_campaign_average_score_none_when_all_fail(self):
        results = [_make_execution_result(valid=False)] * 2
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.average_score is None

    def test_run_campaign_computes_average_sharpe(self):
        results = [
            _make_execution_result(sharpe=0.5),
            _make_execution_result(sharpe=1.5),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.average_sharpe is not None
        assert abs(result.average_sharpe - 1.0) < 0.01

    def test_run_campaign_accumulates_warnings(self):
        r1 = _make_execution_result()
        r1.warnings.append("warning from iteration 1")
        r2 = _make_execution_result()
        r2.warnings.append("warning from iteration 2")

        fake_runner = _FakeDemoRunner([r1, r2])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert len(result.warnings) >= 1

    def test_run_campaign_top_results_are_subset_of_successful(self):
        results = [_make_execution_result(score=float(s)) for s in [50, 60, 70, 80, 90]]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=3)
        result = campaign.run_campaign("test", iterations=5)
        assert len(result.top_results) <= 3

    def test_run_campaign_top_results_excludes_failures(self):
        results = [
            _make_execution_result(valid=False),
            _make_execution_result(score=70.0),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=5)
        result = campaign.run_campaign("test", iterations=2)
        for r in result.top_results:
            assert r.valid

    def test_run_campaign_campaign_id_is_unique(self):
        ids = set()
        for _ in range(3):
            fake_runner = _FakeDemoRunner([_make_execution_result()])
            campaign = ResearchCampaignRunner(demo_runner=fake_runner)
            r = campaign.run_campaign("test", iterations=1)
            ids.add(r.campaign_id)
        assert len(ids) == 3

    def test_run_campaign_runner_exception_counted_as_failure(self):
        """Exceptions from demo_runner.run() are caught and counted as failures."""

        class _RaisingRunner:
            def __init__(self):
                self.calls = []

            def run(self, hypothesis, universe, metadata=None):
                self.calls.append(True)
                raise RuntimeError("simulated crash")

        campaign = ResearchCampaignRunner(demo_runner=_RaisingRunner(), top_k=1)
        result = campaign.run_campaign("test", iterations=2)
        assert result.failed_iterations == 2
        assert result.completed_iterations == 0


# ---------------------------------------------------------------------------
# Section C: Integration — mock provider (no monkeypatching)
# ---------------------------------------------------------------------------


class TestResearchCampaignRunnerIntegration:
    """Full-pipeline integration tests using MockLLMProvider + simulated backtest.

    No network calls.  No API key required.  1–2 iterations to keep tests fast.
    """

    def _build_mock_demo_runner(self, store_dir: str):
        """Build a real ResearchDemoRunner backed by MockLLMProvider."""
        import argparse

        from src.cli import _build_research_demo_runner

        args = argparse.Namespace(
            hypothesis="test",
            universe=["SPY"],
            provider="mock",
            model="claude-sonnet-4-5",
            start_date=None,
            end_date=None,
            store_dir=store_dir,
            backtest_mode="simulated",
            workspace_dir="lean-workspace",
            benchmark_symbol=None,
            benchmark_return=None,
        )
        return _build_research_demo_runner(args)

    def test_campaign_runs_one_iteration_with_mock(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("Find a momentum strategy", iterations=1)
        assert result.total_iterations == 1

    def test_campaign_returns_valid_result_with_mock(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("Find a strategy for SPY", iterations=1)
        assert result.valid

    def test_campaign_completed_iterations_equals_one(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=1)
        assert result.completed_iterations == 1

    def test_campaign_best_result_not_none(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=1)
        assert result.best_result is not None

    def test_campaign_average_score_set(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=1)
        assert result.average_score is not None

    def test_campaign_average_sharpe_set(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=1)
        assert result.average_sharpe is not None

    def test_campaign_top_results_not_empty(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=1)
        assert len(result.top_results) >= 1

    def test_campaign_two_iterations_both_complete(self, tmp_path):
        demo_runner = self._build_mock_demo_runner(str(tmp_path / "results"))
        campaign = ResearchCampaignRunner(demo_runner=demo_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.completed_iterations == 2


# ---------------------------------------------------------------------------
# Section D: Ranking correctness
# ---------------------------------------------------------------------------


class TestResearchCampaignRanking:
    def test_best_result_has_highest_score(self):
        low = _make_execution_result(score=40.0, sharpe=0.5)
        high = _make_execution_result(score=90.0, sharpe=0.3)
        fake_runner = _FakeDemoRunner([low, high])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is high

    def test_sharpe_breaks_score_tie(self):
        a = _make_execution_result(score=70.0, sharpe=0.4)
        b = _make_execution_result(score=70.0, sharpe=1.2)
        fake_runner = _FakeDemoRunner([a, b])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is b

    def test_drawdown_breaks_sharpe_tie(self):
        a = _make_execution_result(score=70.0, sharpe=1.0, drawdown=30.0)
        b = _make_execution_result(score=70.0, sharpe=1.0, drawdown=10.0)
        fake_runner = _FakeDemoRunner([a, b])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        # b has lower drawdown → better
        assert result.best_result is b

    def test_top_results_ordered_best_first(self):
        scores = [30.0, 90.0, 60.0, 80.0, 50.0]
        results = [_make_execution_result(score=s) for s in scores]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=5)
        result = campaign.run_campaign("test", iterations=5)
        scores_out = [r.score_result.score for r in result.top_results]
        assert scores_out == sorted(scores_out, reverse=True)

    def test_top_k_limits_top_results(self):
        results = [_make_execution_result(score=float(i * 10)) for i in range(1, 9)]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=3)
        result = campaign.run_campaign("test", iterations=8)
        assert len(result.top_results) == 3

    def test_top_results_contain_best_when_k_equals_1(self):
        low = _make_execution_result(score=20.0)
        high = _make_execution_result(score=95.0)
        fake_runner = _FakeDemoRunner([low, high])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=1)
        result = campaign.run_campaign("test", iterations=2)
        assert len(result.top_results) == 1
        assert result.top_results[0] is high

    def test_failures_never_appear_in_top_results(self):
        results = [
            _make_execution_result(valid=False),
            _make_execution_result(score=50.0),
            _make_execution_result(valid=False),
        ]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, top_k=5)
        result = campaign.run_campaign("test", iterations=3)
        assert all(r.valid for r in result.top_results)

    def test_total_return_breaks_remaining_tie(self):
        a = _make_execution_result(score=70.0, sharpe=1.0, drawdown=20.0, net_profit=30.0)
        b = _make_execution_result(score=70.0, sharpe=1.0, drawdown=20.0, net_profit=60.0)
        fake_runner = _FakeDemoRunner([a, b])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is b


# ---------------------------------------------------------------------------
# Section E: Knowledge integration
# ---------------------------------------------------------------------------


class TestResearchCampaignKnowledge:
    def test_knowledge_extracted_for_successful_result(self):
        results = [_make_execution_result(valid=True)]
        fake_runner = _FakeDemoRunner(results)
        knowledge_store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=knowledge_store,
        )
        campaign.run_campaign("test", iterations=1)
        assert len(knowledge_store.saved) == 1

    def test_knowledge_not_extracted_without_store(self):
        """Baseline — no AttributeError when knowledge_store is None."""
        results = [_make_execution_result(valid=True)]
        fake_runner = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=None)
        result = campaign.run_campaign("test", iterations=1)
        assert result.valid  # no crash

    def test_knowledge_extracted_for_each_successful_iteration(self):
        results = [
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
            _make_execution_result(valid=False),
        ]
        fake_runner = _FakeDemoRunner(results)
        knowledge_store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=knowledge_store,
        )
        campaign.run_campaign("test", iterations=3)
        assert len(knowledge_store.saved) == 2

    def test_knowledge_not_extracted_for_failed_result(self):
        results = [_make_execution_result(valid=False)]
        fake_runner = _FakeDemoRunner(results)
        knowledge_store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=knowledge_store,
        )
        campaign.run_campaign("test", iterations=1)
        assert len(knowledge_store.saved) == 0

    def test_knowledge_entries_have_correct_source(self):
        result = _make_execution_result(valid=True)
        fake_runner = _FakeDemoRunner([result])
        knowledge_store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=knowledge_store,
        )
        campaign.run_campaign("test", iterations=1)
        entry = knowledge_store.saved[0]
        assert entry.source == result.id


# ---------------------------------------------------------------------------
# Section F: Serialization round-trips
# ---------------------------------------------------------------------------


class TestResearchCampaignSerialization:
    def _make_campaign_result(self, **overrides):
        defaults = dict(
            campaign_id="cmp-test-001",
            created_at=datetime.now(timezone.utc),
            prompt="find a strategy",
            total_iterations=3,
            completed_iterations=2,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=68.5,
            average_sharpe=0.92,
            errors=["one failed"],
            warnings=["one warn"],
        )
        defaults.update(overrides)
        return ResearchCampaignResult(**defaults)

    def test_to_dict_round_trip(self):
        original = self._make_campaign_result()
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.campaign_id == original.campaign_id
        assert restored.total_iterations == original.total_iterations
        assert restored.completed_iterations == original.completed_iterations
        assert restored.failed_iterations == original.failed_iterations
        assert restored.prompt == original.prompt
        assert abs(restored.average_score - original.average_score) < 0.001
        assert abs(restored.average_sharpe - original.average_sharpe) < 0.001
        assert restored.errors == original.errors
        assert restored.warnings == original.warnings

    def test_from_dict_with_none_averages(self):
        original = self._make_campaign_result(average_score=None, average_sharpe=None)
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.average_score is None
        assert restored.average_sharpe is None

    def test_from_dict_with_top_results(self):
        er = _make_execution_result()
        original = self._make_campaign_result(top_results=[er], best_result=er)
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert len(restored.top_results) == 1
        assert restored.best_result is not None

    def test_from_dict_without_optional_fields(self):
        """Old serialized dicts without top_results/averages still deserialize."""
        d = {
            "campaign_id": "old-001",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "prompt": "test",
            "total_iterations": 2,
            "completed_iterations": 1,
            "failed_iterations": 1,
            "best_result": None,
            "errors": [],
            "warnings": [],
        }
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.campaign_id == "old-001"
        assert restored.top_results == []
        assert restored.average_score is None
        assert restored.average_sharpe is None

    def test_created_at_preserved(self):
        ts = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        original = self._make_campaign_result(created_at=ts)
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.created_at == ts
