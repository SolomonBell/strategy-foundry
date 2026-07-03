"""Phase 24A — Knowledge-Guided Campaign Iteration.

TDD tests written before implementation.

Sections:
  A. Knowledge section format — build_knowledge_section()
  B. Prompt composition — build_iteration_prompt_with_knowledge()
  C. Campaign knowledge feedback — runner uses prior iteration findings
  D. Iteration metadata — knowledge_entry_ids_used / knowledge_entry_count_used
  E. Extraction/save failures — warnings, no abort, no stale knowledge
  F. Regression — no-store path and existing behavior preserved
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_knowledge_entry(
    title: str = "Test Finding",
    summary: str = "Test summary.",
    confidence: float = 0.5,
    tags: list[str] | None = None,
    created_at: datetime | None = None,
) -> object:
    from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
    import uuid

    dt = created_at or datetime.now(timezone.utc)
    return ResearchKnowledgeEntry(
        id=str(uuid.uuid4()),
        created_at=dt,
        source="fake-source",
        title=title,
        summary=summary,
        hypothesis="test hypothesis",
        supporting_evidence={},
        confidence=confidence,
        tags=tags if tags is not None else ["tag_a"],
    )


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
    score: float = 60.0,
    passed: bool = True,
    hypothesis: str = "test hypothesis",
):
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
            "max_drawdown_pct": 18.0,
            "net_profit_pct": 35.0,
            "cagr_pct": 7.0,
            "total_trades": 10.0,
        },
    )
    sr = ScoringResult(
        score=score,
        passed=passed,
        metric_scores={},
        failure_reasons=[] if passed else ["below threshold"],
        warnings=[],
        strategy_return_pct=35.0,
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
        return _make_execution_result()


class _FakeKnowledgeStore:
    """Records save() calls; simulates a valid in-memory store."""

    def __init__(self):
        self.saved: list = []

    def save(self, entry):
        self.saved.append(entry)
        return Path("/fake") / f"{entry.id}.json"


class _FailingKnowledgeStore:
    """save() always raises; used to test failure-resilience."""

    def save(self, entry):
        raise RuntimeError("store write failed")


# ===========================================================================
# Section A: Knowledge section format
# ===========================================================================


class TestKnowledgeSectionFormat:
    def test_empty_entries_returns_empty_string(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        result = build_knowledge_section([])
        assert result == ""

    def test_single_entry_has_header(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry("Momentum Edge")
        result = build_knowledge_section([entry])
        assert "Previous Campaign Findings:" in result

    def test_single_entry_includes_title(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry(title="Unique Title")
        result = build_knowledge_section([entry])
        assert "Unique Title" in result

    def test_single_entry_includes_summary(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry(summary="Unique summary text.")
        result = build_knowledge_section([entry])
        assert "Unique summary text." in result

    def test_single_entry_includes_confidence(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry(confidence=0.75)
        result = build_knowledge_section([entry])
        assert "0.75" in result

    def test_single_entry_includes_tags(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry(tags=["momentum", "high_sharpe"])
        result = build_knowledge_section([entry])
        assert "momentum" in result
        assert "high_sharpe" in result

    def test_multiple_entries_numbered(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entries = [_make_knowledge_entry(f"Finding {i}") for i in range(3)]
        result = build_knowledge_section(entries)
        assert "1." in result
        assert "2." in result
        assert "3." in result

    def test_max_entries_limits_output(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entries = [_make_knowledge_entry(f"Finding {i}") for i in range(10)]
        result = build_knowledge_section(entries, max_entries=3)
        assert "4." not in result

    def test_newest_first_ordering(self):
        """Newest entry (highest created_at) appears before oldest."""
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        base = datetime(2025, 1, 1, tzinfo=timezone.utc)
        oldest = _make_knowledge_entry("Oldest Finding", created_at=base)
        newest = _make_knowledge_entry("Newest Finding", created_at=base + timedelta(hours=2))
        # Pass oldest-first (as they'd be accumulated in the campaign)
        result = build_knowledge_section([oldest, newest])
        pos_newest = result.index("Newest Finding")
        pos_oldest = result.index("Oldest Finding")
        assert pos_newest < pos_oldest, "Newest entry should appear first"

    def test_max_entries_default_is_five(self):
        """Default max_entries keeps only the 5 newest when called without explicit max."""
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section
        import inspect

        sig = inspect.signature(build_knowledge_section)
        default = sig.parameters["max_entries"].default
        assert default == 5

    def test_deterministic_for_same_input(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section

        entry = _make_knowledge_entry("Stable Finding", confidence=0.3)
        assert build_knowledge_section([entry]) == build_knowledge_section([entry])


# ===========================================================================
# Section B: Prompt composition — build_iteration_prompt_with_knowledge
# ===========================================================================


class TestIterationPromptWithKnowledge:
    def test_no_knowledge_returns_same_as_base_prompt(self):
        from src.research_pipeline.campaign_prompt_angles import (
            build_iteration_prompt,
            build_iteration_prompt_with_knowledge,
        )

        base = build_iteration_prompt("test hypothesis", 0)
        result = build_iteration_prompt_with_knowledge("test hypothesis", 0, [])
        assert result == base

    def test_knowledge_appended_after_base(self):
        from src.research_pipeline.campaign_prompt_angles import (
            build_iteration_prompt,
            build_iteration_prompt_with_knowledge,
        )

        entry = _make_knowledge_entry("Key Finding")
        base = build_iteration_prompt("test hypothesis", 0)
        result = build_iteration_prompt_with_knowledge("test hypothesis", 0, [entry])
        assert result.startswith(base)
        assert "Previous Campaign Findings:" in result
        assert result.index(base) < result.index("Previous Campaign Findings:")

    def test_knowledge_section_appears_after_constraints(self):
        from src.research_pipeline.campaign_prompt_angles import (
            build_iteration_prompt_with_knowledge,
        )

        entry = _make_knowledge_entry("Risk Finding")
        result = build_iteration_prompt_with_knowledge("test", 0, [entry])
        pos_constraints = result.index("Constraints for this iteration")
        pos_knowledge = result.index("Previous Campaign Findings:")
        assert pos_constraints < pos_knowledge

    def test_max_knowledge_entries_forwarded(self):
        """max_knowledge_entries=1 limits the section to 1 entry."""
        from src.research_pipeline.campaign_prompt_angles import (
            build_iteration_prompt_with_knowledge,
        )

        entries = [_make_knowledge_entry(f"Finding {i}") for i in range(5)]
        result = build_iteration_prompt_with_knowledge("test", 0, entries, max_knowledge_entries=1)
        assert "2." not in result


# ===========================================================================
# Section C: Campaign knowledge feedback
# ===========================================================================


class TestCampaignKnowledgeFeedback:
    def test_first_iteration_has_no_knowledge_section(self):
        """Iteration 0 has no prior campaign knowledge."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test prompt", iterations=1)

        first_prompt = fake_runner.calls[0][0]
        assert "Previous Campaign Findings:" not in first_prompt

    def test_second_iteration_includes_knowledge_from_first(self):
        """Iteration 1's prompt contains findings extracted from iteration 0."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test prompt", iterations=2)

        first_prompt = fake_runner.calls[0][0]
        second_prompt = fake_runner.calls[1][0]
        assert "Previous Campaign Findings:" not in first_prompt
        assert "Previous Campaign Findings:" in second_prompt

    def test_third_iteration_includes_knowledge_from_first_two(self):
        """Iteration 2's prompt contains 2 campaign knowledge entries."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test prompt", iterations=3)

        third_prompt = fake_runner.calls[2][0]
        # Should have 2 numbered entries (from iterations 0 and 1)
        assert "Previous Campaign Findings:" in third_prompt
        assert "1." in third_prompt
        assert "2." in third_prompt

    def test_failed_iteration_produces_no_knowledge(self):
        """A failed iteration is not extracted; next iteration gets no knowledge."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=False),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test prompt", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert "Previous Campaign Findings:" not in second_prompt

    def test_no_store_means_no_knowledge_section_any_iteration(self):
        """Without a knowledge_store, no iteration ever gets a knowledge section."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=None)
        campaign.run_campaign("test prompt", iterations=2)

        for call in fake_runner.calls:
            assert "Previous Campaign Findings:" not in call[0]

    def test_knowledge_section_includes_original_prompt(self):
        """Even with knowledge, the original research prompt still appears."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("find momentum alpha", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert "find momentum alpha" in second_prompt
        assert "Previous Campaign Findings:" in second_prompt

    def test_max_knowledge_entries_respected_in_prompt(self):
        """With max_knowledge_entries=2, a 5-entry campaign only injects 2 per prompt."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result(valid=True)] * 6)
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=store,
            max_knowledge_entries=2,
        )
        campaign.run_campaign("test prompt", iterations=6)

        # 6th iteration has 5 entries available, but max is 2 → only "1." and "2."
        sixth_prompt = fake_runner.calls[5][0]
        assert "Previous Campaign Findings:" in sixth_prompt
        assert "3." not in sixth_prompt


# ===========================================================================
# Section D: Iteration metadata
# ===========================================================================


class TestIterationMetadata:
    def test_first_iteration_metadata_has_zero_knowledge_count(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=1)

        meta = fake_runner.calls[0][2]
        assert meta is not None
        assert meta["knowledge_entry_count_used"] == 0

    def test_first_iteration_metadata_has_empty_ids(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=1)

        meta = fake_runner.calls[0][2]
        assert meta["knowledge_entry_ids_used"] == []

    def test_second_iteration_metadata_has_one_knowledge_count(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=2)

        meta = fake_runner.calls[1][2]
        assert meta["knowledge_entry_count_used"] == 1

    def test_second_iteration_metadata_has_one_id(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=2)

        meta = fake_runner.calls[1][2]
        assert len(meta["knowledge_entry_ids_used"]) == 1

    def test_metadata_knowledge_ids_match_saved_entries(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=2)

        saved_ids = {e.id for e in store.saved}
        meta2 = fake_runner.calls[1][2]
        for used_id in meta2["knowledge_entry_ids_used"]:
            assert used_id in saved_ids

    def test_third_iteration_metadata_has_two_count(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result(valid=True)] * 3)
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=3)

        meta = fake_runner.calls[2][2]
        assert meta["knowledge_entry_count_used"] == 2

    def test_metadata_present_without_knowledge_store(self):
        """Metadata fields exist even when there is no knowledge store."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=None)
        campaign.run_campaign("test", iterations=1)

        meta = fake_runner.calls[0][2]
        assert "knowledge_entry_count_used" in meta
        assert "knowledge_entry_ids_used" in meta
        assert meta["knowledge_entry_count_used"] == 0

    def test_max_entries_limits_ids_in_metadata(self):
        """With max_knowledge_entries=2 and 5 available, only 2 IDs in metadata."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result(valid=True)] * 6)
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=store,
            max_knowledge_entries=2,
        )
        campaign.run_campaign("test", iterations=6)

        meta_6 = fake_runner.calls[5][2]
        assert meta_6["knowledge_entry_count_used"] == 2
        assert len(meta_6["knowledge_entry_ids_used"]) == 2


# ===========================================================================
# Section E: Extraction / save failures
# ===========================================================================


class TestKnowledgeFailureResilience:
    def test_save_failure_produces_warning(self):
        """When store.save() raises, a warning is recorded in campaign result."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result(valid=True)])
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=_FailingKnowledgeStore(),
        )
        result = campaign.run_campaign("test", iterations=1)
        assert any("knowledge" in w.lower() for w in result.warnings)

    def test_save_failure_does_not_abort_campaign(self):
        """Store failures don't stop iteration — remaining iterations still run."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=_FailingKnowledgeStore(),
        )
        result = campaign.run_campaign("test", iterations=2)
        assert len(fake_runner.calls) == 2
        assert result.completed_iterations == 2

    def test_save_failure_means_no_knowledge_in_next_prompt(self):
        """When save() fails, the entry is not added to campaign_knowledge."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=True),
        ])
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner,
            knowledge_store=_FailingKnowledgeStore(),
        )
        campaign.run_campaign("test", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert "Previous Campaign Findings:" not in second_prompt


# ===========================================================================
# Section F: Regression — existing behavior preserved
# ===========================================================================


class TestRegressionPreservation:
    def test_existing_knowledge_extraction_still_works(self):
        """Knowledge is still saved to the store (one entry per successful iteration)."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=False),
            _make_execution_result(valid=True),
        ])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        campaign.run_campaign("test", iterations=3)
        assert len(store.saved) == 2

    def test_no_store_campaign_runs_normally(self):
        """Campaign without knowledge store still completes with correct counts."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([
            _make_execution_result(valid=True),
            _make_execution_result(valid=False),
            _make_execution_result(valid=True),
        ])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=None)
        result = campaign.run_campaign("test", iterations=3)
        assert result.completed_iterations == 2
        assert result.failed_iterations == 1

    def test_ranking_still_correct_with_knowledge_store(self):
        """Best result is still selected by score even when knowledge is active."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        low = _make_execution_result(score=30.0)
        high = _make_execution_result(score=90.0)
        fake_runner = _FakeDemoRunner([low, high])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        result = campaign.run_campaign("test", iterations=2)
        assert result.best_result is high

    def test_top_k_still_limits_results(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()] * 5)
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner, knowledge_store=store, top_k=2
        )
        result = campaign.run_campaign("test", iterations=5)
        assert len(result.top_results) <= 2

    def test_campaign_prompt_stored_on_result(self):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(demo_runner=fake_runner, knowledge_store=store)
        result = campaign.run_campaign("find alpha sources", iterations=1)
        assert result.prompt == "find alpha sources"

    def test_research_angle_still_in_first_iteration_prompt(self):
        """The angle / diversity machinery still runs on the first iteration."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake_runner)
        campaign.run_campaign("base prompt", iterations=1)

        first_prompt = fake_runner.calls[0][0]
        assert "Research angle:" in first_prompt
        assert "base prompt" in first_prompt
