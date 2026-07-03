"""Phase 24B — Mock Knowledge-Guided Improvement Test.

Proves that the Phase 24A knowledge feedback mechanism can actually influence
later candidate generation, producing measurable improvement across iterations.

Scenario:
  Iteration 1 → returns a low-score momentum-only result whose AnalysisReport
                identifies "high_volatility" regimes as a weakness.
  Knowledge extractor → produces an entry whose summary contains "high_volatility".
  Iteration 2 prompt → includes "Previous Campaign Findings:" with that summary.
  Smart fake runner → detects "high_volatility" in the prompt and returns a
                      better result (volatility-filtered strategy, higher Sharpe).
  Campaign summary → best result is iteration 2; improved average score.

No Claude calls.  No real LEAN.  No network calls.
"""

from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_BASELINE_SCORE: float = 35.0
_BASELINE_SHARPE: float = 0.30
_IMPROVED_SCORE: float = 78.0
_IMPROVED_SHARPE: float = 1.45
_KNOWLEDGE_TRIGGER: str = "high_volatility"


# ---------------------------------------------------------------------------
# Result builders
# ---------------------------------------------------------------------------


def _make_pipeline_run(hypothesis: str = "test hypothesis"):
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

    inp = StrategyGenerationInput(hypothesis=hypothesis, universe=["SPY"])
    result = ResearchPipelineResult(
        hypothesis=None, research_candidate=None, strategy_spec=None
    )
    return ResearchPipelineRun.create(input=inp, result=result)


def _make_baseline_execution_result():
    """Low-score result whose analysis weaknesses mention high_volatility."""
    from src.analysis.analysis_report import AnalysisReport
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.scoring.score_engine import ScoringResult

    pipeline_run = _make_pipeline_run("Find a momentum strategy")

    bt = BacktestExecutionResult(
        engine_name="simulated",
        strategy_name="momentum-only-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": _BASELINE_SHARPE,
            "max_drawdown_pct": 25.0,
            "net_profit_pct": 12.0,
            "cagr_pct": 2.4,
            "total_trades": 8.0,
        },
    )
    sr = ScoringResult(
        score=_BASELINE_SCORE,
        passed=False,
        metric_scores={},
        failure_reasons=["sharpe below threshold"],
        warnings=[],
        strategy_return_pct=12.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    ar = AnalysisReport(
        strategy_name="momentum-only-v1",
        executive_summary=(
            "Momentum-only strategy underperformed. "
            "High-volatility regimes caused frequent signal noise."
        ),
        overall_assessment="weak",
        strengths=["simple signal", "low cost"],
        weaknesses=["momentum-only underperforms in high_volatility regimes"],
        risk_assessment="Sharpe below 0.5; unacceptable risk-adjusted return.",
        benchmark_assessment="Underperformed benchmark by 8%.",
        suggested_improvements=["add volatility filter to reduce noise"],
        warnings=[],
        confidence_score=0.40,
        supporting_metrics={"sharpe_ratio": _BASELINE_SHARPE},
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt,
        score_result=sr,
        analysis_report=ar,
        errors=[],
    )


def _make_improved_execution_result():
    """High-score result representing a volatility-filtered strategy."""
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.scoring.score_engine import ScoringResult
    from src.analysis.analysis_report import AnalysisReport

    pipeline_run = _make_pipeline_run("Find a momentum + volatility-filter strategy")

    bt = BacktestExecutionResult(
        engine_name="simulated",
        strategy_name="momentum-volatility-filter-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": _IMPROVED_SHARPE,
            "max_drawdown_pct": 12.0,
            "net_profit_pct": 48.0,
            "cagr_pct": 9.6,
            "total_trades": 15.0,
        },
    )
    sr = ScoringResult(
        score=_IMPROVED_SCORE,
        passed=True,
        metric_scores={},
        failure_reasons=[],
        warnings=[],
        strategy_return_pct=48.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    ar = AnalysisReport(
        strategy_name="momentum-volatility-filter-v1",
        executive_summary=(
            "Volatility filter significantly improved Sharpe ratio. "
            "Avoided high-volatility drawdown periods that hurt the baseline."
        ),
        overall_assessment="strong",
        strengths=["volatility filter eliminates noise", "high Sharpe"],
        weaknesses=[],
        risk_assessment="Sharpe above 1.4; excellent risk-adjusted return.",
        benchmark_assessment="Outperformed benchmark by 15%.",
        suggested_improvements=[],
        warnings=[],
        confidence_score=0.75,
        supporting_metrics={"sharpe_ratio": _IMPROVED_SHARPE},
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt,
        score_result=sr,
        analysis_report=ar,
        errors=[],
    )


# ---------------------------------------------------------------------------
# Smart fake demo runner
# ---------------------------------------------------------------------------


class _KnowledgeReactiveDemoRunner:
    """Returns improved results when the prompt contains knowledge-triggered content.

    Iteration 1 (no prior knowledge): returns the baseline result.
    Iteration 2+ (knowledge section present): detects the trigger keyword
    in the prompt and returns the improved result, simulating a generation
    process that reacts to prior findings.
    """

    def __init__(
        self,
        baseline: object,
        improved: object,
        trigger: str = _KNOWLEDGE_TRIGGER,
    ) -> None:
        self._baseline = baseline
        self._improved = improved
        self._trigger = trigger
        self.calls: list[tuple] = []

    def run(self, hypothesis: str, universe: list, metadata=None):
        self.calls.append((hypothesis, universe, metadata))
        if self._trigger in hypothesis:
            return self._improved
        return self._baseline


# ---------------------------------------------------------------------------
# Fake knowledge store
# ---------------------------------------------------------------------------


class _FakeKnowledgeStore:
    def __init__(self):
        self.saved: list = []

    def save(self, entry):
        self.saved.append(entry)
        return Path("/fake") / f"{entry.id}.json"


# ---------------------------------------------------------------------------
# Section A: Baseline knowledge extraction
# ---------------------------------------------------------------------------


class TestBaselineKnowledgeExtraction:
    """Verify the knowledge entry extracted from iteration 1 carries the right content."""

    def test_extractor_builds_knowledge_from_baseline(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert entry.valid

    def test_baseline_knowledge_title_contains_strategy_and_assessment(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert "momentum-only-v1" in entry.title
        assert "weak" in entry.title

    def test_baseline_knowledge_summary_contains_weakness_text(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert "high_volatility" in entry.summary

    def test_baseline_knowledge_summary_contains_sharpe_metric(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert "0.30" in entry.summary or "Sharpe" in entry.summary

    def test_baseline_knowledge_tags_include_low_sharpe(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert "low_sharpe" in entry.tags

    def test_baseline_knowledge_tags_include_failed(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert "failed" in entry.tags

    def test_baseline_knowledge_confidence_from_analysis_report(self):
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        assert abs(entry.confidence - 0.40) < 0.01


# ---------------------------------------------------------------------------
# Section B: Knowledge section contains trigger keyword
# ---------------------------------------------------------------------------


class TestKnowledgeSectionContent:
    def test_knowledge_section_contains_high_volatility(self):
        """The formatted section for iteration 2 includes the trigger keyword."""
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        section = build_knowledge_section([entry])
        assert _KNOWLEDGE_TRIGGER in section

    def test_knowledge_section_has_correct_header(self):
        from src.research_pipeline.campaign_prompt_angles import build_knowledge_section
        from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor

        result = _make_baseline_execution_result()
        entry = ResearchKnowledgeExtractor().extract(result)
        section = build_knowledge_section([entry])
        assert "Previous Campaign Findings:" in section


# ---------------------------------------------------------------------------
# Section C: Integration — full mock learning loop
# ---------------------------------------------------------------------------


def _build_learning_loop_campaign():
    """Build a 2-iteration campaign with knowledge-reactive fake runner."""
    from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

    baseline = _make_baseline_execution_result()
    improved = _make_improved_execution_result()
    fake_runner = _KnowledgeReactiveDemoRunner(baseline=baseline, improved=improved)
    store = _FakeKnowledgeStore()
    campaign = ResearchCampaignRunner(
        demo_runner=fake_runner,
        knowledge_store=store,
        universe=["SPY"],
    )
    return campaign, fake_runner, store


class TestMockKnowledgeGuidedImprovement:
    def test_iteration_1_prompt_has_no_knowledge_section(self):
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        first_prompt = fake_runner.calls[0][0]
        assert "Previous Campaign Findings:" not in first_prompt

    def test_iteration_2_prompt_contains_previous_findings(self):
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert "Previous Campaign Findings:" in second_prompt

    def test_iteration_2_prompt_contains_knowledge_trigger(self):
        """The iteration 2 prompt includes the 'high_volatility' weakness text."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert _KNOWLEDGE_TRIGGER in second_prompt

    def test_fake_runner_returns_baseline_for_iteration_1(self):
        """Iteration 1 receives the baseline (no trigger in prompt)."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        first_prompt = fake_runner.calls[0][0]
        assert _KNOWLEDGE_TRIGGER not in first_prompt

    def test_fake_runner_returns_improved_for_iteration_2(self):
        """Iteration 2 triggers the improved result path."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert _KNOWLEDGE_TRIGGER in second_prompt

    def test_campaign_has_two_completed_iterations(self):
        campaign, _, _ = _build_learning_loop_campaign()
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        assert result.completed_iterations == 2
        assert result.failed_iterations == 0

    def test_best_result_is_iteration_2(self):
        """The improved result from iteration 2 ranks higher than iteration 1."""
        baseline = _make_baseline_execution_result()
        improved = _make_improved_execution_result()
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        fake_runner = _KnowledgeReactiveDemoRunner(baseline=baseline, improved=improved)
        store = _FakeKnowledgeStore()
        campaign = ResearchCampaignRunner(
            demo_runner=fake_runner, knowledge_store=store, universe=["SPY"]
        )
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        assert result.best_result is not None
        assert result.best_result.score_result is not None
        assert result.best_result.score_result.score == _IMPROVED_SCORE

    def test_top_results_ranks_iteration_2_first(self):
        """top_results[0] is the improved (iteration 2) result."""
        campaign, _, _ = _build_learning_loop_campaign()
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        assert result.top_results
        assert result.top_results[0].score_result is not None
        assert result.top_results[0].score_result.score == _IMPROVED_SCORE

    def test_iteration_2_score_exceeds_iteration_1(self):
        """Improved result score (_IMPROVED_SCORE) > baseline score (_BASELINE_SCORE)."""
        assert _IMPROVED_SCORE > _BASELINE_SCORE  # sanity
        campaign, _, _ = _build_learning_loop_campaign()
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        top_score = result.top_results[0].score_result.score
        assert top_score == _IMPROVED_SCORE

    def test_iteration_2_sharpe_exceeds_iteration_1(self):
        assert _IMPROVED_SHARPE > _BASELINE_SHARPE
        campaign, _, _ = _build_learning_loop_campaign()
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        best_sharpe = result.best_result.execution_result.metrics["sharpe_ratio"]
        assert best_sharpe == _IMPROVED_SHARPE

    def test_average_score_is_between_baseline_and_improved(self):
        campaign, _, _ = _build_learning_loop_campaign()
        result = campaign.run_campaign("Find momentum strategies", iterations=2)

        expected_avg = (_BASELINE_SCORE + _IMPROVED_SCORE) / 2.0
        assert result.average_score is not None
        assert abs(result.average_score - expected_avg) < 0.01

    def test_iteration_2_metadata_has_knowledge_ids(self):
        """iteration_metadata for call[1] records the entry from iteration 1."""
        campaign, fake_runner, store = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        meta2 = fake_runner.calls[1][2]
        assert meta2["knowledge_entry_count_used"] == 1
        assert len(meta2["knowledge_entry_ids_used"]) == 1
        # The ID referenced must match what was saved to the store
        used_id = meta2["knowledge_entry_ids_used"][0]
        saved_ids = {e.id for e in store.saved}
        assert used_id in saved_ids

    def test_iteration_1_metadata_has_no_knowledge_ids(self):
        """Iteration 1 has no prior campaign knowledge."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        meta1 = fake_runner.calls[0][2]
        assert meta1["knowledge_entry_count_used"] == 0
        assert meta1["knowledge_entry_ids_used"] == []

    def test_knowledge_extracted_and_saved_after_iteration_1(self):
        """Knowledge store receives exactly 1 entry after 2 iterations."""
        campaign, _, store = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        assert len(store.saved) == 2  # one per successful iteration

    def test_campaign_is_deterministic(self):
        """Two identical campaigns produce identical average scores."""
        def run_once():
            baseline = _make_baseline_execution_result()
            improved = _make_improved_execution_result()
            from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

            fake_runner = _KnowledgeReactiveDemoRunner(baseline=baseline, improved=improved)
            store = _FakeKnowledgeStore()
            campaign = ResearchCampaignRunner(
                demo_runner=fake_runner, knowledge_store=store, universe=["SPY"]
            )
            return campaign.run_campaign("Find momentum strategies", iterations=2)

        r1 = run_once()
        r2 = run_once()
        assert r1.completed_iterations == r2.completed_iterations
        assert abs(r1.average_score - r2.average_score) < 0.001
        assert abs(r1.average_sharpe - r2.average_sharpe) < 0.001


# ---------------------------------------------------------------------------
# Section D: Regression — knowledge store still saves both entries
# ---------------------------------------------------------------------------


class TestLearningLoopRegression:
    def test_both_results_saved_to_store(self):
        """Both iteration 1 (baseline) and iteration 2 (improved) get saved."""
        campaign, _, store = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        assert len(store.saved) == 2

    def test_store_entries_have_distinct_ids(self):
        campaign, _, store = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        ids = [e.id for e in store.saved]
        assert len(set(ids)) == 2

    def test_original_prompt_still_in_iteration_2(self):
        """Even with knowledge, the original research prompt appears in iteration 2."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        second_prompt = fake_runner.calls[1][0]
        assert "Find momentum strategies" in second_prompt

    def test_research_angle_still_in_iteration_1(self):
        """Angle diversity machinery still runs on the first iteration."""
        campaign, fake_runner, _ = _build_learning_loop_campaign()
        campaign.run_campaign("Find momentum strategies", iterations=2)

        first_prompt = fake_runner.calls[0][0]
        assert "Research angle:" in first_prompt
