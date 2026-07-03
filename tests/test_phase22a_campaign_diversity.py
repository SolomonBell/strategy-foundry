"""Phase 22A — Campaign Diversity and Prompt Variation.

Tests:
  A. Research angles — 10 angles defined, cyclic, deterministic.
  B. Iteration prompt construction — contains all required content.
  C. Campaign runner — distinct prompts and metadata per iteration.
  D. Existing campaign result serialization unaffected.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.research_pipeline.campaign_prompt_angles import (
    RESEARCH_ANGLES,
    ResearchAngle,
    build_iteration_prompt,
    get_angle,
)
from src.research_pipeline.research_campaign_runner import (
    ResearchCampaignResult,
    ResearchCampaignRunner,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_execution_result(valid: bool = True, score: float = 60.0):
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
    from src.scoring.score_engine import ScoringResult

    inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
    result = ResearchPipelineResult(
        hypothesis=None, research_candidate=None, strategy_spec=None
    )
    pipeline_run = ResearchPipelineRun.create(input=inp, result=result)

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
        strategy_name="test",
        status=BacktestStatus.COMPLETED,
        metrics={"sharpe_ratio": 0.5, "max_drawdown_pct": 20.0, "net_profit_pct": 15.0},
    )
    sr = ScoringResult(
        score=score,
        passed=True,
        metric_scores={},
        failure_reasons=[],
        warnings=[],
        strategy_return_pct=15.0,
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
    """Records every run() call; returns pre-programmed results."""

    def __init__(self, results: list):
        self._results = list(results)
        self._index = 0
        self.calls: list[tuple] = []

    def run(self, hypothesis: str, universe: list, metadata=None):
        self.calls.append((hypothesis, universe, metadata))
        if self._index < len(self._results):
            r = self._results[self._index]
            self._index += 1
            return r
        return _make_execution_result()


# ---------------------------------------------------------------------------
# Section A: Research angles — cycling and determinism
# ---------------------------------------------------------------------------


class TestResearchAngles:
    def test_at_least_ten_angles_defined(self):
        # Phase 25D added RSI mean reversion, cross-asset confirmation,
        # and regime-switching angles — total is now 13 (and may grow).
        assert len(RESEARCH_ANGLES) >= 13

    def test_all_angles_are_research_angle_instances(self):
        assert all(isinstance(a, ResearchAngle) for a in RESEARCH_ANGLES)

    def test_first_angle_is_high_sharpe_trend(self):
        assert RESEARCH_ANGLES[0].name == "high-sharpe-trend"

    def test_angle_index_9_is_higher_trade_count(self):
        # "higher-trade-count" is the 10th angle (index 9) — unchanged from Phase 22A.
        assert RESEARCH_ANGLES[9].name == "higher-trade-count"

    def test_new_phase25d_angles_present(self):
        # Phase 25D additions.
        names = {a.name for a in RESEARCH_ANGLES}
        assert "rsi-mean-reversion" in names
        assert "cross-asset-confirmation" in names
        assert "regime-switching-drawdown" in names

    def test_all_angle_names_are_unique(self):
        names = [a.name for a in RESEARCH_ANGLES]
        assert len(names) == len(set(names))

    def test_all_angles_have_non_empty_descriptions(self):
        assert all(a.description for a in RESEARCH_ANGLES)

    def test_get_angle_index_0_returns_first_angle(self):
        assert get_angle(0) is RESEARCH_ANGLES[0]

    def test_get_angle_index_9_returns_tenth_angle(self):
        assert get_angle(9) is RESEARCH_ANGLES[9]

    def test_get_angle_cycles_at_len(self):
        n = len(RESEARCH_ANGLES)
        assert get_angle(n) is get_angle(0)

    def test_get_angle_cycles_at_len_plus_one(self):
        n = len(RESEARCH_ANGLES)
        assert get_angle(n + 1) is get_angle(1)

    def test_get_angle_index_multiple_of_len_cycles_to_first(self):
        n = len(RESEARCH_ANGLES)
        assert get_angle(2 * n) is get_angle(0)

    def test_get_angle_is_deterministic(self):
        for i in range(30):
            assert get_angle(i) is get_angle(i)

    def test_all_iterations_cover_all_angles(self):
        n = len(RESEARCH_ANGLES)
        angle_names = {get_angle(i).name for i in range(n)}
        expected = {a.name for a in RESEARCH_ANGLES}
        assert angle_names == expected


# ---------------------------------------------------------------------------
# Section B: Iteration prompt construction
# ---------------------------------------------------------------------------


class TestBuildIterationPrompt:
    def test_prompt_contains_original_text(self):
        original = "Find a momentum strategy for SPY"
        prompt = build_iteration_prompt(original, 0)
        assert original in prompt

    def test_prompt_contains_iteration_number_one_for_index_zero(self):
        prompt = build_iteration_prompt("test", 0)
        assert "Iteration 1" in prompt

    def test_prompt_contains_iteration_number_two_for_index_one(self):
        prompt = build_iteration_prompt("test", 1)
        assert "Iteration 2" in prompt

    def test_prompt_contains_angle_name(self):
        angle = get_angle(0)
        prompt = build_iteration_prompt("test", 0)
        assert angle.name in prompt

    def test_prompt_contains_angle_description(self):
        angle = get_angle(0)
        prompt = build_iteration_prompt("test", 0)
        assert angle.description in prompt

    def test_prompt_discourages_duplicate_momentum(self):
        prompt = build_iteration_prompt("test", 0)
        assert "duplicate" in prompt.lower()

    def test_prompt_states_at_most_one_momentum_or_lookback(self):
        prompt = build_iteration_prompt("test", 0)
        assert "at most one" in prompt.lower()

    def test_prompt_encourages_independent_families(self):
        prompt = build_iteration_prompt("test", 0)
        assert "independent factor families" in prompt.lower()

    def test_prompt_mentions_sharpe(self):
        prompt = build_iteration_prompt("test", 0)
        assert "Sharpe" in prompt

    def test_prompt_mentions_minimum_trades(self):
        prompt = build_iteration_prompt("test", 0)
        assert "10 trades" in prompt

    def test_prompt_discourages_shorting(self):
        prompt = build_iteration_prompt("test", 0)
        assert "shorting" in prompt.lower()

    def test_different_indices_produce_different_prompts(self):
        p0 = build_iteration_prompt("test", 0)
        p1 = build_iteration_prompt("test", 1)
        assert p0 != p1

    def test_same_index_produces_same_prompt(self):
        original = "Find a robust strategy"
        assert build_iteration_prompt(original, 3) == build_iteration_prompt(original, 3)

    def test_index_n_produces_same_angle_as_index_0(self):
        # Cycle length equals the number of angles; index n wraps to index 0.
        n = len(RESEARCH_ANGLES)
        p0 = build_iteration_prompt("test", 0)
        pn = build_iteration_prompt("test", n)
        # Same angle — both prompts should contain the first angle's name.
        assert get_angle(0).name in p0 and get_angle(0).name in pn


# ---------------------------------------------------------------------------
# Section C: Campaign runner sends distinct prompts and metadata
# ---------------------------------------------------------------------------


class TestCampaignRunnerDiversity:
    def test_two_iterations_receive_different_prompts(self):
        fake = _FakeDemoRunner([_make_execution_result(), _make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("Find strategies", iterations=2)
        assert fake.calls[0][0] != fake.calls[1][0]

    def test_first_iteration_prompt_contains_original(self):
        fake = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("Find strategies for SPY", iterations=1)
        assert "Find strategies for SPY" in fake.calls[0][0]

    def test_ten_iterations_produce_ten_unique_prompts(self):
        results = [_make_execution_result() for _ in range(10)]
        fake = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=10)
        prompts = [call[0] for call in fake.calls]
        assert len(set(prompts)) == 10

    def test_n_plus_one_iterations_cycle_first_angle_again(self):
        # Cycle length equals number of angles; iteration n uses the same angle as 0.
        n = len(RESEARCH_ANGLES)
        results = [_make_execution_result() for _ in range(n + 1)]
        fake = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=n + 1)
        prompt_0 = fake.calls[0][0]
        prompt_n = fake.calls[n][0]
        assert get_angle(0).name in prompt_0
        assert get_angle(0).name in prompt_n

    def test_metadata_is_sent_for_each_iteration(self):
        fake = _FakeDemoRunner([_make_execution_result(), _make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=2)
        assert fake.calls[0][2] is not None
        assert fake.calls[1][2] is not None

    def test_metadata_contains_research_angle_key(self):
        fake = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=1)
        assert "research_angle" in fake.calls[0][2]

    def test_first_iteration_metadata_angle_is_high_sharpe_trend(self):
        fake = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=1)
        assert fake.calls[0][2]["research_angle"] == "high-sharpe-trend"

    def test_metadata_angle_changes_across_iterations(self):
        results = [_make_execution_result() for _ in range(3)]
        fake = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake)
        campaign.run_campaign("test", iterations=3)
        angles = [call[2]["research_angle"] for call in fake.calls]
        assert len(set(angles)) == 3

    def test_result_prompt_is_original_not_expanded(self):
        original = "Find a robust momentum strategy"
        fake = _FakeDemoRunner([_make_execution_result()])
        campaign = ResearchCampaignRunner(demo_runner=fake)
        result = campaign.run_campaign(original, iterations=1)
        assert result.prompt == original

    def test_campaign_still_counts_iterations_correctly(self):
        results = [_make_execution_result()] * 5
        fake = _FakeDemoRunner(results)
        campaign = ResearchCampaignRunner(demo_runner=fake)
        result = campaign.run_campaign("test", iterations=5)
        assert result.total_iterations == 5
        assert result.completed_iterations == 5

    def test_exception_iteration_still_advances_angle(self):
        """Even a crashing iteration should use its correct angle slot."""

        class _RaisingRunner:
            def __init__(self):
                self.calls: list = []

            def run(self, hypothesis, universe, metadata=None):
                self.calls.append((hypothesis, universe, metadata))
                raise RuntimeError("boom")

        rr = _RaisingRunner()
        campaign = ResearchCampaignRunner(demo_runner=rr)
        campaign.run_campaign("test", iterations=3)
        # All 3 iterations should have been attempted.
        assert len(rr.calls) == 3
        # Each should have a distinct research_angle in metadata.
        angles = [c[2]["research_angle"] for c in rr.calls]
        assert angles[0] == get_angle(0).name
        assert angles[1] == get_angle(1).name
        assert angles[2] == get_angle(2).name


# ---------------------------------------------------------------------------
# Section D: Existing serialization unaffected
# ---------------------------------------------------------------------------


class TestSerializationUnaffected:
    def _make_campaign_result(self) -> ResearchCampaignResult:
        return ResearchCampaignResult(
            campaign_id="cmp-22a-test",
            created_at=datetime.now(timezone.utc),
            prompt="find a strategy",
            total_iterations=3,
            completed_iterations=2,
            failed_iterations=1,
            best_result=None,
            top_results=[],
            average_score=65.0,
            average_sharpe=0.80,
            errors=["one failed"],
            warnings=["one warn"],
        )

    def test_to_dict_round_trip_unaffected(self):
        original = self._make_campaign_result()
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.campaign_id == original.campaign_id
        assert restored.prompt == original.prompt
        assert restored.total_iterations == original.total_iterations
        assert restored.completed_iterations == original.completed_iterations

    def test_from_dict_with_execution_results(self):
        er = _make_execution_result()
        original = ResearchCampaignResult(
            campaign_id="test",
            created_at=datetime.now(timezone.utc),
            prompt="p",
            total_iterations=1,
            completed_iterations=1,
            failed_iterations=0,
            best_result=er,
            top_results=[er],
            average_score=60.0,
            average_sharpe=0.5,
        )
        d = original.to_dict()
        restored = ResearchCampaignResult.from_dict(d)
        assert restored.best_result is not None
        assert len(restored.top_results) == 1
