"""Phase 20B Fix 4 — Replace anonymous _ScoringAdapter with proper ScoreProvider.

Tests that:
  A. DefaultScoreProvider exists, inherits from ScoreProvider, and delegates to ScoringEngine.
  B. _build_research_execution_service produces a service whose score_provider is a proper
     ScoreProvider instance (not just duck-typed).
  C. Benchmark params passed through CLI args are correctly forwarded to ScoringEngine.
"""

from __future__ import annotations

import argparse

import pytest


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        provider="mock",
        model="claude-sonnet-4-5",
        store_dir="data/research_pipeline_runs",
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        benchmark_symbol=None,
        benchmark_return=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Section A: DefaultScoreProvider class
# ---------------------------------------------------------------------------


class TestDefaultScoreProvider:
    def test_default_score_provider_exists(self):
        from src.orchestration.improvement_cycle import DefaultScoreProvider

        assert DefaultScoreProvider is not None

    def test_default_score_provider_inherits_from_score_provider(self):
        from src.pipeline.interfaces import ScoreProvider
        from src.orchestration.improvement_cycle import DefaultScoreProvider

        assert issubclass(DefaultScoreProvider, ScoreProvider)

    def test_default_score_provider_is_instantiable_with_no_args(self):
        from src.orchestration.improvement_cycle import DefaultScoreProvider

        provider = DefaultScoreProvider()
        assert provider is not None

    def test_default_score_provider_accepts_benchmark_params(self):
        from src.orchestration.improvement_cycle import DefaultScoreProvider

        provider = DefaultScoreProvider(benchmark_symbol="SPY", benchmark_return_pct=46.0)
        assert provider is not None


# ---------------------------------------------------------------------------
# Section B: _build_research_execution_service produces proper ScoreProvider
# ---------------------------------------------------------------------------


class TestBuildResearchExecutionService:
    def test_service_score_provider_is_score_provider_instance(self):
        from src.pipeline.interfaces import ScoreProvider
        from src.cli import _build_research_execution_service

        args = _make_args()
        service = _build_research_execution_service(args)
        assert isinstance(service._score_provider, ScoreProvider)

    def test_service_score_provider_is_not_anonymous_adapter(self):
        from src.cli import _build_research_execution_service

        args = _make_args()
        service = _build_research_execution_service(args)
        # The score_provider must NOT be an anonymous inner class
        provider_class_name = type(service._score_provider).__name__
        assert provider_class_name != "_ScoringAdapter"

    def test_service_score_provider_is_default_score_provider(self):
        from src.cli import _build_research_execution_service
        from src.orchestration.improvement_cycle import DefaultScoreProvider

        args = _make_args()
        service = _build_research_execution_service(args)
        assert isinstance(service._score_provider, DefaultScoreProvider)


# ---------------------------------------------------------------------------
# Section C: Benchmark params forwarded correctly
# ---------------------------------------------------------------------------


class TestBenchmarkParamForwarding:
    def test_benchmark_symbol_stored_in_score_provider(self):
        from src.cli import _build_research_execution_service

        args = _make_args(benchmark_symbol="QQQ")
        service = _build_research_execution_service(args)
        assert service._score_provider._benchmark_symbol == "QQQ"

    def test_benchmark_return_stored_in_score_provider(self):
        from src.cli import _build_research_execution_service

        args = _make_args(benchmark_return=46.0)
        service = _build_research_execution_service(args)
        assert service._score_provider._benchmark_return_pct == pytest.approx(46.0)

    def test_none_benchmark_params_default_to_none(self):
        from src.cli import _build_research_execution_service

        args = _make_args(benchmark_symbol=None, benchmark_return=None)
        service = _build_research_execution_service(args)
        assert service._score_provider._benchmark_symbol is None
        assert service._score_provider._benchmark_return_pct is None
