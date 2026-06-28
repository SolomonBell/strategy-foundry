"""Tests for src/llm/ai_research_pipeline.py — AIResearchPipeline.

Tests verify:
  - full pipeline: ResearchCorpus → hypothesis → strategy → AIResearchPipelineResult
  - valid property reflects strategy validation outcome
  - hypothesis output is forwarded into StrategyGenerationInput
  - universe and constraints are forwarded through both stages
  - warnings from hypothesis and strategy stages are combined in order
  - corpus data-quality warnings are preserved in the pipeline result
  - strategy validation warnings are preserved in the pipeline result
  - serialization round-trip is stable
  - repeated runs are deterministic with fixed providers
  - the pipeline works with any LLMProvider through the injected services
"""

from __future__ import annotations

import json

from src.core.models import StrategySpec
from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.ai_research_pipeline import AIResearchPipeline, AIResearchPipelineResult
from src.llm.ai_strategy_service import AIStrategyGenerationResult, AIStrategyGenerationService
from src.llm.contracts import StrategyGenerationInput
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType


# ---------------------------------------------------------------------------
# JSON fixtures — strategy layer
# ---------------------------------------------------------------------------

_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "momentum-v1",
        "description": "A momentum strategy based on 12-month returns.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight, max 5% per position.",
        "max_position_pct": 0.05,
        "stop_loss_pct": -0.10,
        "signals": [{"name": "momentum", "description": "12-month return", "lookback": 252}],
        "benchmark": "SPY",
    },
    "assumptions": ["daily data available"],
    "risks": ["regime change may affect results"],
})

_WARNINGS_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "no-signals-v1",
        "description": "A strategy with no signals and no stop loss.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy on the open.",
        "exit_rules": "Sell at end of month.",
        "position_sizing": "100% cash.",
        "max_position_pct": 0.10,
        # No stop_loss_pct, no signals → StrategyCandidateValidator adds warnings
    },
    "assumptions": [],
    "risks": [],
})


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _FixedProvider(LLMProvider):
    """Returns a fixed content string for any request, regardless of prompt_type."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


class _SpyStrategyService:
    """Wraps AIStrategyGenerationService and records every StrategyGenerationInput."""

    def __init__(self, inner: AIStrategyGenerationService) -> None:
        self._inner = inner
        self.received_inputs: list[StrategyGenerationInput] = []

    def generate_strategy(self, inp: StrategyGenerationInput) -> AIStrategyGenerationResult:
        self.received_inputs.append(inp)
        return self._inner.generate_strategy(inp)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _mock_hypothesis_service() -> AIHypothesisService:
    return AIHypothesisService(task_service=LLMTaskService(provider=MockLLMProvider()))


def _valid_strategy_service() -> AIStrategyGenerationService:
    provider = _FixedProvider(_VALID_STRATEGY_JSON)
    return AIStrategyGenerationService(task_service=LLMTaskService(provider=provider))


def _warnings_strategy_service() -> AIStrategyGenerationService:
    provider = _FixedProvider(_WARNINGS_STRATEGY_JSON)
    return AIStrategyGenerationService(task_service=LLMTaskService(provider=provider))


def _mock_strategy_service() -> AIStrategyGenerationService:
    return AIStrategyGenerationService(task_service=LLMTaskService(provider=MockLLMProvider()))


def _mock_pipeline() -> AIResearchPipeline:
    """Both services use MockLLMProvider — strategy candidate is incomplete → invalid."""
    return AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_mock_strategy_service(),
    )


def _valid_pipeline() -> AIResearchPipeline:
    """Mock hypothesis service + valid strategy provider → pipeline produces StrategySpec."""
    return AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_valid_strategy_service(),
    )


def _warnings_pipeline() -> AIResearchPipeline:
    """Mock hypothesis service + warned strategy provider → valid but has warnings."""
    return AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_warnings_strategy_service(),
    )


def _default_corpus() -> ResearchCorpus:
    c = ResearchCorpus()
    c.add(ResearchDocument(
        title="Momentum Revisited",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="arXiv:2301.00001",
        content="This paper examines momentum strategies in large-cap equities.",
        symbols=["SPY", "QQQ"],
    ))
    return c


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — construction and types
# ---------------------------------------------------------------------------


def test_pipeline_returns_result_type():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIResearchPipelineResult)


def test_result_stores_hypothesis_result():
    from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.hypothesis_result, AIHypothesisGenerationResult)


def test_result_stores_strategy_result():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.strategy_result, AIStrategyGenerationResult)


def test_result_errors_is_list():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.errors, list)


def test_result_warnings_is_list():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — valid property
# ---------------------------------------------------------------------------


def test_valid_false_with_mock_strategy():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.valid is False


def test_valid_true_with_valid_strategy():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.valid is True


def test_valid_matches_strategy_result():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.valid == result.strategy_result.valid


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — strategy_spec
# ---------------------------------------------------------------------------


def test_strategy_spec_is_none_when_invalid():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.strategy_spec is None


def test_strategy_spec_is_strategy_spec_when_valid():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.strategy_spec, StrategySpec)


def test_strategy_spec_name_matches_fixture():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.strategy_spec.name == "momentum-v1"


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — errors
# ---------------------------------------------------------------------------


def test_errors_present_when_invalid():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert len(result.errors) > 0


def test_errors_empty_when_valid():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.errors == []


def test_errors_are_strings():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert all(isinstance(e, str) for e in result.errors)


# ---------------------------------------------------------------------------
# Pipeline data-flow — hypothesis output forwarded into strategy input
# ---------------------------------------------------------------------------


def test_hypothesis_text_forwarded_to_strategy_service():
    spy = _SpyStrategyService(_valid_strategy_service())
    pipeline = AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=spy,  # type: ignore[arg-type]
    )
    result = pipeline.run(_default_corpus(), universe=["SPY"])
    assert len(spy.received_inputs) == 1
    # The hypothesis string from mock comes from MockLLMProvider canned response.
    assert spy.received_inputs[0].hypothesis == result.hypothesis_result.hypothesis_output.hypothesis


def test_universe_forwarded_to_strategy_input():
    spy = _SpyStrategyService(_valid_strategy_service())
    pipeline = AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=spy,  # type: ignore[arg-type]
    )
    pipeline.run(_default_corpus(), universe=["SPY", "QQQ", "IWM"])
    assert spy.received_inputs[0].universe == ["SPY", "QQQ", "IWM"]


def test_constraints_forwarded_to_strategy_input():
    spy = _SpyStrategyService(_valid_strategy_service())
    pipeline = AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=spy,  # type: ignore[arg-type]
    )
    pipeline.run(_default_corpus(), universe=["SPY"], constraints={"max_drawdown": -0.15})
    assert spy.received_inputs[0].constraints == {"max_drawdown": -0.15}


def test_none_constraints_defaults_to_empty_dict_in_strategy_input():
    spy = _SpyStrategyService(_valid_strategy_service())
    pipeline = AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=spy,  # type: ignore[arg-type]
    )
    pipeline.run(_default_corpus(), universe=["SPY"], constraints=None)
    assert spy.received_inputs[0].constraints == {}


def test_prior_failures_forwarded_to_hypothesis_service():
    # The hypothesis_result should embed the prior_failures that were passed.
    result = _valid_pipeline().run(
        _default_corpus(),
        universe=["SPY"],
        prior_failures=["SMA crossover failed OOS"],
    )
    assert result.hypothesis_result.prompt_input.prior_failures == ["SMA crossover failed OOS"]


def test_none_prior_failures_defaults_to_empty_list():
    result = _valid_pipeline().run(
        _default_corpus(), universe=["SPY"], prior_failures=None
    )
    assert result.hypothesis_result.prompt_input.prior_failures == []


# ---------------------------------------------------------------------------
# Warnings — combined from both stages
# ---------------------------------------------------------------------------


def test_no_warnings_for_clean_run():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.warnings == []


def test_strategy_validation_warnings_present_in_pipeline_result():
    result = _warnings_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.valid is True
    assert len(result.warnings) > 0


def test_strategy_warnings_match_strategy_result_warnings():
    result = _warnings_pipeline().run(_default_corpus(), universe=["SPY"])
    # All strategy-level warnings must appear in the pipeline warnings.
    for w in result.strategy_result.warnings:
        assert w in result.warnings


def test_corpus_data_quality_warning_in_pipeline_result():
    doc = ResearchDocument(
        title="Empty Doc",
        document_type=ResearchDocumentType.NEWS,
        source="internal",
        content="",
    )
    corpus = ResearchCorpus()
    corpus.add(doc)
    result = _valid_pipeline().run(corpus, universe=["SPY"])
    assert any("empty content" in w.lower() for w in result.warnings)


def test_empty_corpus_warning_in_pipeline_result():
    result = _valid_pipeline().run(ResearchCorpus(), universe=["SPY"])
    assert any("empty" in w.lower() for w in result.warnings)


def test_hypothesis_warnings_appear_before_strategy_warnings():
    """Hypothesis-stage warnings must precede strategy-stage warnings in combined list."""
    doc = ResearchDocument(
        title="Empty Doc",
        document_type=ResearchDocumentType.NEWS,
        source="internal",
        content="",
    )
    corpus = ResearchCorpus()
    corpus.add(doc)
    result = _warnings_pipeline().run(corpus, universe=["SPY"])
    hyp_warnings = result.hypothesis_result.warnings
    strat_warnings = result.strategy_result.warnings
    assert result.warnings == hyp_warnings + strat_warnings


def test_combined_warnings_count():
    """When both stages produce warnings, pipeline result has warnings from both."""
    doc = ResearchDocument(
        title="Empty Doc",
        document_type=ResearchDocumentType.NEWS,
        source="internal",
        content="",
    )
    corpus = ResearchCorpus()
    corpus.add(doc)
    result = _warnings_pipeline().run(corpus, universe=["SPY"])
    expected = (
        len(result.hypothesis_result.warnings) + len(result.strategy_result.warnings)
    )
    assert len(result.warnings) == expected


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_keys():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    d = result.to_dict()
    for key in ("hypothesis_result", "strategy_result", "strategy_spec", "errors", "warnings"):
        assert key in d, f"Missing key: {key}"


def test_to_dict_hypothesis_result_is_dict():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["hypothesis_result"], dict)


def test_to_dict_strategy_result_is_dict():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["strategy_result"], dict)


def test_to_dict_strategy_spec_is_dict_when_valid():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["strategy_spec"], dict)


def test_to_dict_strategy_spec_is_none_when_invalid():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert result.to_dict()["strategy_spec"] is None


def test_to_dict_errors_is_list():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["errors"], list)


def test_to_dict_warnings_is_list():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["warnings"], list)


# ---------------------------------------------------------------------------
# AIResearchPipelineResult — from_dict round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_valid():
    original = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert restored.valid is True
    assert restored.strategy_spec is not None
    assert restored.errors == []


def test_from_dict_round_trip_invalid():
    original = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert restored.valid is False
    assert restored.strategy_spec is None
    assert len(restored.errors) > 0


def test_from_dict_round_trip_preserves_hypothesis():
    original = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert (
        restored.hypothesis_result.hypothesis_output.hypothesis
        == original.hypothesis_result.hypothesis_output.hypothesis
    )


def test_from_dict_round_trip_preserves_strategy_spec_name():
    original = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert restored.strategy_spec.name == original.strategy_spec.name


def test_from_dict_round_trip_preserves_warnings():
    doc = ResearchDocument(
        title="Empty",
        document_type=ResearchDocumentType.NEWS,
        source="internal",
        content="",
    )
    corpus = ResearchCorpus()
    corpus.add(doc)
    original = _warnings_pipeline().run(corpus, universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert restored.warnings == original.warnings


def test_from_dict_round_trip_preserves_errors():
    original = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    restored = AIResearchPipelineResult.from_dict(original.to_dict())
    assert restored.errors == original.errors


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_valid_runs():
    pipeline = _valid_pipeline()
    corpus = _default_corpus()
    r1 = pipeline.run(corpus, universe=["SPY"])
    r2 = pipeline.run(corpus, universe=["SPY"])
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors
    assert r1.warnings == r2.warnings
    assert r1.strategy_spec.name == r2.strategy_spec.name


def test_deterministic_invalid_runs():
    pipeline = _mock_pipeline()
    corpus = _default_corpus()
    r1 = pipeline.run(corpus, universe=["SPY"])
    r2 = pipeline.run(corpus, universe=["SPY"])
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors


def test_deterministic_hypothesis_text():
    pipeline = _valid_pipeline()
    corpus = _default_corpus()
    r1 = pipeline.run(corpus, universe=["SPY"])
    r2 = pipeline.run(corpus, universe=["SPY"])
    assert (
        r1.hypothesis_result.hypothesis_output.hypothesis
        == r2.hypothesis_result.hypothesis_output.hypothesis
    )


# ---------------------------------------------------------------------------
# Provider-agnostic behavior
# ---------------------------------------------------------------------------


def test_works_with_mock_provider_for_both_services():
    result = _mock_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIResearchPipelineResult)


def test_works_with_fixed_provider_for_strategy():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIResearchPipelineResult)
    assert result.valid is True


def test_pipeline_can_be_constructed():
    pipeline = AIResearchPipeline(
        hypothesis_service=_mock_hypothesis_service(),
        strategy_service=_valid_strategy_service(),
    )
    assert pipeline is not None


def test_strategy_result_embedded_in_pipeline_result():
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.strategy_result, AIStrategyGenerationResult)
    assert result.strategy_result.valid is True


def test_hypothesis_result_embedded_in_pipeline_result():
    from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
    result = _valid_pipeline().run(_default_corpus(), universe=["SPY"])
    assert isinstance(result.hypothesis_result, AIHypothesisGenerationResult)


# ---------------------------------------------------------------------------
# Input mutation safety
# ---------------------------------------------------------------------------


def test_universe_not_mutated_by_pipeline():
    u = ["SPY", "GLD"]
    _valid_pipeline().run(_default_corpus(), universe=u)
    assert u == ["SPY", "GLD"]


def test_constraints_not_mutated_by_pipeline():
    c = {"max_drawdown": -0.20}
    _valid_pipeline().run(_default_corpus(), universe=["SPY"], constraints=c)
    assert c == {"max_drawdown": -0.20}
