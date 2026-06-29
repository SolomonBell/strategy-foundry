"""Tests proving run-ai-experiment and run-ai-batch wire StrategyExecutabilityValidator.

Tests call cmd_run_ai_experiment and cmd_run_ai_batch directly (not via
subprocess) with a minimal argparse.Namespace and patched pipeline helpers.
Patching strategy: intercept AIStrategyGenerationService.__init__ to capture
the executability_validator kwarg, and short-circuit AIResearchPipeline.run to
avoid any real LLM or backtest execution.

No real Claude calls.  No real LEAN/Docker calls.
"""

from __future__ import annotations

import argparse
import json
from unittest.mock import MagicMock, patch

from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
from src.llm.ai_research_pipeline import AIResearchPipelineResult
from src.llm.ai_strategy_service import AIStrategyGenerationResult, AIStrategyGenerationService
from src.llm.contracts import HypothesisPromptInput, HypothesisPromptOutput, StrategyGenerationOutput
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.strategy_candidate_validator import StrategyCandidateValidationResult
from src.llm.task_service import LLMTaskService
from src.strategy.executability_validator import StrategyExecutabilityValidator


# ---------------------------------------------------------------------------
# Minimal JSON fixtures
# ---------------------------------------------------------------------------

_VALID_HYPOTHESIS_JSON = json.dumps({
    "hypothesis": "SMA crossover predicts returns",
    "rationale": "Trend following edge",
    "expected_edge": "Momentum premium",
    "risks": ["whipsaw in ranging markets"],
})

_EXECUTABLE_SMA_JSON = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-wiring-test",
        "name": "sma-crossover-v1",
        "description": "SMA 50/200 golden cross.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when the 50-day SMA crosses above the 200-day SMA.",
        "exit_rules": "Sell when the 50-day SMA crosses below the 200-day SMA.",
        "position_sizing": "Full position, 100%.",
        "max_position_pct": 1.0,
        "stop_loss_pct": None,
        "signals": [
            {"name": "sma_50", "description": "50-day SMA", "lookback": 50},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": [],
    "risks": [],
})

_MIXED_SIGNALS_JSON = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-wiring-test",
        "name": "mixed-signals-v1",
        "description": "Mixed family strategy.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": (
            "Enter long when the 252-day return is positive "
            "and price is above sma_200."
        ),
        "exit_rules": (
            "Exit when the 252-day return is non-positive "
            "or price is below sma_200."
        ),
        "position_sizing": "Full position, 100%.",
        "max_position_pct": 1.0,
        "stop_loss_pct": None,
        "signals": [
            {"name": "momentum_252", "description": "252-day momentum", "lookback": 252},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": [],
    "risks": [],
})


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


class _SequenceProvider(LLMProvider):
    """Returns responses from a list; the last entry repeats."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._call_count = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return LLMResponse(content=self._responses[idx], model="sequence")

    @property
    def call_count(self) -> int:
        return self._call_count


def _minimal_corpus_file(tmp_path) -> str:
    """Write a minimal ResearchCorpus JSON and return its path as a string."""
    corpus = {
        "documents": [
            {
                "id": "doc-wiring-001",
                "title": "Wiring test document",
                "document_type": "academic_paper",
                "source": "manual",
                "content": "SMA crossover strategies exhibit momentum-like behaviour.",
                "symbols": ["SPY"],
                "tags": [],
            }
        ]
    }
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus))
    return str(path)


def _experiment_args(corpus_path: str, **overrides) -> argparse.Namespace:
    """Build a minimal argparse.Namespace for cmd_run_ai_experiment."""
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model=None,
        backtest_mode="simulated",
        workspace_dir=None,
        benchmark_symbol=None,
        benchmark_return=None,
        output=None,
        output_spec=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _batch_args(corpus_path: str, **overrides) -> argparse.Namespace:
    """Build a minimal argparse.Namespace for cmd_run_ai_batch."""
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model=None,
        backtest_mode="simulated",
        workspace_dir=None,
        benchmark_symbol=None,
        benchmark_return=None,
        count=1,
        output=None,
        output_dir=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_invalid_pipeline_result() -> AIResearchPipelineResult:
    """Return a stub AIResearchPipelineResult that is invalid (no spec)."""
    hyp_prompt_input = HypothesisPromptInput(research_context="test")
    hyp_output = HypothesisPromptOutput(
        hypothesis="test hypothesis",
        rationale="test rationale",
        expected_edge="test edge",
        risks=[],
    )
    hyp_result = AIHypothesisGenerationResult(
        prompt_input=hyp_prompt_input,
        hypothesis_output=hyp_output,
        source_document_ids=[],
        warnings=[],
    )
    strat_output = StrategyGenerationOutput(strategy_spec_candidate={})
    strat_validation = StrategyCandidateValidationResult(
        valid=False,
        errors=["Wiring test: strategy invalid"],
        warnings=[],
        strategy_spec=None,
    )
    strat_result = AIStrategyGenerationResult(
        llm_output=strat_output,
        validation_result=strat_validation,
        strategy_spec=None,
        errors=["Wiring test: strategy invalid"],
        warnings=[],
    )
    return AIResearchPipelineResult(
        hypothesis_result=hyp_result,
        strategy_result=strat_result,
        strategy_spec=None,
        errors=["Wiring test: strategy invalid"],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Wiring proof — run-ai-experiment
# ---------------------------------------------------------------------------


def test_run_ai_experiment_wires_executability_validator(tmp_path):
    """cmd_run_ai_experiment passes StrategyExecutabilityValidator to the service."""
    from src.cli import cmd_run_ai_experiment

    captured: dict = {}
    original_init = AIStrategyGenerationService.__init__

    def _spy_init(
        self,
        task_service,
        validator=None,
        executability_validator=None,
        max_executability_retries=1,
    ):
        captured["executability_validator"] = executability_validator
        original_init(self, task_service, validator, executability_validator, max_executability_retries)

    fake_pipeline_result = _make_invalid_pipeline_result()

    with patch.object(AIStrategyGenerationService, "__init__", _spy_init):
        with patch(
            "src.llm.ai_research_pipeline.AIResearchPipeline.run",
            return_value=fake_pipeline_result,
        ):
            args = _experiment_args(_minimal_corpus_file(tmp_path))
            cmd_run_ai_experiment(args)

    assert "executability_validator" in captured
    assert isinstance(captured["executability_validator"], StrategyExecutabilityValidator)


def test_run_ai_experiment_executability_validator_is_default_instance(tmp_path):
    """The wired executability_validator is a fresh StrategyExecutabilityValidator."""
    from src.cli import cmd_run_ai_experiment

    captured: dict = {}
    original_init = AIStrategyGenerationService.__init__

    def _spy_init(self, task_service, validator=None, executability_validator=None, max_executability_retries=1):
        captured["ev"] = executability_validator
        original_init(self, task_service, validator, executability_validator, max_executability_retries)

    with patch.object(AIStrategyGenerationService, "__init__", _spy_init):
        with patch(
            "src.llm.ai_research_pipeline.AIResearchPipeline.run",
            return_value=_make_invalid_pipeline_result(),
        ):
            cmd_run_ai_experiment(_experiment_args(_minimal_corpus_file(tmp_path)))

    ev = captured.get("ev")
    assert ev is not None
    assert type(ev) is StrategyExecutabilityValidator


# ---------------------------------------------------------------------------
# Wiring proof — run-ai-batch
# ---------------------------------------------------------------------------


def test_run_ai_batch_wires_executability_validator(tmp_path):
    """cmd_run_ai_batch passes StrategyExecutabilityValidator to the service."""
    from src.cli import cmd_run_ai_batch

    captured: dict = {}
    original_init = AIStrategyGenerationService.__init__

    def _spy_init(self, task_service, validator=None, executability_validator=None, max_executability_retries=1):
        captured["executability_validator"] = executability_validator
        original_init(self, task_service, validator, executability_validator, max_executability_retries)

    with patch.object(AIStrategyGenerationService, "__init__", _spy_init):
        with patch(
            "src.llm.ai_research_pipeline.AIResearchPipeline.run",
            return_value=_make_invalid_pipeline_result(),
        ):
            args = _batch_args(_minimal_corpus_file(tmp_path))
            cmd_run_ai_batch(args)

    assert "executability_validator" in captured
    assert isinstance(captured["executability_validator"], StrategyExecutabilityValidator)


def test_run_ai_batch_executability_validator_is_default_instance(tmp_path):
    """The wired executability_validator in run-ai-batch is a fresh StrategyExecutabilityValidator."""
    from src.cli import cmd_run_ai_batch

    captured: dict = {}
    original_init = AIStrategyGenerationService.__init__

    def _spy_init(self, task_service, validator=None, executability_validator=None, max_executability_retries=1):
        captured["ev"] = executability_validator
        original_init(self, task_service, validator, executability_validator, max_executability_retries)

    with patch.object(AIStrategyGenerationService, "__init__", _spy_init):
        with patch(
            "src.llm.ai_research_pipeline.AIResearchPipeline.run",
            return_value=_make_invalid_pipeline_result(),
        ):
            cmd_run_ai_batch(_batch_args(_minimal_corpus_file(tmp_path)))

    ev = captured.get("ev")
    assert ev is not None
    assert type(ev) is StrategyExecutabilityValidator


# ---------------------------------------------------------------------------
# Behavioral proof — mixed-family retried before backtest
# ---------------------------------------------------------------------------


def test_mixed_family_retried_before_backtest(tmp_path):
    """Mixed-family first candidate triggers retry; backtest sees the corrected spec."""
    from src.experiments.experiment_runner import ExperimentRunner
    from src.llm.ai_experiment_runner import AIExperimentRunner
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_pipeline import AIResearchPipeline

    # The hypothesis service gets call 1 (hypothesis); strategy service gets
    # calls 2 (initial, mixed) and 3 (retry, executable) from the same provider.
    provider = _SequenceProvider([
        _VALID_HYPOTHESIS_JSON,   # call 1 — hypothesis generation
        _MIXED_SIGNALS_JSON,       # call 2 — strategy generation (fails exec)
        _EXECUTABLE_SMA_JSON,      # call 3 — retry (executable)
    ])
    task_service = LLMTaskService(provider=provider)

    backtest_spy = MagicMock()
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    backtest_spy.run.return_value = BacktestExecutionResult(
        engine_name="spy",
        strategy_name="sma-crossover-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 5.0,
            "cagr_pct": 8.0,
            "sharpe_ratio": 0.9,
            "max_drawdown_pct": 15.0,
            "net_profit_pct": 40.0,
        },
        warnings=[],
    )

    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(task_service=task_service),
        strategy_service=AIStrategyGenerationService(
            task_service=task_service,
            executability_validator=StrategyExecutabilityValidator(),
        ),
    )
    from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
    corpus = ResearchCorpus()
    corpus.add(ResearchDocument(
        title="Test",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="manual",
        content="SMA crossover works.",
    ))

    ai_runner = AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=ExperimentRunner(backtest_runner=backtest_spy),
    )
    result = ai_runner.run(corpus, universe=["SPY"])

    # Retry succeeded: result is valid, backtest was called
    assert result.valid is True
    assert result.strategy_spec is not None
    assert result.strategy_spec.name == "sma-crossover-v1"
    # Backtest was called exactly once (not with the mixed spec)
    assert backtest_spy.run.call_count == 1
    # Provider was called 3 times: hypothesis + initial strategy + retry
    assert provider.call_count == 3


def test_mixed_family_backtest_called_with_executable_spec(tmp_path):
    """When retry succeeds, backtest receives the retried (executable) spec, not the mixed one."""
    from src.experiments.experiment_runner import ExperimentRunner
    from src.llm.ai_experiment_runner import AIExperimentRunner
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_pipeline import AIResearchPipeline
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus

    provider = _SequenceProvider([
        _VALID_HYPOTHESIS_JSON,
        _MIXED_SIGNALS_JSON,
        _EXECUTABLE_SMA_JSON,
    ])
    task_service = LLMTaskService(provider=provider)

    backtest_spy = MagicMock()
    backtest_spy.run.return_value = BacktestExecutionResult(
        engine_name="spy",
        strategy_name="sma-crossover-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 5.0,
            "cagr_pct": 8.0,
            "sharpe_ratio": 0.9,
            "max_drawdown_pct": 15.0,
            "net_profit_pct": 40.0,
        },
        warnings=[],
    )

    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(task_service=task_service),
        strategy_service=AIStrategyGenerationService(
            task_service=task_service,
            executability_validator=StrategyExecutabilityValidator(),
        ),
    )
    from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
    corpus = ResearchCorpus()
    corpus.add(ResearchDocument(
        title="Test",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="manual",
        content="SMA crossover works.",
    ))

    ai_runner = AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=ExperimentRunner(backtest_runner=backtest_spy),
    )
    ai_runner.run(corpus, universe=["SPY"])

    # Backtest received the executable spec (from retry), not the mixed one
    called_spec = backtest_spy.run.call_args[0][0]
    assert called_spec.name == "sma-crossover-v1"
    assert not any(s.name == "momentum_252" and any(
        sig.name == "sma_200" for sig in called_spec.signals
    ) for s in called_spec.signals), "Backtest must not receive mixed-family spec"


# ---------------------------------------------------------------------------
# Behavioral proof — invalid after retry exits cleanly
# ---------------------------------------------------------------------------


def test_invalid_after_retry_exits_cleanly(tmp_path):
    """When both attempts produce non-executable specs, AIExperimentRunner returns invalid without crashing."""
    from src.experiments.experiment_runner import ExperimentRunner
    from src.llm.ai_experiment_runner import AIExperimentRunner
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_pipeline import AIResearchPipeline

    # Both strategy attempts are non-executable (mixed signals)
    provider = _SequenceProvider([
        _VALID_HYPOTHESIS_JSON,
        _MIXED_SIGNALS_JSON,   # initial attempt — fails exec
        _MIXED_SIGNALS_JSON,   # retry attempt — also fails exec
    ])
    task_service = LLMTaskService(provider=provider)

    backtest_spy = MagicMock()

    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(task_service=task_service),
        strategy_service=AIStrategyGenerationService(
            task_service=task_service,
            executability_validator=StrategyExecutabilityValidator(),
        ),
    )
    from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
    corpus = ResearchCorpus()
    corpus.add(ResearchDocument(
        title="Test",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="manual",
        content="SMA crossover works.",
    ))

    ai_runner = AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=ExperimentRunner(backtest_runner=backtest_spy),
    )
    result = ai_runner.run(corpus, universe=["SPY"])

    # Invalid after retry: no exception raised, structured errors returned
    assert result.valid is False
    assert result.strategy_spec is None
    assert len(result.errors) > 0
    # Backtest never called
    assert backtest_spy.run.call_count == 0


def test_invalid_after_retry_errors_preserved(tmp_path):
    """Errors from both initial and retry executability failures are present in the result."""
    from src.llm.ai_experiment_runner import AIExperimentRunner
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_pipeline import AIResearchPipeline

    provider = _SequenceProvider([
        _VALID_HYPOTHESIS_JSON,
        _MIXED_SIGNALS_JSON,
        _MIXED_SIGNALS_JSON,
    ])
    task_service = LLMTaskService(provider=provider)

    pipeline = AIResearchPipeline(
        hypothesis_service=AIHypothesisService(task_service=task_service),
        strategy_service=AIStrategyGenerationService(
            task_service=task_service,
            executability_validator=StrategyExecutabilityValidator(),
        ),
    )
    from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
    corpus = ResearchCorpus()
    corpus.add(ResearchDocument(
        title="Test", document_type=ResearchDocumentType.ACADEMIC_PAPER, source="manual", content="Momentum works.",
    ))

    ai_runner = AIExperimentRunner(
        research_pipeline=pipeline,
        experiment_runner=MagicMock(),
    )
    result = ai_runner.run(corpus, universe=["SPY"])

    # Both error sets from AIStrategyGenerationService are threaded through the pipeline
    all_errors = " ".join(result.errors)
    assert "Initial candidate:" in all_errors
    assert "Retry candidate:" in all_errors


def test_invalid_after_retry_cli_experiment_exits_nonzero(tmp_path):
    """cmd_run_ai_experiment returns non-zero when strategy is invalid after retry."""
    from src.cli import cmd_run_ai_experiment

    # Patch pipeline.run to return an invalid (strategy-failed) result
    with patch(
        "src.llm.ai_research_pipeline.AIResearchPipeline.run",
        return_value=_make_invalid_pipeline_result(),
    ):
        args = _experiment_args(_minimal_corpus_file(tmp_path))
        exit_code = cmd_run_ai_experiment(args)

    assert exit_code == 1


def test_invalid_after_retry_cli_batch_completes_without_crash(tmp_path):
    """cmd_run_ai_batch completes without raising when all strategy generations fail."""
    from src.cli import cmd_run_ai_batch

    with patch(
        "src.llm.ai_research_pipeline.AIResearchPipeline.run",
        return_value=_make_invalid_pipeline_result(),
    ):
        args = _batch_args(_minimal_corpus_file(tmp_path))
        # Should not raise; may return 0 (batch always exits 0 even when all invalid)
        exit_code = cmd_run_ai_batch(args)

    assert isinstance(exit_code, int)
