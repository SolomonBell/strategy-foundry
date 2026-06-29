"""Tests for the inspect-ai-batch CLI command.

All tests call cmd_inspect_ai_batch() directly (not via subprocess).
Batch result fixtures are built by running the real AI stack with fixed
LLM providers, serialised to temp JSON files — no network calls made.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.cli import cmd_inspect_ai_batch
from src.core.models import StrategySpec
from src.experiments.experiment_runner import ExperimentRunner
from src.llm.ai_batch_runner import AIBatchResearchRunner, AIBatchRunItem, AIBatchRunResult
from src.llm.ai_experiment_runner import AIExperimentRunner
from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.ai_research_pipeline import AIResearchPipeline
from src.llm.ai_strategy_service import AIStrategyGenerationService
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.pipeline.interfaces import BacktestRunner
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Test-double infrastructure (same pattern as test_ai_batch_runner.py)
# ---------------------------------------------------------------------------

_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-inspect-cli-001",
        "name": "momentum-inspect-v1",
        "description": "CLI inspection test strategy.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight.",
        "max_position_pct": 0.20,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "momentum_12m", "description": "12-month return", "lookback": 252}
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "monthly",
    },
    "assumptions": [],
    "risks": [],
})


class _FixedStrategyProvider(LLMProvider):
    """Returns fixed hypothesis from MockLLMProvider, fixed strategy JSON."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        pt = request.metadata.get("prompt_type", "")
        if pt == "hypothesis_generation":
            return MockLLMProvider().complete(request)
        if pt == "strategy_generation":
            return LLMResponse(content=_VALID_STRATEGY_JSON, model="fixed")
        raise ValueError(f"Unknown prompt_type: {pt!r}")


class _FixedBacktestRunner(BacktestRunner):
    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return BacktestExecutionResult(
            engine_name="fake",
            strategy_name=spec.name,
            status=BacktestStatus.COMPLETED,
            metrics={
                "total_trades": 10.0,
                "cagr_pct": 8.0,
                "sharpe_ratio": 0.9,
                "max_drawdown_pct": 15.0,
                "net_profit_pct": 40.0,
            },
            warnings=[],
        )


def _default_corpus() -> ResearchCorpus:
    c = ResearchCorpus()
    c.add(ResearchDocument(
        title="Momentum Revisited",
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="arXiv:2301.00001",
        content="Momentum in large-cap equities.",
        symbols=["SPY"],
    ))
    return c


def _make_ai_runner() -> AIExperimentRunner:
    provider = _FixedStrategyProvider()
    return AIExperimentRunner(
        research_pipeline=AIResearchPipeline(
            hypothesis_service=AIHypothesisService(
                task_service=LLMTaskService(provider=MockLLMProvider())
            ),
            strategy_service=AIStrategyGenerationService(
                task_service=LLMTaskService(provider=provider)
            ),
        ),
        experiment_runner=ExperimentRunner(backtest_runner=_FixedBacktestRunner()),
    )


def _make_invalid_runner() -> AIExperimentRunner:
    mock = MockLLMProvider()
    return AIExperimentRunner(
        research_pipeline=AIResearchPipeline(
            hypothesis_service=AIHypothesisService(
                task_service=LLMTaskService(provider=mock)
            ),
            strategy_service=AIStrategyGenerationService(
                task_service=LLMTaskService(provider=mock)
            ),
        ),
        experiment_runner=ExperimentRunner(backtest_runner=_FixedBacktestRunner()),
    )


def _write_valid_batch(tmp_path: Path, *, count: int = 1) -> Path:
    """Build a real AIBatchRunResult with valid items and write it as JSON."""
    runner = AIBatchResearchRunner(ai_experiment_runner=_make_ai_runner())
    result = runner.run_batch(_default_corpus(), universe=["SPY"], count=count)
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(result.to_dict(), indent=2))
    return p


def _write_empty_batch(tmp_path: Path) -> Path:
    result = AIBatchRunResult(items=[], valid_count=0, invalid_count=0, best_item=None)
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(result.to_dict(), indent=2))
    return p


def _write_mixed_batch(tmp_path: Path) -> Path:
    """One valid item followed by one exception item."""
    valid_runner = _make_ai_runner()
    valid_result = valid_runner.run(_default_corpus(), universe=["SPY"])

    valid_item = AIBatchRunItem(
        index=0,
        result=valid_result,
        valid=valid_result.valid,
        score=65.0,
        strategy_id=valid_result.strategy_spec.id if valid_result.strategy_spec else None,
        errors=[],
        warnings=[],
    )
    exc_item = AIBatchRunItem(
        index=1,
        result=None,
        valid=False,
        score=None,
        strategy_id=None,
        errors=["Run 1 raised an exception: forced failure"],
        warnings=[],
    )
    batch = AIBatchRunResult(
        items=[valid_item, exc_item],
        valid_count=1,
        invalid_count=1,
        best_item=valid_item,
    )
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(batch.to_dict(), indent=2))
    return p


def _make_args(batch_result: str) -> argparse.Namespace:
    return argparse.Namespace(batch_result=batch_result)


# ---------------------------------------------------------------------------
# build_parser integration
# ---------------------------------------------------------------------------


def test_inspect_ai_batch_subcommand_registered(tmp_path):
    from src.cli import build_parser
    p = _write_valid_batch(tmp_path)
    parser = build_parser()
    args = parser.parse_args(["inspect-ai-batch", str(p)])
    assert args.command == "inspect-ai-batch"


def test_inspect_ai_batch_positional_arg_captured(tmp_path):
    from src.cli import build_parser
    p = _write_valid_batch(tmp_path)
    parser = build_parser()
    args = parser.parse_args(["inspect-ai-batch", str(p)])
    assert args.batch_result == str(p)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_missing_file_exits_nonzero(tmp_path):
    args = _make_args(str(tmp_path / "nonexistent.json"))
    rc = cmd_inspect_ai_batch(args)
    assert rc == 1


def test_missing_file_prints_error(tmp_path, capsys):
    args = _make_args(str(tmp_path / "nonexistent.json"))
    cmd_inspect_ai_batch(args)
    _, err = capsys.readouterr()
    assert "error" in err.lower()


def test_missing_file_mentions_not_found(tmp_path, capsys):
    args = _make_args(str(tmp_path / "nonexistent.json"))
    cmd_inspect_ai_batch(args)
    _, err = capsys.readouterr()
    assert "not found" in err.lower()


def test_invalid_json_exits_nonzero(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json")
    rc = cmd_inspect_ai_batch(_make_args(str(bad)))
    assert rc == 1


def test_invalid_json_prints_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json")
    cmd_inspect_ai_batch(_make_args(str(bad)))
    _, err = capsys.readouterr()
    assert "error" in err.lower()


# ---------------------------------------------------------------------------
# Valid batch output
# ---------------------------------------------------------------------------


def test_valid_batch_exits_zero(tmp_path):
    p = _write_valid_batch(tmp_path)
    rc = cmd_inspect_ai_batch(_make_args(str(p)))
    assert rc == 0


def test_valid_batch_prints_ai_batch_inspection(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "AI Batch Inspection" in out


def test_valid_batch_prints_diversity_analysis(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "Diversity Analysis" in out


def test_valid_batch_prints_diversity_assessment(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "Diversity Assessment" in out


def test_valid_batch_prints_strategy_name(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "momentum-inspect-v1" in out


def test_valid_batch_prints_valid_count(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "Valid" in out


def test_valid_batch_prints_reasoning(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "Reasoning" in out


def test_valid_batch_prints_level(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert any(level in out for level in ("HIGH", "MEDIUM", "LOW"))


def test_valid_batch_prints_universe(tmp_path, capsys):
    p = _write_valid_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "SPY" in out


# ---------------------------------------------------------------------------
# Mixed batch (valid + exception item)
# ---------------------------------------------------------------------------


def test_mixed_batch_exits_zero(tmp_path):
    p = _write_mixed_batch(tmp_path)
    rc = cmd_inspect_ai_batch(_make_args(str(p)))
    assert rc == 0


def test_mixed_batch_prints_invalid_row(tmp_path, capsys):
    p = _write_mixed_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "(invalid)" in out


def test_mixed_batch_prints_both_rows(tmp_path, capsys):
    p = _write_mixed_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "Valid" in out
    assert "NO" in out


# ---------------------------------------------------------------------------
# Empty batch
# ---------------------------------------------------------------------------


def test_empty_batch_exits_zero(tmp_path):
    p = _write_empty_batch(tmp_path)
    rc = cmd_inspect_ai_batch(_make_args(str(p)))
    assert rc == 0


def test_empty_batch_prints_low_assessment(tmp_path, capsys):
    p = _write_empty_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    assert "LOW" in out


def test_empty_batch_prints_zero_valid(tmp_path, capsys):
    p = _write_empty_batch(tmp_path)
    cmd_inspect_ai_batch(_make_args(str(p)))
    out, _ = capsys.readouterr()
    # "Valid:  0" or "0" in valid line
    assert "0" in out
