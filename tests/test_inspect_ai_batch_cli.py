"""Tests for the inspect-ai-batch CLI command.

All tests call cmd_inspect_ai_batch() directly (not via subprocess).
Batch result fixtures are built directly from data types, serialised to
temp JSON files — no network calls made.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cli import cmd_inspect_ai_batch
from src.llm.ai_batch_runner import AIBatchRunItem, AIBatchRunResult
from src.llm.ai_experiment_runner import AIExperimentRunResult
from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
from src.llm.ai_research_pipeline import AIResearchPipelineResult
from src.llm.ai_strategy_service import AIStrategyGenerationResult
from src.llm.contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    StrategyGenerationInput,
)
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.strategy_candidate_validator import StrategyCandidateValidator
from src.llm.task_service import LLMTaskService

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Strategy JSON fixture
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


# ---------------------------------------------------------------------------
# Fixture construction helpers (no v1 runner stack)
# ---------------------------------------------------------------------------


class _FixedStrategyProvider(LLMProvider):
    """Returns a fixed strategy JSON string for any LLM request."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=_VALID_STRATEGY_JSON, model="fixed")


def _build_hypothesis_result() -> AIHypothesisGenerationResult:
    return AIHypothesisGenerationResult(
        prompt_input=HypothesisPromptInput(research_context="momentum in large-cap equities"),
        hypothesis_output=HypothesisPromptOutput(
            hypothesis="Momentum in large-cap equities persists over 12-month lookback periods.",
            rationale="Academic literature supports time-series momentum.",
            expected_edge="Systematic exposure to 12-month winners captures momentum premium.",
            risks=["regime change may reverse momentum factor"],
        ),
        source_document_ids=[],
        warnings=[],
    )


def _build_strategy_result() -> AIStrategyGenerationResult:
    task_svc = LLMTaskService(provider=_FixedStrategyProvider())
    llm_output = task_svc.generate_strategy(StrategyGenerationInput(hypothesis="test"))
    validation = StrategyCandidateValidator().validate(llm_output)
    return AIStrategyGenerationResult(
        llm_output=llm_output,
        validation_result=validation,
        strategy_spec=validation.strategy_spec,
        errors=list(validation.errors),
        warnings=list(validation.warnings),
    )


def _build_experiment_result() -> AIExperimentRunResult:
    strat = _build_strategy_result()
    hyp = _build_hypothesis_result()
    pipeline = AIResearchPipelineResult(
        hypothesis_result=hyp,
        strategy_result=strat,
        strategy_spec=strat.strategy_spec,
        errors=[],
        warnings=[],
    )
    return AIExperimentRunResult(
        research_result=pipeline,
        experiment_result=None,
        strategy_spec=strat.strategy_spec,
        errors=[],
        warnings=[],
    )


def _write_valid_batch(tmp_path: Path, *, count: int = 1) -> Path:
    """Build a valid AIBatchRunResult and write it as JSON."""
    items = []
    for i in range(count):
        result = _build_experiment_result()
        item = AIBatchRunItem(
            index=i,
            result=result,
            valid=True,
            score=65.0,
            strategy_id=result.strategy_spec.id if result.strategy_spec else None,
            errors=[],
            warnings=[],
        )
        items.append(item)
    batch = AIBatchRunResult(
        items=items,
        valid_count=len(items),
        invalid_count=0,
        best_item=items[0] if items else None,
    )
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(batch.to_dict(), indent=2))
    return p


def _write_empty_batch(tmp_path: Path) -> Path:
    result = AIBatchRunResult(items=[], valid_count=0, invalid_count=0, best_item=None)
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(result.to_dict(), indent=2))
    return p


def _write_mixed_batch(tmp_path: Path) -> Path:
    """One valid item followed by one exception item."""
    valid_result = _build_experiment_result()
    valid_item = AIBatchRunItem(
        index=0,
        result=valid_result,
        valid=True,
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
    assert "0" in out
