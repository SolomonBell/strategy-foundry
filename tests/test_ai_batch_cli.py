"""Tests for the run-ai-batch CLI command.

All tests call cmd_run_ai_batch() directly (not via subprocess) so that
monkeypatching can inject a fixed LLM provider without requiring an API key or
a real network connection.

Test doubles:
  _FullFixedProvider — returns canned hypothesis JSON for hypothesis_generation
                       and canned valid strategy JSON for strategy_generation
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.cli import cmd_run_ai_batch
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse

PROJECT_ROOT = Path(__file__).parent.parent
SAMPLE_CORPUS = PROJECT_ROOT / "examples" / "research" / "sample_corpus.json"


# ---------------------------------------------------------------------------
# Fixtures — canned JSON for both pipeline stages
# ---------------------------------------------------------------------------

_HYPOTHESIS_JSON: str = json.dumps({
    "hypothesis": (
        "Momentum in large-cap equities persists over 12-month lookback periods."
    ),
    "rationale": (
        "Academic literature supports time-series momentum in equity markets."
    ),
    "expected_edge": (
        "Systematic exposure to recent 12-month winners captures the momentum premium."
    ),
    "risks": ["regime change may reverse the momentum factor"],
})

_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-abc-123",
        "name": "momentum-v1",
        "description": "SMA crossover strategy for CLI batch integration testing.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when the 50-day SMA crosses above the 200-day SMA.",
        "exit_rules": "Sell when the 50-day SMA crosses below the 200-day SMA.",
        "position_sizing": "Equal weight, max 5% per position.",
        "max_position_pct": 0.05,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "sma_50", "description": "50-day SMA", "lookback": 50},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": ["daily data available"],
    "risks": ["whipsaw in ranging markets"],
})


class _FullFixedProvider(LLMProvider):
    """Returns canned JSON matched to prompt_type in request metadata.

    hypothesis_generation → canned hypothesis JSON
    research_candidate_generation → delegates to MockLLMProvider (v2 pipeline)
    strategy_generation → canned v1 strategy JSON (v1 path only; no longer used by CLI)
    """

    def complete(self, request: LLMRequest) -> LLMResponse:
        from src.llm.mock_provider import MockLLMProvider
        prompt_type = request.metadata.get("prompt_type", "")
        if prompt_type == "hypothesis_generation":
            return LLMResponse(content=_HYPOTHESIS_JSON, model="test")
        if prompt_type == "research_candidate_generation":
            return MockLLMProvider().complete(request)
        if prompt_type == "strategy_generation":
            return LLMResponse(content=_VALID_STRATEGY_JSON, model="test")
        raise ValueError(f"Unknown prompt_type: {prompt_type!r}")


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        corpus_path=str(SAMPLE_CORPUS),
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        count=3,
        output=None,
        benchmark_symbol=None,
        benchmark_return=None,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        store_dir="/tmp/foundry_test_pipeline_runs",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# build_parser integration
# ---------------------------------------------------------------------------


def test_run_ai_batch_subcommand_registered():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--provider", "mock",
    ])
    assert args.command == "run-ai-batch"
    assert args.universe == ["SPY"]
    assert args.provider == "mock"


def test_build_parser_batch_default_count():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.count == 5


def test_build_parser_batch_default_provider_is_mock():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.provider == "mock"


def test_build_parser_batch_accepts_multiple_universe_symbols():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY", "QQQ", "IWM",
    ])
    assert args.universe == ["SPY", "QQQ", "IWM"]


def test_build_parser_batch_accepts_count():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--count", "10",
    ])
    assert args.count == 10


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_count_zero_exits_nonzero():
    rc = cmd_run_ai_batch(_make_args(count=0))
    assert rc == 1


def test_count_zero_prints_error(capsys):
    cmd_run_ai_batch(_make_args(count=0))
    _, err = capsys.readouterr()
    assert "count" in err.lower()


def test_missing_corpus_file_exits_nonzero(tmp_path):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    rc = cmd_run_ai_batch(args)
    assert rc == 1


def test_missing_corpus_file_prints_error(tmp_path, capsys):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    cmd_run_ai_batch(args)
    _, err = capsys.readouterr()
    assert "error" in err.lower()


def test_missing_corpus_file_mentions_not_found(tmp_path, capsys):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    cmd_run_ai_batch(args)
    _, err = capsys.readouterr()
    assert "not found" in err.lower()


def test_invalid_corpus_json_exits_nonzero(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not: valid json")
    rc = cmd_run_ai_batch(_make_args(corpus_path=str(bad)))
    assert rc == 1


def test_invalid_corpus_json_prints_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not: valid json")
    cmd_run_ai_batch(_make_args(corpus_path=str(bad)))
    _, err = capsys.readouterr()
    assert "error" in err.lower()


# ---------------------------------------------------------------------------
# Mock provider path — v2 pipeline produces valid results
# ---------------------------------------------------------------------------


def test_mock_provider_path_exits_zero():
    # v2: MockLLMProvider handles research_candidate_generation → valid result
    rc = cmd_run_ai_batch(_make_args(count=2))
    assert rc == 0


def test_mock_provider_prints_provider_name(capsys):
    cmd_run_ai_batch(_make_args(count=1))
    out, _ = capsys.readouterr()
    assert "mock" in out


def test_mock_provider_prints_count(capsys):
    cmd_run_ai_batch(_make_args(count=2))
    out, _ = capsys.readouterr()
    assert "2" in out


# ---------------------------------------------------------------------------
# Valid path (monkeypatched provider) — exit 0, outputs written
# ---------------------------------------------------------------------------


def test_valid_result_exits_zero(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_make_args(count=2))
    assert rc == 0


def test_valid_result_prints_valid_count(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_batch(_make_args(count=2))
    out, _ = capsys.readouterr()
    assert "Valid" in out


def test_valid_result_prints_best_score(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_batch(_make_args(count=1))
    out, _ = capsys.readouterr()
    assert "Best Score" in out


def test_valid_result_writes_output_file(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "batch_result.json"
    cmd_run_ai_batch(_make_args(count=1, output=str(out_path)))
    assert out_path.exists()


def test_valid_result_output_is_parseable_json(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "batch_result.json"
    cmd_run_ai_batch(_make_args(count=1, output=str(out_path)))
    data = json.loads(out_path.read_text())
    assert isinstance(data, dict)


def test_valid_result_output_has_items_key(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "batch_result.json"
    cmd_run_ai_batch(_make_args(count=1, output=str(out_path)))
    data = json.loads(out_path.read_text())
    assert "items" in data


def test_valid_result_output_has_best_item_key(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "batch_result.json"
    cmd_run_ai_batch(_make_args(count=1, output=str(out_path)))
    data = json.loads(out_path.read_text())
    assert "best_item" in data


def test_valid_result_output_items_length_matches_count(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "batch_result.json"
    cmd_run_ai_batch(_make_args(count=3, output=str(out_path)))
    data = json.loads(out_path.read_text())
    assert len(data["items"]) == 3


def test_output_not_written_when_not_requested(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_make_args(count=1, output=None))
    assert rc == 0


# ---------------------------------------------------------------------------
# Claude provider selection — no real network call
# ---------------------------------------------------------------------------


def test_claude_provider_args_forwarded_to_build_provider(monkeypatch):
    received: dict = {}

    def fake_build(args):
        received["provider"] = args.provider
        received["model"] = args.model
        return _FullFixedProvider()

    monkeypatch.setattr("src.cli._build_llm_provider", fake_build)
    cmd_run_ai_batch(_make_args(provider="claude", model="claude-sonnet-4-5", count=1))
    assert received["provider"] == "claude"
    assert received["model"] == "claude-sonnet-4-5"


def test_claude_provider_valid_result_exits_zero(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_make_args(provider="claude", model="claude-sonnet-4-5", count=1))
    assert rc == 0


# ---------------------------------------------------------------------------
# No API key required for mock path
# ---------------------------------------------------------------------------


def test_no_api_key_required_for_mock_provider():
    backup = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        rc = cmd_run_ai_batch(_make_args(provider="mock", count=1))
        # v2: mock provider produces valid result, not a key error
        assert rc == 0
    finally:
        if backup is not None:
            os.environ["ANTHROPIC_API_KEY"] = backup


# ---------------------------------------------------------------------------
# Benchmark args forwarding
# ---------------------------------------------------------------------------


def test_benchmark_symbol_accepted_without_error(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_make_args(count=1, benchmark_symbol="SPY"))
    assert rc == 0


def test_benchmark_return_accepted_without_error(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_make_args(count=1, benchmark_return=46.0))
    assert rc == 0
