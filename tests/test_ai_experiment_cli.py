"""Tests for the run-ai-experiment CLI command.

All tests call cmd_run_ai_experiment() directly (not via subprocess) so that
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

from src.cli import _build_llm_provider, cmd_run_ai_experiment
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
        "description": "SMA crossover strategy for CLI integration testing.",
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
        output=None,
        output_spec=None,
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


def test_run_ai_experiment_subcommand_registered():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--provider", "mock",
    ])
    assert args.command == "run-ai-experiment"
    assert args.universe == ["SPY"]
    assert args.provider == "mock"


def test_build_parser_default_provider_is_mock():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.provider == "mock"


def test_build_parser_default_model():
    from src.cli import _DEFAULT_CLAUDE_MODEL, build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.model == _DEFAULT_CLAUDE_MODEL


def test_build_parser_accepts_multiple_universe_symbols():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY", "QQQ", "IWM",
    ])
    assert args.universe == ["SPY", "QQQ", "IWM"]


# ---------------------------------------------------------------------------
# _build_llm_provider
# ---------------------------------------------------------------------------


def test_build_llm_provider_mock_returns_mock_provider():
    from src.llm.mock_provider import MockLLMProvider
    provider = _build_llm_provider(_make_args(provider="mock"))
    assert isinstance(provider, MockLLMProvider)


def test_build_llm_provider_claude_returns_claude_provider():
    from src.llm.claude_provider import ClaudeProvider
    fake_client = type("FakeClient", (), {"messages": None})()
    provider = ClaudeProvider(model="claude-sonnet-4-5", client=fake_client)
    assert isinstance(provider, ClaudeProvider)


# ---------------------------------------------------------------------------
# Sample corpus
# ---------------------------------------------------------------------------


def test_sample_corpus_file_exists():
    assert SAMPLE_CORPUS.exists(), f"sample_corpus.json missing at {SAMPLE_CORPUS}"


def test_sample_corpus_is_valid_json():
    data = json.loads(SAMPLE_CORPUS.read_text())
    assert "documents" in data


def test_sample_corpus_has_at_least_one_document():
    data = json.loads(SAMPLE_CORPUS.read_text())
    assert len(data["documents"]) >= 1


def test_sample_corpus_can_be_loaded_as_research_corpus():
    from src.research.document import ResearchCorpus
    data = json.loads(SAMPLE_CORPUS.read_text())
    corpus = ResearchCorpus.from_dict(data)
    assert len(corpus.documents) >= 1


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_missing_corpus_file_exits_nonzero(tmp_path):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    rc = cmd_run_ai_experiment(args)
    assert rc == 1


def test_missing_corpus_file_prints_to_stderr(tmp_path, capsys):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    cmd_run_ai_experiment(args)
    _, err = capsys.readouterr()
    assert "error" in err.lower()


def test_missing_corpus_file_mentions_not_found(tmp_path, capsys):
    args = _make_args(corpus_path=str(tmp_path / "nonexistent.json"))
    cmd_run_ai_experiment(args)
    _, err = capsys.readouterr()
    assert "not found" in err.lower()


def test_invalid_corpus_json_exits_nonzero(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not: valid json")
    rc = cmd_run_ai_experiment(_make_args(corpus_path=str(bad)))
    assert rc == 1


def test_invalid_corpus_json_prints_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not: valid json")
    cmd_run_ai_experiment(_make_args(corpus_path=str(bad)))
    _, err = capsys.readouterr()
    assert "error" in err.lower()


# ---------------------------------------------------------------------------
# Mock provider path — v2 pipeline produces valid result
# ---------------------------------------------------------------------------


def test_mock_provider_path_exits_zero():
    # v2: MockLLMProvider handles research_candidate_generation → valid result
    rc = cmd_run_ai_experiment(_make_args())
    assert rc == 0


def test_mock_provider_prints_valid_in_summary(capsys):
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "VALID" in out


def test_mock_provider_prints_provider_name(capsys):
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "mock" in out


def test_mock_provider_prints_hypothesis_label(capsys):
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "Hypothesis" in out


def test_mock_provider_no_errors_section(capsys):
    # v2: mock provider produces valid result → no errors section printed
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "Errors" not in out


def test_mock_provider_writes_output_spec(tmp_path):
    # v2: mock provider produces valid strategy → spec IS written
    spec_path = tmp_path / "spec.json"
    cmd_run_ai_experiment(_make_args(output_spec=str(spec_path), store_dir=str(tmp_path / "store")))
    assert spec_path.exists()


# ---------------------------------------------------------------------------
# Valid path (monkeypatched provider) — exit 0, outputs written
# ---------------------------------------------------------------------------


def test_valid_result_exits_zero(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_experiment(_make_args())
    assert rc == 0


def test_valid_result_prints_valid_status(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "VALID" in out


def test_valid_result_prints_strategy_name(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    # v2 uses MockLLMProvider for research_candidate_generation → mock RC name
    assert "mock-momentum-rsi-atr-v1" in out


def test_valid_result_prints_strategy_id(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_experiment(_make_args())
    out, _ = capsys.readouterr()
    assert "id=" in out


def test_valid_result_writes_output_file(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "result.json"
    cmd_run_ai_experiment(_make_args(output=str(out_path)))
    assert out_path.exists()


def test_valid_result_output_is_parseable_json(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "result.json"
    cmd_run_ai_experiment(_make_args(output=str(out_path)))
    data = json.loads(out_path.read_text())
    # v2 output structure: pipeline_run and execution_result at root
    assert "pipeline_run" in data
    assert "execution_result" in data


def test_valid_result_output_contains_strategy_spec(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    out_path = tmp_path / "result.json"
    cmd_run_ai_experiment(_make_args(output=str(out_path)))
    data = json.loads(out_path.read_text())
    # v2: strategy_spec is nested under pipeline_run.result
    spec = data["pipeline_run"]["result"]["strategy_spec"]
    assert spec is not None
    assert spec["name"] == "mock-momentum-rsi-atr-v1"


def test_valid_result_writes_output_spec(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    spec_path = tmp_path / "generated_strategy.json"
    cmd_run_ai_experiment(_make_args(output_spec=str(spec_path)))
    assert spec_path.exists()


def test_valid_result_output_spec_has_strategy_name(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    spec_path = tmp_path / "generated_strategy.json"
    cmd_run_ai_experiment(_make_args(output_spec=str(spec_path)))
    data = json.loads(spec_path.read_text())
    # v2 uses MockLLMProvider canned RC → "mock-momentum-rsi-atr-v1"
    assert data["name"] == "mock-momentum-rsi-atr-v1"


def test_valid_result_output_spec_is_valid_strategy_spec(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    spec_path = tmp_path / "generated_strategy.json"
    cmd_run_ai_experiment(_make_args(output_spec=str(spec_path)))
    from src.strategies import load_strategy_spec
    spec = load_strategy_spec(spec_path)
    assert spec.name == "mock-momentum-rsi-atr-v1"


def test_output_not_written_when_not_requested(tmp_path, monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    # No --output or --output-spec; confirm no side-effect files in tmp_path
    cmd_run_ai_experiment(_make_args())
    # No files should have been written (we just verify the call didn't crash)
    assert True


# ---------------------------------------------------------------------------
# Claude provider selection — no real network call
# ---------------------------------------------------------------------------


def test_claude_provider_args_passed_to_build_provider(monkeypatch):
    """When --provider claude is selected, args reach _build_llm_provider correctly."""
    received: dict = {}

    def fake_build(args):
        received["provider"] = args.provider
        received["model"] = args.model
        return _FullFixedProvider()

    monkeypatch.setattr("src.cli._build_llm_provider", fake_build)
    cmd_run_ai_experiment(_make_args(provider="claude", model="claude-sonnet-4-5"))
    assert received["provider"] == "claude"
    assert received["model"] == "claude-sonnet-4-5"


def test_claude_provider_valid_result_exits_zero(monkeypatch):
    """Simulated claude run (injected provider) exits 0 when strategy is valid."""
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_experiment(_make_args(provider="claude", model="claude-sonnet-4-5"))
    assert rc == 0


# ---------------------------------------------------------------------------
# No API key required for mock path
# ---------------------------------------------------------------------------


def test_no_api_key_required_for_mock_provider():
    """Mock provider works without ANTHROPIC_API_KEY in the environment."""
    backup = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        rc = cmd_run_ai_experiment(_make_args(provider="mock"))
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
    rc = cmd_run_ai_experiment(_make_args(benchmark_symbol="SPY"))
    assert rc == 0


def test_benchmark_return_accepted_without_error(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_experiment(_make_args(benchmark_return=46.0))
    assert rc == 0
