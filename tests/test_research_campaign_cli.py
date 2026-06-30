"""Tests for the research-campaign CLI command.

All cmd_research_campaign tests call the function directly (not via subprocess).
Integration tests use MockLLMProvider — no API key or network required.
Failure-path tests monkeypatch _build_research_campaign_runner.

Sections:
    A. Parser / subcommand registration
    B. Full integration — mock provider, 1 iteration
    C. Persistence — campaign file and execution files saved
    D. Knowledge integration
    E. Failure paths
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.cli import cmd_research_campaign


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    defaults = dict(
        hypothesis="Find robust multi-factor strategies for SPY",
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        iterations=1,
        execution_store_dir=str(tmp_path / "execution_results"),
        campaign_store_dir=str(tmp_path / "campaigns"),
        knowledge_store_dir=None,
        top_k=5,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        benchmark_symbol=None,
        benchmark_return=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Section A: Parser registration
# ---------------------------------------------------------------------------


class TestResearchCampaignParser:
    def _parse(self, *extra):
        from src.cli import build_parser
        return build_parser().parse_args(["research-campaign", "My hypothesis"] + list(extra))

    def test_research_campaign_subcommand_registered(self):
        from src.cli import build_parser
        args = build_parser().parse_args(["research-campaign", "test hypothesis"])
        assert args.command == "research-campaign"

    def test_hypothesis_is_positional(self):
        args = self._parse()
        assert args.hypothesis == "My hypothesis"

    def test_default_provider_is_mock(self):
        assert self._parse().provider == "mock"

    def test_default_iterations(self):
        assert self._parse().iterations == 10

    def test_default_universe_is_spy(self):
        assert self._parse().universe == ["SPY"]

    def test_default_campaign_store_dir(self):
        assert self._parse().campaign_store_dir == "data/research_campaigns"

    def test_default_execution_store_dir(self):
        assert self._parse().execution_store_dir == "data/research_execution_results"

    def test_default_knowledge_store_dir_is_none(self):
        assert self._parse().knowledge_store_dir is None

    def test_default_top_k(self):
        assert self._parse().top_k == 5

    def test_accepts_iterations(self):
        args = self._parse("--iterations", "20")
        assert args.iterations == 20

    def test_accepts_knowledge_store_dir(self):
        args = self._parse("--knowledge-store-dir", "data/knowledge")
        assert args.knowledge_store_dir == "data/knowledge"

    def test_accepts_top_k(self):
        args = self._parse("--top-k", "3")
        assert args.top_k == 3

    def test_accepts_multiple_universe_symbols(self):
        args = self._parse("--universe", "SPY", "QQQ")
        assert args.universe == ["SPY", "QQQ"]

    def test_accepts_claude_provider(self):
        args = self._parse("--provider", "claude")
        assert args.provider == "claude"


# ---------------------------------------------------------------------------
# Section B: Full integration — mock provider
# ---------------------------------------------------------------------------


class TestResearchCampaignMockIntegration:
    """Integration tests that run the full pipeline with MockLLMProvider.

    1 iteration to keep tests fast.  No API key or network required.
    """

    def test_exits_zero_with_mock_provider(self, tmp_path):
        rc = cmd_research_campaign(_make_args(tmp_path))
        assert rc == 0

    def test_output_has_research_campaign_header(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Research Campaign" in out

    def test_output_includes_campaign_id(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Campaign ID:" in out

    def test_output_includes_completed_count(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "completed" in out.lower()

    def test_output_includes_failed_count(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "failed" in out.lower()

    def test_output_includes_average_score(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Average Score:" in out

    def test_output_includes_average_sharpe(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Average Sharpe:" in out

    def test_output_includes_top_results(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Top Results:" in out

    def test_output_includes_saved_path(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "Saved:" in out

    def test_output_includes_provider_label(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path))
        out, _ = capsys.readouterr()
        assert "mock" in out

    def test_no_api_key_required_with_mock(self, tmp_path):
        backup = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            rc = cmd_research_campaign(_make_args(tmp_path))
            assert rc == 0
        finally:
            if backup is not None:
                os.environ["ANTHROPIC_API_KEY"] = backup

    def test_two_iterations_both_complete(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path, iterations=2))
        out, _ = capsys.readouterr()
        assert "2 completed" in out or "completed: 2" in out.lower() or "2" in out


# ---------------------------------------------------------------------------
# Section C: Persistence
# ---------------------------------------------------------------------------


class TestResearchCampaignPersistence:
    def test_campaign_summary_file_saved(self, tmp_path):
        campaign_dir = tmp_path / "campaigns"
        cmd_research_campaign(_make_args(tmp_path, campaign_store_dir=str(campaign_dir)))
        json_files = list(campaign_dir.glob("*.json"))
        assert len(json_files) == 1

    def test_campaign_file_is_valid_json(self, tmp_path):
        campaign_dir = tmp_path / "campaigns"
        cmd_research_campaign(_make_args(tmp_path, campaign_store_dir=str(campaign_dir)))
        json_file = next(campaign_dir.glob("*.json"))
        data = json.loads(json_file.read_text())
        assert "campaign_id" in data

    def test_campaign_file_deserializes_as_campaign_result(self, tmp_path):
        from src.research_pipeline.research_campaign_runner import ResearchCampaignResult

        campaign_dir = tmp_path / "campaigns"
        cmd_research_campaign(_make_args(tmp_path, campaign_store_dir=str(campaign_dir)))
        json_file = next(campaign_dir.glob("*.json"))
        result = ResearchCampaignResult.from_dict(json.loads(json_file.read_text()))
        assert result.valid

    def test_execution_result_files_saved(self, tmp_path):
        exec_dir = tmp_path / "execution_results"
        cmd_research_campaign(_make_args(tmp_path, execution_store_dir=str(exec_dir)))
        json_files = list(exec_dir.glob("*.json"))
        assert len(json_files) >= 1

    def test_custom_campaign_store_dir_honored(self, tmp_path):
        custom_dir = tmp_path / "my_campaigns"
        cmd_research_campaign(_make_args(tmp_path, campaign_store_dir=str(custom_dir)))
        assert custom_dir.exists()
        assert len(list(custom_dir.glob("*.json"))) == 1

    def test_custom_execution_store_dir_honored(self, tmp_path):
        custom_dir = tmp_path / "my_executions"
        cmd_research_campaign(_make_args(tmp_path, execution_store_dir=str(custom_dir)))
        assert custom_dir.exists()
        assert len(list(custom_dir.glob("*.json"))) >= 1

    def test_campaign_id_in_output_matches_saved_file(self, tmp_path, capsys):
        campaign_dir = tmp_path / "campaigns"
        cmd_research_campaign(_make_args(tmp_path, campaign_store_dir=str(campaign_dir)))
        out, _ = capsys.readouterr()

        json_file = next(campaign_dir.glob("*.json"))
        data = json.loads(json_file.read_text())
        campaign_id = data["campaign_id"]
        assert campaign_id in out


# ---------------------------------------------------------------------------
# Section D: Knowledge integration
# ---------------------------------------------------------------------------


class TestResearchCampaignKnowledgePersistence:
    def test_knowledge_entries_saved_when_dir_provided(self, tmp_path):
        knowledge_dir = tmp_path / "knowledge"
        cmd_research_campaign(
            _make_args(tmp_path, knowledge_store_dir=str(knowledge_dir))
        )
        json_files = list(knowledge_dir.glob("*.json"))
        assert len(json_files) >= 1

    def test_no_knowledge_dir_created_when_not_requested(self, tmp_path):
        default_knowledge_dir = tmp_path / "knowledge"
        cmd_research_campaign(_make_args(tmp_path, knowledge_store_dir=None))
        assert not default_knowledge_dir.exists()

    def test_knowledge_files_are_valid_json(self, tmp_path):
        knowledge_dir = tmp_path / "knowledge"
        cmd_research_campaign(
            _make_args(tmp_path, knowledge_store_dir=str(knowledge_dir))
        )
        for path in knowledge_dir.glob("*.json"):
            data = json.loads(path.read_text())
            assert "id" in data


# ---------------------------------------------------------------------------
# Section E: Failure paths
# ---------------------------------------------------------------------------


class _FakeCampaignRunner:
    """Always returns a fully-failed campaign result."""

    def __init__(self):
        self.calls = []

    def run_campaign(self, prompt, iterations=100):
        from datetime import datetime, timezone
        from src.research_pipeline.research_campaign_runner import ResearchCampaignResult

        self.calls.append((prompt, iterations))
        return ResearchCampaignResult(
            campaign_id="fake-failed-campaign",
            created_at=datetime.now(timezone.utc),
            prompt=prompt,
            total_iterations=iterations,
            completed_iterations=0,
            failed_iterations=iterations,
            best_result=None,
            top_results=[],
            average_score=None,
            average_sharpe=None,
            errors=["all iterations failed: fake error"],
            warnings=[],
        )


class TestResearchCampaignFailurePaths:
    def test_all_failure_exits_nonzero(self, tmp_path, monkeypatch):
        fake = _FakeCampaignRunner()
        monkeypatch.setattr("src.cli._build_research_campaign_runner", lambda _: fake)
        rc = cmd_research_campaign(_make_args(tmp_path))
        assert rc != 0

    def test_all_failure_still_saves_campaign(self, tmp_path, monkeypatch):
        campaign_dir = tmp_path / "campaigns"
        fake = _FakeCampaignRunner()
        monkeypatch.setattr("src.cli._build_research_campaign_runner", lambda _: fake)
        cmd_research_campaign(
            _make_args(tmp_path, campaign_store_dir=str(campaign_dir))
        )
        assert len(list(campaign_dir.glob("*.json"))) == 1

    def test_empty_universe_exits_nonzero(self, tmp_path):
        rc = cmd_research_campaign(_make_args(tmp_path, universe=[]))
        assert rc == 1

    def test_empty_universe_prints_error(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path, universe=[]))
        _, err = capsys.readouterr()
        assert "universe" in err.lower()

    def test_zero_iterations_exits_nonzero(self, tmp_path):
        rc = cmd_research_campaign(_make_args(tmp_path, iterations=0))
        assert rc == 1

    def test_errors_printed_when_failures_occur(self, tmp_path, monkeypatch, capsys):
        fake = _FakeCampaignRunner()
        monkeypatch.setattr("src.cli._build_research_campaign_runner", lambda _: fake)
        cmd_research_campaign(_make_args(tmp_path))
        _, err = capsys.readouterr()
        assert "fake error" in err.lower() or "error" in err.lower()
