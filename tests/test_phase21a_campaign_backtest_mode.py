"""Phase 21A — research-campaign real backtest mode wiring.

Tests:
  A. Parser — --backtest-mode and --workspace-dir registered on research-campaign.
  B. Output — selected backtest mode printed in campaign output.
  C. Mode passthrough — backtest_mode reaches the runner builder unchanged.
  D. Simulated default behavior unchanged.
  E. No regression on existing research-demo CLI tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from src.cli import build_parser, cmd_research_campaign


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse(*extra_args: str) -> argparse.Namespace:
    """Parse research-campaign with a minimal hypothesis + extra args."""
    return build_parser().parse_args(
        ["research-campaign", "Find a strategy for SPY"] + list(extra_args)
    )


def _make_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    """Build a Namespace matching the research-campaign parser defaults."""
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


class _FakeCampaignRunner:
    """Returns a minimal successful campaign result; no real LLM or backtest calls."""

    def __init__(self):
        self.calls: list[tuple] = []

    def run_campaign(self, prompt: str, iterations: int = 1):
        from datetime import datetime, timezone

        from src.research_pipeline.research_campaign_runner import ResearchCampaignResult

        self.calls.append((prompt, iterations))
        return ResearchCampaignResult(
            campaign_id="fake-campaign-phase21a",
            created_at=datetime.now(timezone.utc),
            prompt=prompt,
            total_iterations=1,
            completed_iterations=1,
            failed_iterations=0,
            best_result=None,
            top_results=[],
            average_score=50.0,
            average_sharpe=0.75,
            errors=[],
            warnings=[],
        )


# ---------------------------------------------------------------------------
# Section A: Parser — --backtest-mode and --workspace-dir
# ---------------------------------------------------------------------------


class TestResearchCampaignParser:
    def test_backtest_mode_flag_accepted_by_parser(self):
        args = _parse("--backtest-mode", "real")
        assert args.backtest_mode == "real"

    def test_backtest_mode_default_is_simulated(self):
        args = _parse()
        assert args.backtest_mode == "simulated"

    def test_backtest_mode_simulated_accepted(self):
        args = _parse("--backtest-mode", "simulated")
        assert args.backtest_mode == "simulated"

    def test_backtest_mode_choices_are_simulated_and_real(self):
        """Only 'simulated' and 'real' are valid choices."""
        with pytest.raises(SystemExit):
            build_parser().parse_args(
                ["research-campaign", "test", "--backtest-mode", "invalid"]
            )

    def test_workspace_dir_flag_accepted_by_parser(self):
        args = _parse("--workspace-dir", "/tmp/my-lean-workspace")
        assert args.workspace_dir == "/tmp/my-lean-workspace"

    def test_workspace_dir_default_is_lean_workspace(self):
        args = _parse()
        assert args.workspace_dir == "lean-workspace"

    def test_both_flags_accepted_together(self):
        args = _parse(
            "--backtest-mode", "real",
            "--workspace-dir", "/tmp/lean",
        )
        assert args.backtest_mode == "real"
        assert args.workspace_dir == "/tmp/lean"


# ---------------------------------------------------------------------------
# Section B: Output — backtest mode printed
# ---------------------------------------------------------------------------


class TestBacktestModePrinted:
    def test_backtest_mode_label_in_output(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            "src.cli._build_research_campaign_runner",
            lambda _: _FakeCampaignRunner(),
        )
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        assert "Backtest Mode" in out

    def test_simulated_mode_printed_when_simulated(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            "src.cli._build_research_campaign_runner",
            lambda _: _FakeCampaignRunner(),
        )
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        assert "simulated" in out.lower()

    def test_real_mode_printed_when_real(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            "src.cli._build_research_campaign_runner",
            lambda _: _FakeCampaignRunner(),
        )
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="real"))
        out, _ = capsys.readouterr()
        assert "real" in out.lower()

    def test_mode_line_before_saved_line(self, tmp_path, capsys, monkeypatch):
        """Backtest mode should appear in the header block, before the 'Saved:' line."""
        monkeypatch.setattr(
            "src.cli._build_research_campaign_runner",
            lambda _: _FakeCampaignRunner(),
        )
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        mode_idx = out.lower().find("backtest mode")
        saved_idx = out.lower().find("saved:")
        assert mode_idx != -1 and saved_idx != -1
        assert mode_idx < saved_idx


# ---------------------------------------------------------------------------
# Section C: Mode passthrough
# ---------------------------------------------------------------------------


class TestBacktestModePassthrough:
    def test_backtest_mode_attr_on_args_after_parse(self):
        args = _parse("--backtest-mode", "real")
        assert hasattr(args, "backtest_mode")
        assert args.backtest_mode == "real"

    def test_real_mode_reaches_campaign_runner_builder(self, tmp_path, monkeypatch):
        """The args object delivered to _build_research_campaign_runner has backtest_mode=real."""
        captured = []

        def spy_builder(args):
            captured.append(args.backtest_mode)
            return _FakeCampaignRunner()

        monkeypatch.setattr("src.cli._build_research_campaign_runner", spy_builder)
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="real"))
        assert captured == ["real"]

    def test_simulated_mode_reaches_campaign_runner_builder(self, tmp_path, monkeypatch):
        captured = []

        def spy_builder(args):
            captured.append(args.backtest_mode)
            return _FakeCampaignRunner()

        monkeypatch.setattr("src.cli._build_research_campaign_runner", spy_builder)
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        assert captured == ["simulated"]

    def test_workspace_dir_reaches_campaign_runner_builder(self, tmp_path, monkeypatch):
        captured = []

        def spy_builder(args):
            captured.append(getattr(args, "workspace_dir", None))
            return _FakeCampaignRunner()

        monkeypatch.setattr("src.cli._build_research_campaign_runner", spy_builder)
        cmd_research_campaign(_make_args(tmp_path, workspace_dir="/my/workspace"))
        assert captured == ["/my/workspace"]

    def test_real_mode_propagates_through_demo_runner_builder(self, tmp_path, monkeypatch):
        """backtest_mode=real flows through _build_research_demo_runner to svc_args."""
        captured_svc_args = []

        import src.cli as cli_module

        original = cli_module._build_research_execution_service

        def spy_execution_service(args):
            captured_svc_args.append(args.backtest_mode)
            return original(args)

        monkeypatch.setattr(
            "src.cli._build_research_execution_service",
            spy_execution_service,
        )
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="real"))
        assert all(m == "real" for m in captured_svc_args), (
            f"Expected all 'real' but got: {captured_svc_args}"
        )


# ---------------------------------------------------------------------------
# Section D: Simulated default unchanged
# ---------------------------------------------------------------------------


class TestSimulatedDefaultUnchanged:
    def test_default_mode_is_simulated_from_parser(self):
        args = _parse()
        assert args.backtest_mode == "simulated"

    def test_simulated_mode_exits_zero_with_mock(self, tmp_path):
        rc = cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        assert rc == 0

    def test_simulated_mode_outputs_research_campaign_header(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        assert "Research Campaign" in out

    def test_simulated_mode_output_includes_campaign_id(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        assert "Campaign ID:" in out

    def test_simulated_mode_output_includes_provider(self, tmp_path, capsys):
        cmd_research_campaign(_make_args(tmp_path, backtest_mode="simulated"))
        out, _ = capsys.readouterr()
        assert "Provider:" in out

    def test_simulated_mode_saves_campaign_file(self, tmp_path):
        campaign_dir = tmp_path / "campaigns"
        cmd_research_campaign(
            _make_args(tmp_path, campaign_store_dir=str(campaign_dir), backtest_mode="simulated")
        )
        assert len(list(campaign_dir.glob("*.json"))) == 1


# ---------------------------------------------------------------------------
# Section E: No regression — research-demo parser still has backtest-mode
# ---------------------------------------------------------------------------


class TestResearchDemoNoRegression:
    def test_research_demo_still_accepts_backtest_mode_real(self):
        args = build_parser().parse_args(
            ["research-demo", "Find strategies", "--backtest-mode", "real"]
        )
        assert args.backtest_mode == "real"

    def test_research_demo_still_defaults_to_simulated(self):
        args = build_parser().parse_args(["research-demo", "Find strategies"])
        assert args.backtest_mode == "simulated"
