"""Phase 20B Fix 2 — Deprecation warnings for run-ai-experiment and run-ai-batch.

Tests that:
  - Both commands show [DEPRECATED] in their help text.
  - Running either command emits a deprecation warning to stderr pointing to
    the v2 alternatives (research-demo, research-campaign).
"""

from __future__ import annotations


class TestDeprecationHelpText:
    def _help_text(self, command: str) -> str:
        from src.cli import build_parser

        parser = build_parser()
        for action in parser._subparsers._actions:
            if hasattr(action, "_name_parser_map"):
                subparser = action._name_parser_map.get(command)
                if subparser is not None:
                    return subparser.format_help()
        return ""

    def test_run_ai_experiment_help_contains_deprecated(self):
        from src.cli import build_parser

        parser = build_parser()
        # Check the subparser description/help shows [DEPRECATED]
        help_text = parser.format_help()
        # Also check via the subparser directly
        subparser_help = self._help_text("run-ai-experiment")
        assert "[DEPRECATED]" in help_text or "[DEPRECATED]" in subparser_help

    def test_run_ai_batch_help_contains_deprecated(self):
        from src.cli import build_parser

        parser = build_parser()
        help_text = parser.format_help()
        subparser_help = self._help_text("run-ai-batch")
        assert "[DEPRECATED]" in help_text or "[DEPRECATED]" in subparser_help


class TestDeprecationRuntimeWarning:
    _CORPUS_JSON = (
        '{"documents": [{"id": "doc-1", "title": "t", "document_type": "internal_note", '
        '"source": "test", "content": "test hypothesis", "symbols": ["SPY"]}]}'
    )

    def _make_experiment_args(self, tmp_path):
        import argparse

        corpus_file = tmp_path / "corpus.json"
        corpus_file.write_text(self._CORPUS_JSON)
        return argparse.Namespace(
            corpus_path=str(corpus_file),
            universe=["SPY"],
            provider="mock",
            model="claude-sonnet-4-5",
            output=None,
            output_spec=None,
            benchmark_symbol=None,
            benchmark_return=None,
            backtest_mode="simulated",
            store_dir=str(tmp_path / "store"),
            workspace_dir="lean-workspace",
        )

    def _make_batch_args(self, tmp_path):
        import argparse

        corpus_file = tmp_path / "corpus.json"
        corpus_file.write_text(self._CORPUS_JSON)
        return argparse.Namespace(
            corpus_path=str(corpus_file),
            universe=["SPY"],
            provider="mock",
            model="claude-sonnet-4-5",
            count=1,
            output=None,
            benchmark_symbol=None,
            benchmark_return=None,
            backtest_mode="simulated",
            store_dir=str(tmp_path / "store"),
            workspace_dir="lean-workspace",
        )

    def test_run_ai_experiment_prints_deprecated_to_stderr(self, tmp_path, capsys):
        from src.cli import cmd_run_ai_experiment

        cmd_run_ai_experiment(self._make_experiment_args(tmp_path))
        _, err = capsys.readouterr()
        assert "DEPRECATED" in err.upper() or "deprecated" in err.lower()

    def test_run_ai_experiment_deprecation_mentions_research_demo(self, tmp_path, capsys):
        from src.cli import cmd_run_ai_experiment

        cmd_run_ai_experiment(self._make_experiment_args(tmp_path))
        _, err = capsys.readouterr()
        assert "research-demo" in err

    def test_run_ai_batch_prints_deprecated_to_stderr(self, tmp_path, capsys):
        from src.cli import cmd_run_ai_batch

        cmd_run_ai_batch(self._make_batch_args(tmp_path))
        _, err = capsys.readouterr()
        assert "DEPRECATED" in err.upper() or "deprecated" in err.lower()

    def test_run_ai_batch_deprecation_mentions_research_campaign(self, tmp_path, capsys):
        from src.cli import cmd_run_ai_batch

        cmd_run_ai_batch(self._make_batch_args(tmp_path))
        _, err = capsys.readouterr()
        assert "research-campaign" in err

    def test_run_ai_experiment_still_runs(self, tmp_path):
        """Deprecation warning must not break existing behavior."""
        from src.cli import cmd_run_ai_experiment

        rc = cmd_run_ai_experiment(self._make_experiment_args(tmp_path))
        assert rc == 0

    def test_run_ai_batch_still_runs(self, tmp_path):
        from src.cli import cmd_run_ai_batch

        rc = cmd_run_ai_batch(self._make_batch_args(tmp_path))
        assert rc == 0
