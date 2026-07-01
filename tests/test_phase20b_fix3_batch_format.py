"""Phase 20B Fix 3 — Batch format compatibility for inspect-ai-batch.

Tests:
  A. ResearchExecutionBatchItem and ResearchExecutionBatchResult gain from_dict.
  B. ResearchExecutionBatchResult.to_dict() includes a result_type marker.
  C. inspect-ai-batch can load v2 (ResearchExecutionBatchResult) files without crashing.
  D. inspect-ai-batch can still load v1 (AIBatchRunResult) files.
"""

from __future__ import annotations

import argparse
import json

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_v2_batch_result():
    """Build a minimal ResearchExecutionBatchResult with one valid item."""
    from src.research_pipeline.research_execution_batch import (
        ResearchExecutionBatchItem,
        ResearchExecutionBatchResult,
    )

    item = ResearchExecutionBatchItem(
        index=0,
        result=None,
        valid=False,
        score=None,
        strategy_id=None,
        errors=["simulated error"],
        warnings=[],
    )
    return ResearchExecutionBatchResult(
        items=[item],
        valid_count=0,
        invalid_count=1,
        best_item=None,
        warnings=[],
    )


def _make_v1_batch_json() -> str:
    """Return a minimal AIBatchRunResult JSON string (v1 format, no result_type)."""
    return json.dumps({
        "items": [
            {
                "index": 0,
                "experiment": None,
                "valid": False,
                "score": None,
                "strategy_id": None,
                "errors": ["simulated"],
                "warnings": [],
            }
        ],
        "valid_count": 0,
        "invalid_count": 1,
        "best_item": None,
        "warnings": [],
    })


# ---------------------------------------------------------------------------
# Section A: from_dict on batch types
# ---------------------------------------------------------------------------


class TestResearchExecutionBatchItemFromDict:
    def test_item_has_from_dict(self):
        from src.research_pipeline.research_execution_batch import ResearchExecutionBatchItem

        assert hasattr(ResearchExecutionBatchItem, "from_dict")

    def test_item_round_trip(self):
        from src.research_pipeline.research_execution_batch import ResearchExecutionBatchItem

        item = ResearchExecutionBatchItem(
            index=2,
            result=None,
            valid=False,
            score=75.5,
            strategy_id="strat-abc",
            errors=["err1"],
            warnings=["warn1"],
        )
        loaded = ResearchExecutionBatchItem.from_dict(item.to_dict())
        assert loaded.index == 2
        assert loaded.valid is False
        assert loaded.score == pytest.approx(75.5)
        assert loaded.strategy_id == "strat-abc"
        assert loaded.errors == ["err1"]
        assert loaded.warnings == ["warn1"]

    def test_item_round_trip_none_result(self):
        from src.research_pipeline.research_execution_batch import ResearchExecutionBatchItem

        item = ResearchExecutionBatchItem(
            index=0, result=None, valid=False, score=None, strategy_id=None
        )
        loaded = ResearchExecutionBatchItem.from_dict(item.to_dict())
        assert loaded.result is None
        assert loaded.score is None
        assert loaded.strategy_id is None


class TestResearchExecutionBatchResultFromDict:
    def test_result_has_from_dict(self):
        from src.research_pipeline.research_execution_batch import ResearchExecutionBatchResult

        assert hasattr(ResearchExecutionBatchResult, "from_dict")

    def test_result_round_trip(self):
        from src.research_pipeline.research_execution_batch import (
            ResearchExecutionBatchItem,
            ResearchExecutionBatchResult,
        )

        item = ResearchExecutionBatchItem(
            index=0, result=None, valid=False, score=None, strategy_id=None
        )
        result = ResearchExecutionBatchResult(
            items=[item],
            valid_count=0,
            invalid_count=1,
            best_item=None,
            warnings=["w1"],
        )
        loaded = ResearchExecutionBatchResult.from_dict(result.to_dict())
        assert loaded.valid_count == 0
        assert loaded.invalid_count == 1
        assert loaded.best_item is None
        assert loaded.warnings == ["w1"]
        assert len(loaded.items) == 1

    def test_result_round_trip_preserves_items(self):
        from src.research_pipeline.research_execution_batch import (
            ResearchExecutionBatchItem,
            ResearchExecutionBatchResult,
        )

        items = [
            ResearchExecutionBatchItem(index=i, result=None, valid=False, score=None, strategy_id=None)
            for i in range(3)
        ]
        result = ResearchExecutionBatchResult(
            items=items, valid_count=0, invalid_count=3, best_item=None
        )
        loaded = ResearchExecutionBatchResult.from_dict(result.to_dict())
        assert len(loaded.items) == 3
        assert [i.index for i in loaded.items] == [0, 1, 2]


# ---------------------------------------------------------------------------
# Section B: result_type marker in to_dict
# ---------------------------------------------------------------------------


class TestBatchResultTypeMarker:
    def test_to_dict_includes_result_type(self):
        result = _make_v2_batch_result()
        d = result.to_dict()
        assert "result_type" in d

    def test_result_type_value(self):
        result = _make_v2_batch_result()
        d = result.to_dict()
        assert d["result_type"] == "ResearchExecutionBatchResult"

    def test_v1_batch_result_has_no_result_type(self):
        """AIBatchRunResult.to_dict() must NOT include result_type (v1 contract)."""
        from src.llm.ai_batch_runner import AIBatchRunResult

        result = AIBatchRunResult(items=[], valid_count=0, invalid_count=0, best_item=None)
        d = result.to_dict()
        assert "result_type" not in d


# ---------------------------------------------------------------------------
# Section C: inspect-ai-batch with v2 format
# ---------------------------------------------------------------------------


class TestInspectAiBatchV2Format:
    def test_inspect_loads_v2_file_without_error(self, tmp_path):
        from src.cli import cmd_inspect_ai_batch

        batch_file = tmp_path / "batch_v2.json"
        result = _make_v2_batch_result()
        batch_file.write_text(json.dumps(result.to_dict()))

        args = argparse.Namespace(batch_result=str(batch_file))
        rc = cmd_inspect_ai_batch(args)
        assert rc == 0

    def test_inspect_v2_prints_batch_header(self, tmp_path, capsys):
        from src.cli import cmd_inspect_ai_batch

        batch_file = tmp_path / "batch_v2.json"
        result = _make_v2_batch_result()
        batch_file.write_text(json.dumps(result.to_dict()))

        args = argparse.Namespace(batch_result=str(batch_file))
        cmd_inspect_ai_batch(args)
        out, _ = capsys.readouterr()
        # Should print some kind of summary header
        assert out.strip() != ""


# ---------------------------------------------------------------------------
# Section D: inspect-ai-batch v1 backward compatibility
# ---------------------------------------------------------------------------


class TestInspectAiBatchV1Format:
    def test_inspect_loads_v1_file_without_error(self, tmp_path):
        from src.cli import cmd_inspect_ai_batch

        batch_file = tmp_path / "batch_v1.json"
        batch_file.write_text(_make_v1_batch_json())

        args = argparse.Namespace(batch_result=str(batch_file))
        rc = cmd_inspect_ai_batch(args)
        assert rc == 0

    def test_inspect_v1_prints_ai_batch_header(self, tmp_path, capsys):
        from src.cli import cmd_inspect_ai_batch

        batch_file = tmp_path / "batch_v1.json"
        batch_file.write_text(_make_v1_batch_json())

        args = argparse.Namespace(batch_result=str(batch_file))
        cmd_inspect_ai_batch(args)
        out, _ = capsys.readouterr()
        assert "AI Batch Inspection" in out
