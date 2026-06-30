"""ResearchOptimizationStore — JSON persistence for ResearchOptimizationLoopResult records.

One file per optimization loop result, stored as ``{result_id}.json`` under a
configurable root directory.  No LLM calls.  No strategy execution.  No backtest,
scoring, analysis, or mutation.  Serialization and file I/O only.

Classes:
    ResearchOptimizationStore
"""

from __future__ import annotations

import json
from pathlib import Path

from src.research_pipeline.research_optimization_loop import ResearchOptimizationLoopResult


class ResearchOptimizationStore:
    """Persists ResearchOptimizationLoopResult records as JSON files on the local filesystem.

    Each result is stored as a single JSON file named ``{result_id}.json`` in
    ``root_dir``.  Saving a result with an existing id overwrites the previous record.

    Args:
        root_dir: Directory in which result files are stored.  Created if absent.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, result: ResearchOptimizationLoopResult) -> Path:
        """Persist *result* to disk as ``{result.id}.json``.

        Returns:
            The Path of the written file.
        """
        path = self._result_path(result.id)
        path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return path

    def load(self, result_id: str) -> ResearchOptimizationLoopResult:
        """Load the result identified by *result_id*.

        Raises:
            FileNotFoundError: If no result with that id exists in root_dir.
        """
        path = self._result_path(result_id)
        if not path.exists():
            raise FileNotFoundError(
                f"No optimization result found with id '{result_id}' in {self._root}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return ResearchOptimizationLoopResult.from_dict(data)

    def list_results(self) -> list[ResearchOptimizationLoopResult]:
        """Return all stored results ordered by ``created_at`` (oldest first)."""
        results: list[ResearchOptimizationLoopResult] = []
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                results.append(ResearchOptimizationLoopResult.from_dict(data))
            except (json.JSONDecodeError, KeyError, ValueError):
                pass  # skip corrupt or unrelated JSON files
        results.sort(key=lambda r: r.created_at)
        return results

    def exists(self, result_id: str) -> bool:
        """Return True if a result with *result_id* is stored in root_dir."""
        return self._result_path(result_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _result_path(self, result_id: str) -> Path:
        return self._root / f"{result_id}.json"
