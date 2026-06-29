"""ResearchPipelineStore — JSON persistence for ResearchPipelineRun records.

One file per run, stored as ``{run_id}.json`` under a configurable root
directory.  No LLM calls.  No strategy execution.  Serialization and
file I/O only.

Classes:
    ResearchPipelineStore
"""

from __future__ import annotations

import json
from pathlib import Path

from src.research_pipeline.research_pipeline_run import ResearchPipelineRun


class ResearchPipelineStore:
    """Persists ResearchPipelineRun records as JSON files on the local filesystem.

    Each run is stored as a single JSON file named ``{run_id}.json`` in
    ``root_dir``.  Saving a run with an existing id overwrites the previous
    record.

    Args:
        root_dir: Directory in which run files are stored.  Created if absent.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, run: ResearchPipelineRun) -> Path:
        """Persist *run* to disk as ``{run.id}.json``.

        Returns:
            The Path of the written file.
        """
        path = self._run_path(run.id)
        path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
        return path

    def load(self, run_id: str) -> ResearchPipelineRun:
        """Load the run identified by *run_id*.

        Raises:
            FileNotFoundError: If no run with that id exists in root_dir.
        """
        path = self._run_path(run_id)
        if not path.exists():
            raise FileNotFoundError(
                f"No pipeline run found with id '{run_id}' in {self._root}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return ResearchPipelineRun.from_dict(data)

    def list_runs(self) -> list[ResearchPipelineRun]:
        """Return all stored runs ordered by ``created_at`` (oldest first)."""
        runs: list[ResearchPipelineRun] = []
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                runs.append(ResearchPipelineRun.from_dict(data))
            except (json.JSONDecodeError, KeyError, ValueError):
                pass  # skip corrupt or unrelated JSON files
        runs.sort(key=lambda r: r.created_at)
        return runs

    def exists(self, run_id: str) -> bool:
        """Return True if a run with *run_id* is stored in root_dir."""
        return self._run_path(run_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_path(self, run_id: str) -> Path:
        return self._root / f"{run_id}.json"
