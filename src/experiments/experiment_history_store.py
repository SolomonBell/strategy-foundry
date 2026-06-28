"""Persistent JSON store for ExperimentHistory.

Phase 6D: durable lineage storage. No LLMs, no backtests.

Writes are atomic: the history is serialized to a sibling temp file first,
then renamed over the target path so a crash or exception during serialization
never corrupts the existing file.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from src.experiments.experiment_history import ExperimentHistory

_INDENT = 2
_ENCODING = "utf-8"


class ExperimentHistoryStore:
    """Persists an ExperimentHistory to a single JSON file.

    Args:
        path: Path to the JSON file. The parent directory is created
              automatically on the first save if it does not yet exist.

    Usage::

        store = ExperimentHistoryStore("data/history.json")
        history = store.load()          # empty if file absent
        history.add_root(spec)
        store.save(history)
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> ExperimentHistory:
        """Load the history from disk.

        Returns an empty ExperimentHistory when the file does not exist.

        Raises:
            ValueError: If the file exists but contains invalid JSON or an
                        unrecognised structure that ExperimentHistory cannot
                        deserialise.
        """
        if not self._path.exists():
            return ExperimentHistory()

        try:
            raw = self._path.read_text(encoding=_ENCODING)
        except OSError as exc:
            raise ValueError(f"Could not read history file '{self._path}': {exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"History file '{self._path}' contains invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"History file '{self._path}' must contain a JSON object, "
                f"got {type(data).__name__}."
            )

        try:
            return ExperimentHistory.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"History file '{self._path}' has an unrecognised structure: {exc}"
            ) from exc

    def save(self, history: ExperimentHistory) -> None:
        """Serialize *history* and write it atomically to disk.

        The parent directory is created if it does not exist. The write is
        atomic: a temp file is written first, then renamed over the target.

        Args:
            history: The ExperimentHistory to persist. Not mutated.

        Raises:
            OSError: If the directory cannot be created or the file cannot
                     be written or renamed.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)

        payload = json.dumps(history.to_dict(), indent=_INDENT, sort_keys=True)

        # Write to a sibling temp file then rename — avoids partial writes
        dir_ = self._path.parent
        fd, tmp_path_str = tempfile.mkstemp(
            dir=dir_, prefix=".history_", suffix=".tmp"
        )
        tmp_path = Path(tmp_path_str)
        try:
            with os.fdopen(fd, "w", encoding=_ENCODING) as fh:
                fh.write(payload)
            tmp_path.replace(self._path)
        except Exception:
            # Clean up the temp file if anything goes wrong before rename
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def exists(self) -> bool:
        """Return True if the history file already exists on disk."""
        return self._path.exists()

    @property
    def path(self) -> Path:
        """The resolved path to the JSON file."""
        return self._path
