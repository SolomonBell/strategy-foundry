"""ResearchKnowledgeStore — JSON persistence for ResearchKnowledgeEntry records.

One file per entry, stored as ``{entry_id}.json`` under a configurable root
directory.  No LLM calls.  No strategy execution.  Serialization and
file I/O only.

Classes:
    ResearchKnowledgeStore
"""

from __future__ import annotations

import json
from pathlib import Path

from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry


class ResearchKnowledgeStore:
    """Persists ResearchKnowledgeEntry records as JSON files on the local filesystem.

    Each entry is stored as a single JSON file named ``{entry_id}.json`` in
    ``root_dir``.  Saving an entry with an existing id overwrites the previous
    record.

    Args:
        root_dir: Directory in which entry files are stored.  Created if absent.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, entry: ResearchKnowledgeEntry) -> Path:
        """Persist *entry* to disk as ``{entry.id}.json``.

        Returns:
            The Path of the written file.
        """
        path = self._entry_path(entry.id)
        path.write_text(json.dumps(entry.to_dict(), indent=2), encoding="utf-8")
        return path

    def load(self, entry_id: str) -> ResearchKnowledgeEntry:
        """Load the entry identified by *entry_id*.

        Raises:
            FileNotFoundError: If no entry with that id exists in root_dir.
        """
        path = self._entry_path(entry_id)
        if not path.exists():
            raise FileNotFoundError(
                f"No knowledge entry found with id '{entry_id}' in {self._root}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return ResearchKnowledgeEntry.from_dict(data)

    def list_entries(self) -> list[ResearchKnowledgeEntry]:
        """Return all stored entries ordered by ``created_at`` (oldest first)."""
        entries: list[ResearchKnowledgeEntry] = []
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entries.append(ResearchKnowledgeEntry.from_dict(data))
            except (json.JSONDecodeError, KeyError, ValueError):
                pass  # skip corrupt or unrelated JSON files
        entries.sort(key=lambda e: e.created_at)
        return entries

    def exists(self, entry_id: str) -> bool:
        """Return True if an entry with *entry_id* is stored in root_dir."""
        return self._entry_path(entry_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _entry_path(self, entry_id: str) -> Path:
        return self._root / f"{entry_id}.json"
