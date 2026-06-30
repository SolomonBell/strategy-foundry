"""ResearchCampaignStore — JSON persistence for ResearchCampaignResult records.

One file per campaign, stored as ``{campaign_id}.json`` under a configurable
root directory.  No LLM calls.  No strategy execution.  Serialization and
file I/O only.

Classes:
    ResearchCampaignStore
"""

from __future__ import annotations

import json
from pathlib import Path

from src.research_pipeline.research_campaign_runner import ResearchCampaignResult


class ResearchCampaignStore:
    """Persists ResearchCampaignResult records as JSON files on the local filesystem.

    Each result is stored as a single JSON file named ``{campaign_id}.json``
    in ``root_dir``.  Saving a result with an existing id overwrites the
    previous record.

    Args:
        root_dir: Directory in which campaign files are stored.  Created if absent.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def save(self, result: ResearchCampaignResult) -> Path:
        """Persist *result* to disk as ``{result.campaign_id}.json``.

        Returns:
            The Path of the written file.
        """
        path = self._campaign_path(result.campaign_id)
        path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return path

    def load(self, campaign_id: str) -> ResearchCampaignResult:
        """Load the campaign identified by *campaign_id*.

        Raises:
            FileNotFoundError: If no campaign with that id exists in root_dir.
        """
        path = self._campaign_path(campaign_id)
        if not path.exists():
            raise FileNotFoundError(
                f"No campaign result found with id '{campaign_id}' in {self._root}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return ResearchCampaignResult.from_dict(data)

    def list_campaigns(self) -> list[ResearchCampaignResult]:
        """Return all stored campaigns ordered by ``created_at`` (oldest first)."""
        results: list[ResearchCampaignResult] = []
        for path in self._root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                results.append(ResearchCampaignResult.from_dict(data))
            except (json.JSONDecodeError, KeyError, ValueError):
                pass  # skip corrupt or unrelated JSON files
        results.sort(key=lambda r: r.created_at)
        return results

    def exists(self, campaign_id: str) -> bool:
        """Return True if a campaign with *campaign_id* is stored in root_dir."""
        return self._campaign_path(campaign_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _campaign_path(self, campaign_id: str) -> Path:
        return self._root / f"{campaign_id}.json"
