"""ResearchKnowledgeContext — selects prior knowledge for hypothesis generation.

Retrieves accumulated research findings from the knowledge store and returns
a deterministic, ordered list for inclusion in the hypothesis prompt.

The corpus parameter is accepted for API compatibility and reserved for
future semantic-similarity filtering; it is not used in the initial
implementation.

Classes:
    ResearchKnowledgeContext
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
from src.research_knowledge.knowledge_store import ResearchKnowledgeStore

if TYPE_CHECKING:
    from src.research.document import ResearchCorpus


class ResearchKnowledgeContext:
    """Prepares knowledge entries for injection into hypothesis generation.

    Args:
        knowledge_store: Persistent store to query for prior findings.
    """

    def __init__(self, knowledge_store: ResearchKnowledgeStore) -> None:
        self._store = knowledge_store

    def build_context(
        self,
        corpus: ResearchCorpus,
        max_entries: int = 10,
    ) -> list[ResearchKnowledgeEntry]:
        """Return up to *max_entries* newest entries in oldest-first order.

        When the store holds more records than *max_entries*, the most recently
        created *max_entries* entries are returned in ascending created_at order
        so they read chronologically in the prompt.

        Args:
            corpus:      Research corpus (reserved for future semantic search).
            max_entries: Maximum number of entries to return.

        Returns:
            Entries sorted oldest-first, capped at *max_entries*.
        """
        all_entries = self._store.list_entries()  # already sorted oldest-first
        if len(all_entries) <= max_entries:
            return list(all_entries)
        return list(all_entries[-max_entries:])
