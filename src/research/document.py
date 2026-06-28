"""Research document model for Strategy Foundry.

Defines data structures for storing and querying research inputs that
can later feed LLM-backed analysis pipelines.

No network calls, no scraping, no external APIs — data model only.

Types defined here:

    ResearchDocumentType   Enum of document categories
    ResearchDocument       Single research document dataclass
    ResearchCorpus         Ordered, searchable collection of documents
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class ResearchDocumentType(str, Enum):
    """Category of a research document."""

    ACADEMIC_PAPER = "academic_paper"
    SEC_FILING = "sec_filing"
    EARNINGS_TRANSCRIPT = "earnings_transcript"
    NEWS = "news"
    BLOG = "blog"
    MARKET_COMMENTARY = "market_commentary"
    INTERNAL_NOTE = "internal_note"
    OTHER = "other"


@dataclass
class ResearchDocument:
    """A single research document.

    Required at construction: title, document_type, source, content.
    id is auto-generated as a UUID if not provided.
    """

    title: str
    document_type: ResearchDocumentType
    source: str
    content: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    published_at: datetime | None = None
    symbols: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "document_type": self.document_type.value,
            "source": self.source,
            "content": self.content,
            "published_at": (
                self.published_at.isoformat() if self.published_at is not None else None
            ),
            "symbols": list(self.symbols),
            "authors": list(self.authors),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchDocument:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            document_type=ResearchDocumentType(data["document_type"]),
            source=str(data["source"]),
            content=str(data["content"]),
            published_at=(
                datetime.fromisoformat(data["published_at"])
                if data.get("published_at") is not None
                else None
            ),
            symbols=list(data.get("symbols", [])),
            authors=list(data.get("authors", [])),
            metadata=dict(data.get("metadata", {})),
        )


class ResearchCorpus:
    """An ordered, searchable collection of ResearchDocuments.

    Documents are stored in insertion order and indexed by id for O(1)
    lookup. All query results preserve insertion order.

    Usage::

        corpus = ResearchCorpus()
        corpus.add(doc)
        found = corpus.find_by_symbol("SPY")
    """

    def __init__(self) -> None:
        self._documents: list[ResearchDocument] = []
        self._by_id: dict[str, int] = {}

    @property
    def documents(self) -> list[ResearchDocument]:
        """Return a copy of all documents in insertion order."""
        return list(self._documents)

    def add(self, document: ResearchDocument) -> None:
        """Add *document* to the corpus.

        Raises:
            ValueError: If a document with the same id is already present.
        """
        if document.id in self._by_id:
            raise ValueError(f"Document '{document.id}' is already in the corpus.")
        self._by_id[document.id] = len(self._documents)
        self._documents.append(document)

    def remove(self, document_id: str) -> None:
        """Remove the document with *document_id* from the corpus.

        Raises:
            KeyError: If no document with that id exists.
        """
        if document_id not in self._by_id:
            raise KeyError(f"Document '{document_id}' not found in corpus.")
        self._documents = [d for d in self._documents if d.id != document_id]
        self._by_id = {d.id: i for i, d in enumerate(self._documents)}

    def find_by_id(self, document_id: str) -> ResearchDocument | None:
        """Return the document with *document_id*, or None if not found."""
        idx = self._by_id.get(document_id)
        if idx is None:
            return None
        return self._documents[idx]

    def find_by_symbol(self, symbol: str) -> list[ResearchDocument]:
        """Return all documents whose symbols list contains *symbol*."""
        return [d for d in self._documents if symbol in d.symbols]

    def find_by_document_type(
        self, document_type: ResearchDocumentType
    ) -> list[ResearchDocument]:
        """Return all documents of *document_type* in insertion order."""
        return [d for d in self._documents if d.document_type == document_type]

    def to_dict(self) -> dict[str, Any]:
        return {"documents": [d.to_dict() for d in self._documents]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchCorpus:
        corpus = cls()
        for doc_data in data.get("documents", []):
            corpus.add(ResearchDocument.from_dict(doc_data))
        return corpus
