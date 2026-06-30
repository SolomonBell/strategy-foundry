"""Tests for ResearchKnowledgeEntry — Phase 16A.

Coverage:
  - valid property: True when title and summary non-empty.
  - valid property: False when title empty, summary empty, or both empty.
  - to_dict(): all fields present and serialized correctly.
  - from_dict(): all fields restored correctly.
  - from_dict(): optional fields default when absent.
  - Deterministic round-trip: to_dict() → from_dict() preserves all fields.
  - create() factory: auto-generates unique id and UTC created_at.
  - create() factory: optional field defaults.
  - Package-level imports.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_entry(
    *,
    id: str | None = None,
    created_at: datetime | None = None,
    source: str = "exec-result-001",
    title: str = "momentum — acceptable",
    summary: str = "Momentum strategy scored 70/100.",
    hypothesis: str = "Past winners continue to outperform.",
    supporting_evidence: dict[str, Any] | None = None,
    confidence: float = 0.8,
    tags: list[str] | None = None,
) -> ResearchKnowledgeEntry:
    return ResearchKnowledgeEntry(
        id=id or str(uuid.uuid4()),
        created_at=created_at or datetime.now(timezone.utc),
        source=source,
        title=title,
        summary=summary,
        hypothesis=hypothesis,
        supporting_evidence=supporting_evidence if supporting_evidence is not None else {"sharpe_ratio": 1.2},
        confidence=confidence,
        tags=tags if tags is not None else ["momentum", "passed"],
    )


# ---------------------------------------------------------------------------
# valid property
# ---------------------------------------------------------------------------


def test_valid_true_when_title_and_summary_nonempty() -> None:
    entry = _make_entry(title="some title", summary="some summary")
    assert entry.valid is True


def test_valid_false_when_title_empty() -> None:
    entry = _make_entry(title="", summary="some summary")
    assert entry.valid is False


def test_valid_false_when_title_whitespace() -> None:
    entry = _make_entry(title="   ", summary="some summary")
    assert entry.valid is False


def test_valid_false_when_summary_empty() -> None:
    entry = _make_entry(title="some title", summary="")
    assert entry.valid is False


def test_valid_false_when_summary_whitespace() -> None:
    entry = _make_entry(title="some title", summary="   ")
    assert entry.valid is False


def test_valid_false_when_both_empty() -> None:
    entry = _make_entry(title="", summary="")
    assert entry.valid is False


# ---------------------------------------------------------------------------
# to_dict(): field presence
# ---------------------------------------------------------------------------


def test_to_dict_has_id() -> None:
    entry = _make_entry()
    assert "id" in entry.to_dict()


def test_to_dict_has_created_at() -> None:
    entry = _make_entry()
    assert "created_at" in entry.to_dict()


def test_to_dict_has_source() -> None:
    entry = _make_entry()
    assert "source" in entry.to_dict()


def test_to_dict_has_title() -> None:
    entry = _make_entry()
    assert "title" in entry.to_dict()


def test_to_dict_has_summary() -> None:
    entry = _make_entry()
    assert "summary" in entry.to_dict()


def test_to_dict_has_hypothesis() -> None:
    entry = _make_entry()
    assert "hypothesis" in entry.to_dict()


def test_to_dict_has_supporting_evidence() -> None:
    entry = _make_entry()
    assert "supporting_evidence" in entry.to_dict()


def test_to_dict_has_confidence() -> None:
    entry = _make_entry()
    assert "confidence" in entry.to_dict()


def test_to_dict_has_tags() -> None:
    entry = _make_entry()
    assert "tags" in entry.to_dict()


# ---------------------------------------------------------------------------
# to_dict(): serialization types
# ---------------------------------------------------------------------------


def test_to_dict_id_is_string() -> None:
    entry = _make_entry()
    assert isinstance(entry.to_dict()["id"], str)


def test_to_dict_created_at_is_iso_string() -> None:
    entry = _make_entry()
    iso = entry.to_dict()["created_at"]
    assert isinstance(iso, str)
    parsed = datetime.fromisoformat(iso)
    assert parsed == entry.created_at


def test_to_dict_supporting_evidence_is_dict() -> None:
    entry = _make_entry(supporting_evidence={"sharpe_ratio": 1.5, "score": 72.0})
    assert isinstance(entry.to_dict()["supporting_evidence"], dict)


def test_to_dict_tags_is_list() -> None:
    entry = _make_entry(tags=["momentum", "passed"])
    assert isinstance(entry.to_dict()["tags"], list)


def test_to_dict_confidence_is_float() -> None:
    entry = _make_entry(confidence=0.75)
    assert isinstance(entry.to_dict()["confidence"], float)


# ---------------------------------------------------------------------------
# to_dict(): value accuracy
# ---------------------------------------------------------------------------


def test_to_dict_id_matches() -> None:
    entry = _make_entry()
    assert entry.to_dict()["id"] == entry.id


def test_to_dict_source_matches() -> None:
    entry = _make_entry(source="src-abc-123")
    assert entry.to_dict()["source"] == "src-abc-123"


def test_to_dict_title_matches() -> None:
    entry = _make_entry(title="my title")
    assert entry.to_dict()["title"] == "my title"


def test_to_dict_summary_matches() -> None:
    entry = _make_entry(summary="my summary")
    assert entry.to_dict()["summary"] == "my summary"


def test_to_dict_hypothesis_matches() -> None:
    entry = _make_entry(hypothesis="my hypothesis")
    assert entry.to_dict()["hypothesis"] == "my hypothesis"


def test_to_dict_confidence_matches() -> None:
    entry = _make_entry(confidence=0.65)
    assert entry.to_dict()["confidence"] == 0.65


def test_to_dict_tags_matches() -> None:
    entry = _make_entry(tags=["a", "b", "c"])
    assert entry.to_dict()["tags"] == ["a", "b", "c"]


def test_to_dict_supporting_evidence_values_preserved() -> None:
    ev = {"sharpe_ratio": 1.2, "cagr_pct": 8.5}
    entry = _make_entry(supporting_evidence=ev)
    d = entry.to_dict()["supporting_evidence"]
    assert d["sharpe_ratio"] == 1.2
    assert d["cagr_pct"] == 8.5


# ---------------------------------------------------------------------------
# from_dict(): round-trip
# ---------------------------------------------------------------------------


def test_from_dict_restores_id() -> None:
    entry = _make_entry()
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.id == entry.id


def test_from_dict_restores_created_at() -> None:
    entry = _make_entry()
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.created_at == entry.created_at


def test_from_dict_restores_source() -> None:
    entry = _make_entry(source="exec-xyz")
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.source == "exec-xyz"


def test_from_dict_restores_title() -> None:
    entry = _make_entry(title="restored title")
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.title == "restored title"


def test_from_dict_restores_summary() -> None:
    entry = _make_entry(summary="restored summary")
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.summary == "restored summary"


def test_from_dict_restores_hypothesis() -> None:
    entry = _make_entry(hypothesis="restored hypothesis")
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.hypothesis == "restored hypothesis"


def test_from_dict_restores_confidence() -> None:
    entry = _make_entry(confidence=0.42)
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.confidence == 0.42


def test_from_dict_restores_tags() -> None:
    entry = _make_entry(tags=["x", "y"])
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.tags == ["x", "y"]


def test_from_dict_restores_supporting_evidence() -> None:
    ev = {"sharpe_ratio": 1.8, "total_trades": 42}
    entry = _make_entry(supporting_evidence=ev)
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.supporting_evidence["sharpe_ratio"] == 1.8
    assert restored.supporting_evidence["total_trades"] == 42


def test_from_dict_restores_valid_true() -> None:
    entry = _make_entry(title="non-empty", summary="also non-empty")
    restored = ResearchKnowledgeEntry.from_dict(entry.to_dict())
    assert restored.valid is True


def test_from_dict_missing_supporting_evidence_defaults_to_empty_dict() -> None:
    data = _make_entry().to_dict()
    del data["supporting_evidence"]
    restored = ResearchKnowledgeEntry.from_dict(data)
    assert restored.supporting_evidence == {}


def test_from_dict_missing_tags_defaults_to_empty_list() -> None:
    data = _make_entry().to_dict()
    del data["tags"]
    restored = ResearchKnowledgeEntry.from_dict(data)
    assert restored.tags == []


# ---------------------------------------------------------------------------
# create() factory
# ---------------------------------------------------------------------------


def test_create_generates_id() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    assert isinstance(entry.id, str)
    assert len(entry.id) > 0


def test_create_id_is_valid_uuid() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    uuid.UUID(entry.id)  # must not raise


def test_create_two_entries_have_different_ids() -> None:
    e1 = ResearchKnowledgeEntry.create(source="s", title="t", summary="s", hypothesis="h")
    e2 = ResearchKnowledgeEntry.create(source="s", title="t", summary="s", hypothesis="h")
    assert e1.id != e2.id


def test_create_created_at_is_utc() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    assert entry.created_at.tzinfo is not None
    assert entry.created_at.tzinfo == timezone.utc


def test_create_defaults_supporting_evidence_to_empty() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    assert entry.supporting_evidence == {}


def test_create_defaults_tags_to_empty() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    assert entry.tags == []


def test_create_defaults_confidence_to_zero() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h"
    )
    assert entry.confidence == 0.0


def test_create_accepts_supporting_evidence() -> None:
    ev = {"sharpe_ratio": 1.1}
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h",
        supporting_evidence=ev,
    )
    assert entry.supporting_evidence["sharpe_ratio"] == 1.1


def test_create_accepts_tags() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h",
        tags=["momentum", "passed"],
    )
    assert "momentum" in entry.tags
    assert "passed" in entry.tags


def test_create_accepts_confidence() -> None:
    entry = ResearchKnowledgeEntry.create(
        source="s", title="t", summary="s", hypothesis="h",
        confidence=0.9,
    )
    assert entry.confidence == 0.9


# ---------------------------------------------------------------------------
# Full round-trip
# ---------------------------------------------------------------------------


def test_full_round_trip_preserves_all_fields() -> None:
    ev = {"sharpe_ratio": 1.5, "cagr_pct": 10.0, "total_trades": 30}
    original = ResearchKnowledgeEntry.create(
        source="exec-rt-001",
        title="momentum — strong",
        summary="Strategy passed with Sharpe 1.5.",
        hypothesis="Momentum persists over 252-day windows.",
        supporting_evidence=ev,
        confidence=0.85,
        tags=["momentum", "high_sharpe", "passed"],
    )
    restored = ResearchKnowledgeEntry.from_dict(original.to_dict())

    assert restored.id == original.id
    assert restored.created_at == original.created_at
    assert restored.source == original.source
    assert restored.title == original.title
    assert restored.summary == original.summary
    assert restored.hypothesis == original.hypothesis
    assert restored.supporting_evidence == original.supporting_evidence
    assert restored.confidence == original.confidence
    assert restored.tags == original.tags
    assert restored.valid == original.valid


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_entry() -> None:
    from src.research_knowledge import ResearchKnowledgeEntry as E
    assert E is ResearchKnowledgeEntry
