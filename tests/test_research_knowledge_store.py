"""Tests for ResearchKnowledgeStore — Phase 16A.

All tests use pytest's tmp_path fixture for isolated, temporary directories.
No network calls.  No LLM providers.

Coverage:
  - Store creates root directory if absent.
  - Store accepts existing directory and string path.
  - save(): returns Path, filename is {entry.id}.json, file contains valid JSON.
  - save(): overwrites an existing entry with the same id.
  - load(): round-trip restore of all fields.
  - load() missing entry: raises FileNotFoundError with id in message.
  - exists(): True after save, False before save, False for different id.
  - list_entries(): empty dir, single, multiple, ordered by created_at.
  - list_entries(): corrupt JSON skipped silently.
  - list_entries(): unrelated JSON skipped silently.
  - No network calls during store operations.
  - Package-level imports.
"""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
from src.research_knowledge.knowledge_store import ResearchKnowledgeStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_entry(
    *,
    created_at: datetime | None = None,
    source: str = "exec-001",
    title: str = "momentum — acceptable",
    summary: str = "Strategy scored 65/100.",
    confidence: float = 0.75,
    tags: list[str] | None = None,
) -> ResearchKnowledgeEntry:
    entry = ResearchKnowledgeEntry.create(
        source=source,
        title=title,
        summary=summary,
        hypothesis="Past winners continue to outperform.",
        supporting_evidence={"sharpe_ratio": 1.0, "cagr_pct": 8.0},
        confidence=confidence,
        tags=tags if tags is not None else ["momentum", "passed"],
    )
    if created_at is not None:
        object.__setattr__(entry, "created_at", created_at)
    return entry


# ---------------------------------------------------------------------------
# Directory creation
# ---------------------------------------------------------------------------


def test_store_creates_root_dir_if_missing(tmp_path: Path) -> None:
    store_dir = tmp_path / "new_subdir" / "knowledge_store"
    ResearchKnowledgeStore(store_dir)
    assert store_dir.exists()


def test_store_creates_deeply_nested_dir(tmp_path: Path) -> None:
    deep = tmp_path / "a" / "b" / "c"
    ResearchKnowledgeStore(deep)
    assert deep.exists()


def test_store_accepts_existing_directory(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    assert store is not None


def test_store_accepts_string_path(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(str(tmp_path))
    assert store is not None


# ---------------------------------------------------------------------------
# save()
# ---------------------------------------------------------------------------


def test_save_returns_path(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    result = store.save(entry)
    assert isinstance(result, Path)


def test_save_creates_file(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    path = store.save(entry)
    assert path.exists()


def test_save_filename_is_entry_id_dot_json(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    path = store.save(entry)
    assert path.name == f"{entry.id}.json"


def test_save_file_contains_valid_json(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    path = store.save(entry)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["id"] == entry.id


def test_save_overwrites_existing_entry(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(confidence=0.5)
    store.save(entry)
    object.__setattr__(entry, "confidence", 0.9)
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.confidence == 0.9


def test_save_overwrite_does_not_create_second_file(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    store.save(entry)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1


# ---------------------------------------------------------------------------
# load()
# ---------------------------------------------------------------------------


def test_load_restores_id(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.id == entry.id


def test_load_restores_created_at(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.created_at == entry.created_at


def test_load_restores_source(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(source="exec-source-xyz")
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.source == "exec-source-xyz"


def test_load_restores_title(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(title="restored title")
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.title == "restored title"


def test_load_restores_summary(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(summary="restored summary text")
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.summary == "restored summary text"


def test_load_restores_confidence(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(confidence=0.63)
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.confidence == 0.63


def test_load_restores_tags(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(tags=["alpha", "beta"])
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.tags == ["alpha", "beta"]


def test_load_restores_supporting_evidence(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = ResearchKnowledgeEntry.create(
        source="s",
        title="t",
        summary="s",
        hypothesis="h",
        supporting_evidence={"sharpe_ratio": 1.8, "total_trades": 55},
    )
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.supporting_evidence["sharpe_ratio"] == 1.8
    assert loaded.supporting_evidence["total_trades"] == 55


def test_load_restores_valid_true(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry(title="non-empty title", summary="non-empty summary")
    store.save(entry)
    loaded = store.load(entry.id)
    assert loaded.valid is True


# ---------------------------------------------------------------------------
# load(): missing entry
# ---------------------------------------------------------------------------


def test_load_missing_raises_file_not_found(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load("nonexistent-entry-id")


def test_load_missing_error_mentions_entry_id(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    missing_id = "ghost-entry-abc-123"
    with pytest.raises(FileNotFoundError, match=missing_id):
        store.load(missing_id)


# ---------------------------------------------------------------------------
# exists()
# ---------------------------------------------------------------------------


def test_exists_true_after_save(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    assert store.exists(entry.id) is True


def test_exists_false_before_save(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    assert store.exists("no-such-entry") is False


def test_exists_false_for_different_id(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    assert store.exists("different-id") is False


# ---------------------------------------------------------------------------
# list_entries()
# ---------------------------------------------------------------------------


def test_list_entries_empty_directory(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    assert store.list_entries() == []


def test_list_entries_single_entry(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    entry = _make_entry()
    store.save(entry)
    entries = store.list_entries()
    assert len(entries) == 1
    assert entries[0].id == entry.id


def test_list_entries_count_matches_saved(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    for _ in range(3):
        store.save(_make_entry())
    assert len(store.list_entries()) == 3


def test_list_entries_contains_saved_ids(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    e1 = _make_entry()
    e2 = _make_entry()
    store.save(e1)
    store.save(e2)
    ids = {e.id for e in store.list_entries()}
    assert e1.id in ids
    assert e2.id in ids


def test_list_entries_ordered_oldest_first(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 3, tzinfo=timezone.utc)
    t3 = datetime(2026, 1, 2, tzinfo=timezone.utc)

    e_a = _make_entry(created_at=t1)
    e_b = _make_entry(created_at=t2)
    e_c = _make_entry(created_at=t3)

    store.save(e_b)
    store.save(e_c)
    store.save(e_a)

    entries = store.list_entries()
    assert entries[0].created_at == t1
    assert entries[1].created_at == t3
    assert entries[2].created_at == t2


def test_list_entries_ignores_corrupt_json(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    (tmp_path / "corrupt.json").write_text("not json {{{", encoding="utf-8")
    entry = _make_entry()
    store.save(entry)
    entries = store.list_entries()
    assert len(entries) == 1
    assert entries[0].id == entry.id


def test_list_entries_ignores_unrelated_json(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    (tmp_path / "unrelated.json").write_text('{"not": "an entry"}', encoding="utf-8")
    entry = _make_entry()
    store.save(entry)
    entries = store.list_entries()
    assert len(entries) == 1
    assert entries[0].id == entry.id


def test_list_entries_ignores_empty_json_object(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    entry = _make_entry()
    store.save(entry)
    entries = store.list_entries()
    assert len(entries) == 1


# ---------------------------------------------------------------------------
# Full round-trip
# ---------------------------------------------------------------------------


def test_round_trip_all_fields_preserved(tmp_path: Path) -> None:
    store = ResearchKnowledgeStore(tmp_path)
    original = ResearchKnowledgeEntry.create(
        source="exec-round-trip-001",
        title="momentum — strong",
        summary="Sharpe 1.8, CAGR 12%, max drawdown 8%, 60 trades. Scored 88/100 (passed).",
        hypothesis="12-month price momentum predicts future outperformance.",
        supporting_evidence={
            "sharpe_ratio": 1.8,
            "cagr_pct": 12.0,
            "max_drawdown_pct": 8.0,
            "total_trades": 60,
            "score": 88.0,
            "passed": True,
        },
        confidence=0.9,
        tags=["momentum", "high_sharpe", "passed", "low_drawdown"],
    )
    store.save(original)
    loaded = store.load(original.id)

    assert loaded.id == original.id
    assert loaded.created_at == original.created_at
    assert loaded.source == original.source
    assert loaded.title == original.title
    assert loaded.summary == original.summary
    assert loaded.hypothesis == original.hypothesis
    assert loaded.supporting_evidence == original.supporting_evidence
    assert loaded.confidence == original.confidence
    assert loaded.tags == original.tags
    assert loaded.valid is True


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls_during_store_operations(tmp_path: Path) -> None:
    original_getaddrinfo = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call during store test: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        store = ResearchKnowledgeStore(tmp_path)
        entry = _make_entry()
        store.save(entry)
        loaded = store.load(entry.id)
        _ = store.list_entries()
        _ = store.exists(entry.id)
        assert loaded.id == entry.id
    finally:
        socket.getaddrinfo = original_getaddrinfo


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_store() -> None:
    from src.research_knowledge import ResearchKnowledgeStore as S
    assert S is ResearchKnowledgeStore
