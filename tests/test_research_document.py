"""Tests for src/research/document.py — ResearchDocument and ResearchCorpus."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_doc(
    title: str = "Test Paper",
    document_type: ResearchDocumentType = ResearchDocumentType.ACADEMIC_PAPER,
    source: str = "arXiv:1234",
    content: str = "This paper explores momentum strategies.",
    symbols: list[str] | None = None,
    authors: list[str] | None = None,
) -> ResearchDocument:
    return ResearchDocument(
        title=title,
        document_type=document_type,
        source=source,
        content=content,
        symbols=symbols if symbols is not None else [],
        authors=authors if authors is not None else [],
    )


# ---------------------------------------------------------------------------
# ResearchDocumentType
# ---------------------------------------------------------------------------


def test_all_document_types_exist():
    values = {t.value for t in ResearchDocumentType}
    assert values == {
        "academic_paper",
        "sec_filing",
        "earnings_transcript",
        "news",
        "blog",
        "market_commentary",
        "internal_note",
        "other",
    }


def test_document_type_is_str_enum():
    assert isinstance(ResearchDocumentType.ACADEMIC_PAPER, str)


def test_document_type_from_value():
    assert ResearchDocumentType("academic_paper") == ResearchDocumentType.ACADEMIC_PAPER


def test_document_type_round_trip_all_values():
    for dt in ResearchDocumentType:
        assert ResearchDocumentType(dt.value) == dt


# ---------------------------------------------------------------------------
# ResearchDocument — construction
# ---------------------------------------------------------------------------


def test_document_construction_with_required_fields():
    doc = ResearchDocument(
        title="Momentum",
        document_type=ResearchDocumentType.BLOG,
        source="https://example.com",
        content="Full text here.",
    )
    assert doc.title == "Momentum"
    assert doc.document_type == ResearchDocumentType.BLOG
    assert doc.source == "https://example.com"
    assert doc.content == "Full text here."


def test_document_id_auto_generated():
    doc = _make_doc()
    assert isinstance(doc.id, str) and doc.id


def test_document_id_unique_per_instance():
    assert _make_doc().id != _make_doc().id


def test_document_published_at_default_is_none():
    assert _make_doc().published_at is None


def test_document_symbols_default_is_empty():
    doc = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    assert doc.symbols == []


def test_document_authors_default_is_empty():
    doc = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    assert doc.authors == []


def test_document_metadata_default_is_empty():
    doc = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    assert doc.metadata == {}


def test_document_symbols_not_shared_between_instances():
    doc1 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc2 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc1.symbols.append("SPY")
    assert doc2.symbols == []


def test_document_authors_not_shared_between_instances():
    doc1 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc2 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc1.authors.append("Alice")
    assert doc2.authors == []


def test_document_metadata_not_shared_between_instances():
    doc1 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc2 = ResearchDocument(
        title="T", document_type=ResearchDocumentType.NEWS, source="s", content="c"
    )
    doc1.metadata["key"] = "val"
    assert doc2.metadata == {}


# ---------------------------------------------------------------------------
# ResearchDocument — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_keys():
    d = _make_doc().to_dict()
    for key in ("id", "title", "document_type", "source", "content",
                "published_at", "symbols", "authors", "metadata"):
        assert key in d, f"Missing key: {key}"


def test_to_dict_document_type_is_string():
    d = _make_doc().to_dict()
    assert isinstance(d["document_type"], str)


def test_to_dict_published_at_none_when_unset():
    assert _make_doc().to_dict()["published_at"] is None


def test_to_dict_published_at_is_isoformat_string():
    ts = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
    doc = _make_doc()
    doc.published_at = ts
    result = doc.to_dict()["published_at"]
    assert isinstance(result, str)
    assert "2024-01-15" in result


def test_to_dict_symbols_is_independent_copy():
    doc = _make_doc(symbols=["SPY"])
    d = doc.to_dict()
    d["symbols"].append("QQQ")
    assert doc.symbols == ["SPY"]


def test_to_dict_metadata_is_independent_copy():
    doc = _make_doc()
    doc.metadata["key"] = "val"
    d = doc.to_dict()
    d["metadata"]["extra"] = "x"
    assert "extra" not in doc.metadata


# ---------------------------------------------------------------------------
# ResearchDocument — from_dict / round-trip
# ---------------------------------------------------------------------------


def test_round_trip_basic():
    original = _make_doc(
        title="SMA Crossover Study",
        source="internal",
        content="Full text here.",
        symbols=["SPY", "GLD"],
        authors=["Alice", "Bob"],
    )
    original.metadata["doi"] = "10.1234/example"
    restored = ResearchDocument.from_dict(original.to_dict())
    assert restored.id == original.id
    assert restored.title == original.title
    assert restored.document_type == original.document_type
    assert restored.source == original.source
    assert restored.content == original.content
    assert restored.symbols == original.symbols
    assert restored.authors == original.authors
    assert restored.metadata == original.metadata


def test_round_trip_published_at_none():
    doc = _make_doc()
    assert ResearchDocument.from_dict(doc.to_dict()).published_at is None


def test_round_trip_published_at_with_timezone():
    ts = datetime(2024, 6, 1, 9, 30, 0, tzinfo=timezone.utc)
    doc = _make_doc()
    doc.published_at = ts
    restored = ResearchDocument.from_dict(doc.to_dict())
    assert restored.published_at == ts


def test_round_trip_all_document_types():
    for dt in ResearchDocumentType:
        doc = ResearchDocument(
            title="T", document_type=dt, source="s", content="c"
        )
        restored = ResearchDocument.from_dict(doc.to_dict())
        assert restored.document_type == dt


# ---------------------------------------------------------------------------
# ResearchCorpus — construction and documents property
# ---------------------------------------------------------------------------


def test_corpus_starts_empty():
    assert ResearchCorpus().documents == []


def test_corpus_documents_returns_independent_copy():
    corpus = ResearchCorpus()
    corpus.add(_make_doc())
    snapshot = corpus.documents
    snapshot.append(_make_doc())
    assert len(corpus.documents) == 1


# ---------------------------------------------------------------------------
# ResearchCorpus — add
# ---------------------------------------------------------------------------


def test_corpus_add_increases_count():
    corpus = ResearchCorpus()
    corpus.add(_make_doc())
    assert len(corpus.documents) == 1


def test_corpus_add_two_documents():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="A"))
    corpus.add(_make_doc(title="B"))
    assert len(corpus.documents) == 2


def test_corpus_add_duplicate_id_raises_value_error():
    corpus = ResearchCorpus()
    doc = _make_doc()
    corpus.add(doc)
    with pytest.raises(ValueError, match=doc.id):
        corpus.add(doc)


def test_corpus_add_preserves_insertion_order():
    corpus = ResearchCorpus()
    docs = [_make_doc(title=f"Doc{i}") for i in range(3)]
    for d in docs:
        corpus.add(d)
    assert [d.title for d in corpus.documents] == ["Doc0", "Doc1", "Doc2"]


# ---------------------------------------------------------------------------
# ResearchCorpus — remove
# ---------------------------------------------------------------------------


def test_corpus_remove_decreases_count():
    corpus = ResearchCorpus()
    doc = _make_doc()
    corpus.add(doc)
    corpus.remove(doc.id)
    assert corpus.documents == []


def test_corpus_remove_correct_document():
    corpus = ResearchCorpus()
    doc_a = _make_doc(title="A")
    doc_b = _make_doc(title="B")
    corpus.add(doc_a)
    corpus.add(doc_b)
    corpus.remove(doc_a.id)
    remaining = corpus.documents
    assert len(remaining) == 1
    assert remaining[0].title == "B"


def test_corpus_remove_nonexistent_raises_key_error():
    corpus = ResearchCorpus()
    with pytest.raises(KeyError):
        corpus.remove("nonexistent-id")


def test_corpus_remove_then_add_same_id_does_not_raise():
    corpus = ResearchCorpus()
    doc = _make_doc()
    corpus.add(doc)
    corpus.remove(doc.id)
    corpus.add(doc)
    assert len(corpus.documents) == 1


# ---------------------------------------------------------------------------
# ResearchCorpus — find_by_id
# ---------------------------------------------------------------------------


def test_find_by_id_returns_document():
    corpus = ResearchCorpus()
    doc = _make_doc()
    corpus.add(doc)
    assert corpus.find_by_id(doc.id) is doc


def test_find_by_id_not_found_returns_none():
    assert ResearchCorpus().find_by_id("no-such-id") is None


def test_find_by_id_after_remove_returns_none():
    corpus = ResearchCorpus()
    doc = _make_doc()
    corpus.add(doc)
    corpus.remove(doc.id)
    assert corpus.find_by_id(doc.id) is None


# ---------------------------------------------------------------------------
# ResearchCorpus — find_by_symbol
# ---------------------------------------------------------------------------


def test_find_by_symbol_returns_matching_documents():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="SPY+GLD", symbols=["SPY", "GLD"]))
    corpus.add(_make_doc(title="GLD only", symbols=["GLD"]))
    corpus.add(_make_doc(title="no symbols"))
    found = corpus.find_by_symbol("SPY")
    assert len(found) == 1
    assert found[0].title == "SPY+GLD"


def test_find_by_symbol_not_found_returns_empty_list():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(symbols=["SPY"]))
    assert corpus.find_by_symbol("QQQ") == []


def test_find_by_symbol_empty_corpus_returns_empty_list():
    assert ResearchCorpus().find_by_symbol("SPY") == []


def test_find_by_symbol_preserves_insertion_order():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="First", symbols=["SPY"]))
    corpus.add(_make_doc(title="Second", symbols=["SPY"]))
    found = corpus.find_by_symbol("SPY")
    assert [d.title for d in found] == ["First", "Second"]


# ---------------------------------------------------------------------------
# ResearchCorpus — find_by_document_type
# ---------------------------------------------------------------------------


def test_find_by_document_type_returns_matching():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="Paper", document_type=ResearchDocumentType.ACADEMIC_PAPER))
    corpus.add(_make_doc(title="News", document_type=ResearchDocumentType.NEWS))
    found = corpus.find_by_document_type(ResearchDocumentType.ACADEMIC_PAPER)
    assert len(found) == 1
    assert found[0].title == "Paper"


def test_find_by_document_type_not_found_returns_empty_list():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(document_type=ResearchDocumentType.NEWS))
    assert corpus.find_by_document_type(ResearchDocumentType.SEC_FILING) == []


def test_find_by_document_type_multiple_results():
    corpus = ResearchCorpus()
    for i in range(3):
        corpus.add(_make_doc(title=f"Note{i}", document_type=ResearchDocumentType.INTERNAL_NOTE))
    corpus.add(_make_doc(document_type=ResearchDocumentType.NEWS))
    found = corpus.find_by_document_type(ResearchDocumentType.INTERNAL_NOTE)
    assert len(found) == 3


def test_find_by_document_type_preserves_insertion_order():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="First", document_type=ResearchDocumentType.BLOG))
    corpus.add(_make_doc(title="Second", document_type=ResearchDocumentType.BLOG))
    found = corpus.find_by_document_type(ResearchDocumentType.BLOG)
    assert [d.title for d in found] == ["First", "Second"]


# ---------------------------------------------------------------------------
# ResearchCorpus — serialization
# ---------------------------------------------------------------------------


def test_corpus_to_dict_empty():
    assert ResearchCorpus().to_dict() == {"documents": []}


def test_corpus_to_dict_with_documents():
    corpus = ResearchCorpus()
    corpus.add(_make_doc(title="A"))
    corpus.add(_make_doc(title="B"))
    assert len(corpus.to_dict()["documents"]) == 2


def test_corpus_from_dict_empty():
    assert ResearchCorpus.from_dict({"documents": []}).documents == []


def test_corpus_round_trip_populated():
    corpus = ResearchCorpus()
    doc1 = _make_doc(title="First", symbols=["SPY"], authors=["Alice"])
    doc2 = _make_doc(title="Second", document_type=ResearchDocumentType.NEWS)
    corpus.add(doc1)
    corpus.add(doc2)

    restored = ResearchCorpus.from_dict(corpus.to_dict())
    assert len(restored.documents) == 2
    r1 = restored.documents[0]
    assert r1.title == "First"
    assert r1.symbols == ["SPY"]
    assert r1.authors == ["Alice"]
    r2 = restored.documents[1]
    assert r2.title == "Second"
    assert r2.document_type == ResearchDocumentType.NEWS


def test_corpus_round_trip_preserves_insertion_order():
    corpus = ResearchCorpus()
    titles = ["Zeta", "Alpha", "Mu"]
    for t in titles:
        corpus.add(_make_doc(title=t))
    restored = ResearchCorpus.from_dict(corpus.to_dict())
    assert [d.title for d in restored.documents] == titles
