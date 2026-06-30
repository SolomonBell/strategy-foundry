"""Tests for ResearchKnowledgeContext and its integration with hypothesis generation — Phase 16B.

Coverage:
  ResearchKnowledgeContext.build_context():
  - Empty store returns [].
  - Single entry returned as-is.
  - All entries returned when count <= max_entries.
  - max_entries caps the result to the newest entries.
  - Returns entries in oldest-first order.
  - Default max_entries is 10.
  - corpus parameter is accepted (future-compatibility).
  - Deterministic: same store + corpus → same result.
  - No network calls.

  Prompt builder (_HYPOTHESIS_SYSTEM):
  - Contains 'Previous Research Findings' guidance.
  - Contains instruction to build on successful strategies.
  - Contains instruction to avoid failed approaches.
  - build_hypothesis_request still returns exactly 2 messages (regression).

  AIHypothesisService with knowledge_context:
  - Works without knowledge_context (backward-compatible).
  - Works with knowledge_context injected.
  - Empty store: 'Previous Research Findings' NOT in research_context.
  - Non-empty store: 'Previous Research Findings' in research_context.
  - Entry title appears in research_context.
  - Entry summary appears in research_context.
  - Entry confidence appears in research_context.
  - Entry tags appear in research_context.
  - Supporting evidence appears in research_context.
  - Corpus documents still present in research_context.
  - No network calls.

  Package-level imports.
"""

from __future__ import annotations

import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.llm.ai_hypothesis_service import AIHypothesisService
from src.llm.contracts import HypothesisPromptInput
from src.llm.mock_provider import MockLLMProvider
from src.llm.prompt_builder import LLMPromptBuilder, _HYPOTHESIS_SYSTEM
from src.llm.task_service import LLMTaskService
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType
from src.research_knowledge.knowledge_context import ResearchKnowledgeContext
from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
from src.research_knowledge.knowledge_store import ResearchKnowledgeStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_entry(
    *,
    created_at: datetime | None = None,
    title: str = "momentum — acceptable",
    summary: str = "Strategy scored 70/100.",
    confidence: float = 0.75,
    tags: list[str] | None = None,
    supporting_evidence: dict[str, Any] | None = None,
) -> ResearchKnowledgeEntry:
    entry = ResearchKnowledgeEntry.create(
        source="exec-001",
        title=title,
        summary=summary,
        hypothesis="Past winners outperform.",
        supporting_evidence=supporting_evidence if supporting_evidence is not None else {"sharpe_ratio": 1.2},
        confidence=confidence,
        tags=tags if tags is not None else ["momentum", "passed"],
    )
    if created_at is not None:
        object.__setattr__(entry, "created_at", created_at)
    return entry


def _make_store(tmp_path: Path) -> ResearchKnowledgeStore:
    return ResearchKnowledgeStore(tmp_path / "knowledge")


def _mock_service(knowledge_context: ResearchKnowledgeContext | None = None) -> AIHypothesisService:
    task_service = LLMTaskService(provider=MockLLMProvider())
    return AIHypothesisService(task_service=task_service, knowledge_context=knowledge_context)


def _make_doc(
    title: str = "Momentum Research",
    content: str = "Momentum signals predict future returns.",
) -> ResearchDocument:
    return ResearchDocument(
        title=title,
        document_type=ResearchDocumentType.ACADEMIC_PAPER,
        source="test",
        content=content,
    )


def _make_corpus(*docs: ResearchDocument) -> ResearchCorpus:
    c = ResearchCorpus()
    for doc in docs:
        c.add(doc)
    return c


def _default_corpus() -> ResearchCorpus:
    return _make_corpus(_make_doc())


# ---------------------------------------------------------------------------
# ResearchKnowledgeContext.build_context()
# ---------------------------------------------------------------------------


def test_empty_store_returns_empty_list(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus())
    assert result == []


def test_single_entry_returns_list_of_one(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    entry = _make_entry()
    store.save(entry)
    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus())
    assert len(result) == 1
    assert result[0].id == entry.id


def test_returns_all_when_within_max(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    for _ in range(3):
        store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus(), max_entries=10)
    assert len(result) == 3


def test_max_entries_caps_result(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    for _ in range(5):
        store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus(), max_entries=3)
    assert len(result) == 3


def test_returns_newest_entries_when_capped(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 1, 3, tzinfo=timezone.utc)
    t4 = datetime(2026, 1, 4, tzinfo=timezone.utc)
    t5 = datetime(2026, 1, 5, tzinfo=timezone.utc)

    e1 = _make_entry(created_at=t1, title="oldest")
    e2 = _make_entry(created_at=t2, title="second")
    e3 = _make_entry(created_at=t3, title="third")
    e4 = _make_entry(created_at=t4, title="fourth")
    e5 = _make_entry(created_at=t5, title="newest")

    for e in [e1, e2, e3, e4, e5]:
        store.save(e)

    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus(), max_entries=3)

    ids = {e.id for e in result}
    assert e3.id in ids
    assert e4.id in ids
    assert e5.id in ids
    assert e1.id not in ids
    assert e2.id not in ids


def test_returns_entries_oldest_first_within_selection(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 1, 3, tzinfo=timezone.utc)

    e1 = _make_entry(created_at=t1)
    e2 = _make_entry(created_at=t2)
    e3 = _make_entry(created_at=t3)
    for e in [e1, e2, e3]:
        store.save(e)

    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus(), max_entries=2)

    assert result[0].created_at < result[1].created_at


def test_default_max_entries_is_ten(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    for i in range(15):
        t = datetime(2026, 1, i + 1, tzinfo=timezone.utc)
        store.save(_make_entry(created_at=t))
    ctx = ResearchKnowledgeContext(store)
    result = ctx.build_context(_default_corpus())
    assert len(result) == 10


def test_corpus_parameter_accepted(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ctx = ResearchKnowledgeContext(store)
    corpus = _default_corpus()
    result = ctx.build_context(corpus)
    assert isinstance(result, list)


def test_deterministic_same_result_on_repeated_call(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    for _ in range(3):
        store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    corpus = _default_corpus()
    result1 = ctx.build_context(corpus)
    result2 = ctx.build_context(corpus)
    assert [e.id for e in result1] == [e.id for e in result2]


def test_no_network_calls_in_build_context(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    corpus = _default_corpus()

    original = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call during build_context: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        result = ctx.build_context(corpus)
        assert len(result) == 1
    finally:
        socket.getaddrinfo = original


# ---------------------------------------------------------------------------
# Prompt builder — _HYPOTHESIS_SYSTEM content
# ---------------------------------------------------------------------------


def test_hypothesis_system_mentions_previous_research_findings() -> None:
    assert "Previous Research Findings" in _HYPOTHESIS_SYSTEM


def test_hypothesis_system_mentions_build_on_successful() -> None:
    assert "successful" in _HYPOTHESIS_SYSTEM


def test_hypothesis_system_mentions_avoid_failed() -> None:
    assert "failed" in _HYPOTHESIS_SYSTEM


def test_hypothesis_request_still_returns_two_messages() -> None:
    builder = LLMPromptBuilder()
    inp = HypothesisPromptInput(
        research_context="Some context.",
        universe=["SPY"],
        constraints={},
        prior_failures=[],
    )
    req = builder.build_hypothesis_request(inp)
    assert len(req.messages) == 2


def test_hypothesis_system_message_contains_previous_research_findings() -> None:
    builder = LLMPromptBuilder()
    inp = HypothesisPromptInput(
        research_context="Some context.",
        universe=["SPY"],
        constraints={},
        prior_failures=[],
    )
    req = builder.build_hypothesis_request(inp)
    assert "Previous Research Findings" in req.messages[0].content


# ---------------------------------------------------------------------------
# AIHypothesisService — backward compatibility
# ---------------------------------------------------------------------------


def test_service_without_knowledge_context_works(tmp_path: Path) -> None:
    service = _mock_service(knowledge_context=None)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert result.hypothesis_output.hypothesis


def test_service_accepts_knowledge_context_param(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert result.hypothesis_output.hypothesis


# ---------------------------------------------------------------------------
# AIHypothesisService — knowledge section injection
# ---------------------------------------------------------------------------


def test_empty_store_no_findings_section(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "Previous Research Findings" not in result.prompt_input.research_context


def test_non_empty_store_adds_findings_section(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "Previous Research Findings" in result.prompt_input.research_context


def test_findings_section_includes_entry_title(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(title="momentum-252 — strong alpha"))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "momentum-252 — strong alpha" in result.prompt_input.research_context


def test_findings_section_includes_entry_summary(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(summary="Sharpe 1.8, scored 88/100."))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "Sharpe 1.8, scored 88/100." in result.prompt_input.research_context


def test_findings_section_includes_entry_confidence(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(confidence=0.85))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "0.85" in result.prompt_input.research_context


def test_findings_section_includes_entry_tags(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(tags=["high_sharpe", "momentum", "passed"]))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert "high_sharpe" in result.prompt_input.research_context
    assert "momentum" in result.prompt_input.research_context
    assert "passed" in result.prompt_input.research_context


def test_findings_section_includes_supporting_evidence(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(supporting_evidence={"sharpe_ratio": 1.8, "cagr_pct": 12.0}))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    result = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    ctx_text = result.prompt_input.research_context
    assert "sharpe_ratio" in ctx_text
    assert "cagr_pct" in ctx_text


def test_findings_section_supporting_evidence_is_deterministic(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry(supporting_evidence={"z_key": 1, "a_key": 2, "m_key": 3}))
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    r1 = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    r2 = service.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert r1.prompt_input.research_context == r2.prompt_input.research_context


def test_corpus_documents_still_present_with_knowledge_context(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    corpus = _make_corpus(_make_doc(title="Factor Momentum Study", content="Unique marker text."))
    result = service.generate_hypothesis(corpus, universe=["SPY"])
    assert "Factor Momentum Study" in result.prompt_input.research_context
    assert "Unique marker text." in result.prompt_input.research_context


def test_no_network_calls_with_knowledge_context(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.save(_make_entry())
    ctx = ResearchKnowledgeContext(store)
    service = _mock_service(knowledge_context=ctx)
    corpus = _default_corpus()

    original = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        result = service.generate_hypothesis(corpus, universe=["SPY"])
        assert result.hypothesis_output.hypothesis
    finally:
        socket.getaddrinfo = original


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_knowledge_context() -> None:
    from src.research_knowledge import ResearchKnowledgeContext as KC
    assert KC is ResearchKnowledgeContext
