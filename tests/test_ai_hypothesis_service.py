"""Tests for src/llm/ai_hypothesis_service.py — AIHypothesisService.

Tests verify:
  - research_context is built deterministically from the corpus
  - document metadata (title, type, source, symbols, content) appears in context
  - source_document_ids match the corpus
  - warnings are added for empty corpus and empty document content
  - universe / constraints / prior_failures are forwarded to HypothesisPromptInput
  - serialization round-trip is stable
  - calls are deterministic
  - the service works with any LLMProvider via LLMTaskService
"""

from __future__ import annotations

from src.llm.ai_hypothesis_service import (
    AIHypothesisGenerationResult,
    AIHypothesisService,
)
from src.llm.contracts import HypothesisPromptInput, HypothesisPromptOutput
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.research.document import ResearchCorpus, ResearchDocument, ResearchDocumentType


# ---------------------------------------------------------------------------
# Helpers — test doubles and factory functions
# ---------------------------------------------------------------------------


class _FixedProvider(LLMProvider):
    """Returns a fixed content string for any request."""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed")


def _mock_service() -> AIHypothesisService:
    return AIHypothesisService(task_service=LLMTaskService(provider=MockLLMProvider()))


def _make_doc(
    title: str = "Test Paper",
    document_type: ResearchDocumentType = ResearchDocumentType.ACADEMIC_PAPER,
    source: str = "arXiv:0000",
    content: str = "This paper examines momentum in equity markets.",
    symbols: list[str] | None = None,
) -> ResearchDocument:
    return ResearchDocument(
        title=title,
        document_type=document_type,
        source=source,
        content=content,
        symbols=symbols if symbols is not None else [],
    )


def _make_corpus(*docs: ResearchDocument) -> ResearchCorpus:
    c = ResearchCorpus()
    for d in docs:
        c.add(d)
    return c


def _default_corpus() -> ResearchCorpus:
    return _make_corpus(
        _make_doc(
            title="Momentum Revisited",
            document_type=ResearchDocumentType.ACADEMIC_PAPER,
            source="arXiv:2301.00001",
            content="This paper examines momentum strategies in large-cap equities.",
            symbols=["SPY", "QQQ"],
        )
    )


# ---------------------------------------------------------------------------
# AIHypothesisGenerationResult — construction and defaults
# ---------------------------------------------------------------------------


def test_result_stores_prompt_input():
    svc = _mock_service()
    result = svc.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.prompt_input, HypothesisPromptInput)


def test_result_stores_hypothesis_output():
    svc = _mock_service()
    result = svc.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.hypothesis_output, HypothesisPromptOutput)


def test_result_source_document_ids_is_list():
    svc = _mock_service()
    result = svc.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.source_document_ids, list)


def test_result_warnings_is_list():
    svc = _mock_service()
    result = svc.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# AIHypothesisGenerationResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_keys():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    d = result.to_dict()
    for key in ("prompt_input", "hypothesis_output", "source_document_ids", "warnings"):
        assert key in d, f"Missing key: {key}"


def test_to_dict_prompt_input_is_dict():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["prompt_input"], dict)


def test_to_dict_hypothesis_output_is_dict():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["hypothesis_output"], dict)


def test_to_dict_source_document_ids_is_list():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.to_dict()["source_document_ids"], list)


def test_to_dict_source_ids_are_independent_copy():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    d = result.to_dict()
    d["source_document_ids"].append("injected")
    assert "injected" not in result.source_document_ids


# ---------------------------------------------------------------------------
# AIHypothesisGenerationResult — from_dict round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_basic():
    original = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    restored = AIHypothesisGenerationResult.from_dict(original.to_dict())
    assert restored.hypothesis_output.hypothesis == original.hypothesis_output.hypothesis
    assert restored.source_document_ids == original.source_document_ids


def test_from_dict_round_trip_prompt_input():
    original = _mock_service().generate_hypothesis(
        _default_corpus(), universe=["SPY", "QQQ"]
    )
    restored = AIHypothesisGenerationResult.from_dict(original.to_dict())
    assert restored.prompt_input.universe == ["SPY", "QQQ"]


def test_from_dict_round_trip_warnings():
    corpus = ResearchCorpus()
    original = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    restored = AIHypothesisGenerationResult.from_dict(original.to_dict())
    assert restored.warnings == original.warnings


def test_from_dict_round_trip_research_context():
    original = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    restored = AIHypothesisGenerationResult.from_dict(original.to_dict())
    assert restored.prompt_input.research_context == original.prompt_input.research_context


# ---------------------------------------------------------------------------
# AIHypothesisService — service construction
# ---------------------------------------------------------------------------


def test_service_can_be_constructed():
    svc = _mock_service()
    assert svc is not None


def test_service_returns_result_type():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIHypothesisGenerationResult)


# ---------------------------------------------------------------------------
# AIHypothesisService — research_context content
# ---------------------------------------------------------------------------


def test_research_context_includes_document_title():
    corpus = _make_corpus(_make_doc(title="My Quant Paper"))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert "My Quant Paper" in result.prompt_input.research_context


def test_research_context_includes_document_type():
    corpus = _make_corpus(_make_doc(document_type=ResearchDocumentType.SEC_FILING))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert "sec_filing" in result.prompt_input.research_context


def test_research_context_includes_source():
    corpus = _make_corpus(_make_doc(source="internal://research/2024"))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert "internal://research/2024" in result.prompt_input.research_context


def test_research_context_includes_symbols():
    corpus = _make_corpus(_make_doc(symbols=["TSLA", "NVDA"]))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    ctx = result.prompt_input.research_context
    assert "TSLA" in ctx
    assert "NVDA" in ctx


def test_research_context_includes_content_excerpt():
    corpus = _make_corpus(_make_doc(content="The key insight is momentum persistence."))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert "momentum persistence" in result.prompt_input.research_context


def test_research_context_multiple_documents_both_included():
    corpus = _make_corpus(
        _make_doc(title="Paper A"),
        _make_doc(title="Paper B"),
    )
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    ctx = result.prompt_input.research_context
    assert "Paper A" in ctx
    assert "Paper B" in ctx


def test_research_context_document_order_matches_insertion():
    corpus = _make_corpus(
        _make_doc(title="First"),
        _make_doc(title="Second"),
        _make_doc(title="Third"),
    )
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    ctx = result.prompt_input.research_context
    pos_first = ctx.index("First")
    pos_second = ctx.index("Second")
    pos_third = ctx.index("Third")
    assert pos_first < pos_second < pos_third


def test_research_context_long_content_is_truncated():
    from src.llm.ai_hypothesis_service import _CONTENT_EXCERPT_CHARS

    long_content = "X" * (_CONTENT_EXCERPT_CHARS * 2)
    corpus = _make_corpus(_make_doc(content=long_content))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    ctx = result.prompt_input.research_context
    # The excerpt should end with "..." indicating truncation
    assert "..." in ctx


def test_research_context_short_content_not_truncated():
    corpus = _make_corpus(_make_doc(content="Short content."))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    ctx = result.prompt_input.research_context
    assert "Short content." in ctx


def test_research_context_no_symbols_shows_none():
    corpus = _make_corpus(_make_doc(symbols=[]))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert "none" in result.prompt_input.research_context.lower()


def test_research_context_empty_corpus_has_placeholder():
    result = _mock_service().generate_hypothesis(ResearchCorpus(), universe=["SPY"])
    ctx = result.prompt_input.research_context
    assert ctx  # not empty string
    assert len(ctx) > 0


# ---------------------------------------------------------------------------
# AIHypothesisService — source_document_ids
# ---------------------------------------------------------------------------


def test_source_document_ids_match_corpus():
    doc1 = _make_doc(title="A")
    doc2 = _make_doc(title="B")
    corpus = _make_corpus(doc1, doc2)
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert set(result.source_document_ids) == {doc1.id, doc2.id}


def test_source_document_ids_empty_for_empty_corpus():
    result = _mock_service().generate_hypothesis(ResearchCorpus(), universe=["SPY"])
    assert result.source_document_ids == []


def test_source_document_ids_order_matches_insertion():
    doc1 = _make_doc(title="A")
    doc2 = _make_doc(title="B")
    corpus = _make_corpus(doc1, doc2)
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert result.source_document_ids == [doc1.id, doc2.id]


# ---------------------------------------------------------------------------
# AIHypothesisService — warnings
# ---------------------------------------------------------------------------


def test_empty_corpus_produces_warning():
    result = _mock_service().generate_hypothesis(ResearchCorpus(), universe=["SPY"])
    assert any("empty" in w.lower() for w in result.warnings)


def test_empty_document_content_produces_warning():
    corpus = _make_corpus(_make_doc(content=""))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert any("empty content" in w.lower() for w in result.warnings)


def test_whitespace_only_content_produces_warning():
    corpus = _make_corpus(_make_doc(content="   \n\t  "))
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert any("empty content" in w.lower() for w in result.warnings)


def test_no_warnings_for_complete_corpus():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert result.warnings == []


def test_warning_includes_document_title():
    doc = _make_doc(title="Problematic Paper", content="")
    corpus = _make_corpus(doc)
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert any("Problematic Paper" in w for w in result.warnings)


def test_multiple_empty_content_docs_each_get_warning():
    doc1 = _make_doc(title="A", content="")
    doc2 = _make_doc(title="B", content="")
    corpus = _make_corpus(doc1, doc2)
    result = _mock_service().generate_hypothesis(corpus, universe=["SPY"])
    assert len(result.warnings) >= 2


# ---------------------------------------------------------------------------
# AIHypothesisService — prompt input parameters
# ---------------------------------------------------------------------------


def test_universe_forwarded_to_prompt_input():
    result = _mock_service().generate_hypothesis(
        _default_corpus(), universe=["SPY", "QQQ", "IWM"]
    )
    assert result.prompt_input.universe == ["SPY", "QQQ", "IWM"]


def test_constraints_forwarded_to_prompt_input():
    result = _mock_service().generate_hypothesis(
        _default_corpus(),
        universe=["SPY"],
        constraints={"max_drawdown": -0.15},
    )
    assert result.prompt_input.constraints == {"max_drawdown": -0.15}


def test_prior_failures_forwarded_to_prompt_input():
    result = _mock_service().generate_hypothesis(
        _default_corpus(),
        universe=["SPY"],
        prior_failures=["SMA crossover failed OOS"],
    )
    assert result.prompt_input.prior_failures == ["SMA crossover failed OOS"]


def test_none_constraints_defaults_to_empty_dict():
    result = _mock_service().generate_hypothesis(
        _default_corpus(), universe=["SPY"], constraints=None
    )
    assert result.prompt_input.constraints == {}


def test_none_prior_failures_defaults_to_empty_list():
    result = _mock_service().generate_hypothesis(
        _default_corpus(), universe=["SPY"], prior_failures=None
    )
    assert result.prompt_input.prior_failures == []


def test_universe_not_mutated_by_service():
    u = ["SPY", "GLD"]
    _mock_service().generate_hypothesis(_default_corpus(), universe=u)
    assert u == ["SPY", "GLD"]


# ---------------------------------------------------------------------------
# AIHypothesisService — determinism
# ---------------------------------------------------------------------------


def test_deterministic_research_context_same_corpus():
    corpus = _default_corpus()
    svc = _mock_service()
    r1 = svc.generate_hypothesis(corpus, universe=["SPY"])
    r2 = svc.generate_hypothesis(corpus, universe=["SPY"])
    assert r1.prompt_input.research_context == r2.prompt_input.research_context


def test_deterministic_source_document_ids():
    corpus = _default_corpus()
    svc = _mock_service()
    r1 = svc.generate_hypothesis(corpus, universe=["SPY"])
    r2 = svc.generate_hypothesis(corpus, universe=["SPY"])
    assert r1.source_document_ids == r2.source_document_ids


def test_deterministic_hypothesis_output():
    corpus = _default_corpus()
    svc = _mock_service()
    r1 = svc.generate_hypothesis(corpus, universe=["SPY"])
    r2 = svc.generate_hypothesis(corpus, universe=["SPY"])
    assert r1.hypothesis_output.hypothesis == r2.hypothesis_output.hypothesis


# ---------------------------------------------------------------------------
# AIHypothesisService — provider-agnostic behavior
# ---------------------------------------------------------------------------


def test_works_with_mock_provider():
    result = _mock_service().generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result, AIHypothesisGenerationResult)


def test_works_with_fixed_provider():
    from src.llm.mock_provider import MockLLMProvider
    from src.llm.prompt_builder import LLMPromptBuilder

    mock = MockLLMProvider()
    builder = LLMPromptBuilder()
    from src.llm.contracts import HypothesisPromptInput as HPI
    req = builder.build_hypothesis_request(HPI(research_context="x"))
    canned = mock.complete(req).content

    svc = AIHypothesisService(
        task_service=LLMTaskService(provider=_FixedProvider(canned))
    )
    result = svc.generate_hypothesis(_default_corpus(), universe=["SPY"])
    assert isinstance(result.hypothesis_output.hypothesis, str)
    assert result.hypothesis_output.hypothesis
