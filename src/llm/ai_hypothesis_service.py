"""AI hypothesis generation service.

Converts a ResearchCorpus into a structured HypothesisPromptInput, calls
LLMTaskService, and returns a structured result:

    ResearchCorpus + universe + constraints + prior_failures
        ↓  _build_research_context()          (deterministic text)
    HypothesisPromptInput
        ↓  LLMTaskService.generate_hypothesis()
    HypothesisPromptOutput
        ↓  AIHypothesisGenerationResult

No autonomous loop.  No backtest.  No scoring.  No strategy generation.
Works with any LLMProvider through LLMTaskService.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.llm.contracts import HypothesisPromptInput, HypothesisPromptOutput
from src.llm.task_service import LLMTaskService
from src.research.document import ResearchCorpus, ResearchDocument

if TYPE_CHECKING:
    from src.research_knowledge.knowledge_context import ResearchKnowledgeContext
    from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry

_CONTENT_EXCERPT_CHARS: int = 500


def _build_knowledge_section(entries: list[ResearchKnowledgeEntry]) -> str:
    """Format knowledge entries as a labeled prompt section."""
    lines = ["## Previous Research Findings"]
    for i, entry in enumerate(entries, start=1):
        lines.append("")
        lines.append(f"[FINDING {i}]")
        lines.append(f"Title: {entry.title}")
        lines.append(f"Summary: {entry.summary}")
        lines.append(f"Confidence: {entry.confidence:.2f}")
        if entry.tags:
            lines.append(f"Tags: {', '.join(entry.tags)}")
        if entry.supporting_evidence:
            ev_parts = [f"{k}={v}" for k, v in sorted(entry.supporting_evidence.items())]
            lines.append(f"Supporting Evidence: {', '.join(ev_parts)}")
    return "\n".join(lines)


@dataclass
class AIHypothesisGenerationResult:
    """Outcome of a single AI hypothesis generation attempt.

    Attributes:
        prompt_input:        The HypothesisPromptInput that was sent to the LLM.
        hypothesis_output:   The structured hypothesis returned by the LLM.
        source_document_ids: IDs of every document in the corpus at call time.
        warnings:            Data-quality warnings about the corpus or its content.
    """

    prompt_input: HypothesisPromptInput
    hypothesis_output: HypothesisPromptOutput
    source_document_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_input": self.prompt_input.to_dict(),
            "hypothesis_output": self.hypothesis_output.to_dict(),
            "source_document_ids": list(self.source_document_ids),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIHypothesisGenerationResult:
        return cls(
            prompt_input=HypothesisPromptInput.from_dict(data["prompt_input"]),
            hypothesis_output=HypothesisPromptOutput.from_dict(data["hypothesis_output"]),
            source_document_ids=list(data.get("source_document_ids", [])),
            warnings=list(data.get("warnings", [])),
        )


class AIHypothesisService:
    """Single-shot AI hypothesis generation from a ResearchCorpus.

    Formats the corpus into a deterministic text block, builds a
    HypothesisPromptInput, and delegates to LLMTaskService.  Returns the
    full context and LLM output in a structured result.

    Args:
        task_service: LLMTaskService wired to any LLMProvider.

    Usage::

        service = AIHypothesisService(task_service=task_service)
        result = service.generate_hypothesis(
            corpus, universe=["SPY"], prior_failures=["tried SMA crossover"]
        )
        print(result.hypothesis_output.hypothesis)
    """

    def __init__(
        self,
        task_service: LLMTaskService,
        knowledge_context: ResearchKnowledgeContext | None = None,
    ) -> None:
        self._task_service = task_service
        self._knowledge_context = knowledge_context

    def generate_hypothesis(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        constraints: dict[str, Any] | None = None,
        prior_failures: list[str] | None = None,
    ) -> AIHypothesisGenerationResult:
        """Generate a hypothesis from the documents in *corpus*.

        Args:
            corpus:         ResearchCorpus to summarise into research_context.
            universe:       Ticker symbols that define the strategy universe.
            constraints:    Hard constraints forwarded to HypothesisPromptInput.
            prior_failures: Previously rejected hypotheses to avoid repeating.

        Returns:
            An AIHypothesisGenerationResult with the prompt, LLM output,
            source document IDs, and any data-quality warnings.
        """
        documents = corpus.documents
        warnings: list[str] = self._collect_warnings(documents)

        research_context = self._build_research_context(documents)
        if self._knowledge_context is not None:
            entries = self._knowledge_context.build_context(corpus)
            if entries:
                research_context = research_context + "\n\n" + _build_knowledge_section(entries)

        prompt_input = HypothesisPromptInput(
            research_context=research_context,
            universe=list(universe),
            constraints=dict(constraints) if constraints is not None else {},
            prior_failures=list(prior_failures) if prior_failures is not None else [],
        )

        hypothesis_output = self._task_service.generate_hypothesis(prompt_input)

        return AIHypothesisGenerationResult(
            prompt_input=prompt_input,
            hypothesis_output=hypothesis_output,
            source_document_ids=[doc.id for doc in documents],
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_warnings(documents: list[ResearchDocument]) -> list[str]:
        warnings: list[str] = []
        if not documents:
            warnings.append(
                "Corpus is empty; research_context will contain no documents"
            )
            return warnings
        for doc in documents:
            if not doc.content.strip():
                warnings.append(
                    f"Document '{doc.title}' (id={doc.id}) has empty content"
                )
        return warnings

    @staticmethod
    def _build_research_context(documents: list[ResearchDocument]) -> str:
        """Format *documents* into a deterministic multi-section text block."""
        if not documents:
            return "No research documents provided."

        sections: list[str] = []
        for i, doc in enumerate(documents, start=1):
            symbols_str = ", ".join(doc.symbols) if doc.symbols else "none"

            if doc.content.strip():
                raw = doc.content[:_CONTENT_EXCERPT_CHARS]
                excerpt = raw + ("..." if len(doc.content) > _CONTENT_EXCERPT_CHARS else "")
            else:
                excerpt = "[No content available]"

            section = (
                f"[DOCUMENT {i}]\n"
                f"Title: {doc.title}\n"
                f"Type: {doc.document_type.value}\n"
                f"Source: {doc.source}\n"
                f"Symbols: {symbols_str}\n"
                f"Content: {excerpt}"
            )
            sections.append(section)

        return "\n\n".join(sections)
