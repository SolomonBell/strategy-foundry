"""Research knowledge engine for Strategy Foundry.

Provides persistent, structured knowledge extracted deterministically from
completed experiments.  No LLM calls.  No strategy execution.

Exports:
    ResearchKnowledgeEntry      One reusable research insight.
    ResearchKnowledgeExtractor  Deterministic extractor from ResearchExecutionResult.
    ResearchKnowledgeStore      JSON persistence for ResearchKnowledgeEntry records.
"""

from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry
from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor
from src.research_knowledge.knowledge_store import ResearchKnowledgeStore

__all__ = [
    "ResearchKnowledgeEntry",
    "ResearchKnowledgeExtractor",
    "ResearchKnowledgeStore",
]
