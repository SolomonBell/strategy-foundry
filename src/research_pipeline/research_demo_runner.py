"""ResearchDemoRunner — execute the full research pipeline and persist the result.

Thin orchestrator that composes ResearchExecutionService and
ResearchExecutionStore into a single run() call.  No LLM calls beyond
what ResearchExecutionService.execute() already makes.  No backtesting
logic.  No scoring logic.  Sequencing and persistence only.

Classes:
    ResearchDemoRunner
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.research_pipeline.research_execution_service import (
        ResearchExecutionResult,
        ResearchExecutionService,
    )
    from src.research_pipeline.research_execution_store import ResearchExecutionStore


class ResearchDemoRunner:
    """Run the full research pipeline and persist the result.

    Composes ResearchExecutionService (AI generation → backtest → score →
    analysis) with ResearchExecutionStore (JSON persistence).  Always saves
    the result, even when execution fails, so partial artifacts are preserved.

    Args:
        execution_service: Orchestrates the full pipeline via execute().
        store:             Persists each ResearchExecutionResult to disk.
    """

    def __init__(
        self,
        execution_service: ResearchExecutionService,
        store: ResearchExecutionStore,
    ) -> None:
        self._execution_service = execution_service
        self._store = store

    def run(
        self,
        hypothesis: str,
        universe: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> ResearchExecutionResult:
        """Run the full pipeline from hypothesis to analysis, then persist.

        Calls execute() on the execution service, then saves the result
        unconditionally.  The caller can inspect result.valid to check
        for blocking errors.

        Args:
            hypothesis: Research prompt or hypothesis text forwarded to the AI.
            universe:   Ticker symbols for the strategy universe.
            metadata:   Optional key/value pairs forwarded to the pipeline run.

        Returns:
            ResearchExecutionResult with all available stage artifacts.
        """
        from src.llm.contracts import StrategyGenerationInput

        inp = StrategyGenerationInput(hypothesis=hypothesis, universe=universe)
        result = self._execution_service.execute(inp, metadata=metadata)
        self._store.save(result)
        return result
