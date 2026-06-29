"""ResearchPipelineRunner — execute, record, and persist a pipeline run.

Composes ResearchPipelineService, ResearchPipelineRun, and ResearchPipelineStore
into a single call:

    StrategyGenerationInput + metadata
        ↓  ResearchPipelineService.generate_strategy()
    ResearchPipelineResult
        ↓  ResearchPipelineRun.create()
    ResearchPipelineRun
        ↓  ResearchPipelineStore.save()
    ResearchPipelineRun (persisted)

No LLM calls directly.  No backtesting.  No LEAN.  No CLI.
Persistence errors from the store propagate without swallowing.

Classes:
    ResearchPipelineRunner
"""

from __future__ import annotations

from typing import Any

from src.llm.contracts import StrategyGenerationInput
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineService
from src.research_pipeline.research_pipeline_store import ResearchPipelineStore


class ResearchPipelineRunner:
    """Execute a research pipeline and persist the result as a ResearchPipelineRun.

    Delegates strategy generation to ResearchPipelineService, record creation
    to ResearchPipelineRun.create(), and persistence to ResearchPipelineStore.
    Unexpected store errors are not caught — they propagate to the caller.

    Args:
        service: ResearchPipelineService wired to LLM providers.
        store:   ResearchPipelineStore configured for the target directory.

    Usage::

        runner = ResearchPipelineRunner(service=svc, store=store)
        run = runner.run(inp)
        if run.valid:
            print(run.result.strategy_spec)
    """

    def __init__(
        self,
        service: ResearchPipelineService,
        store: ResearchPipelineStore,
    ) -> None:
        self._service = service
        self._store = store

    def run(
        self,
        input: StrategyGenerationInput,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchPipelineRun:
        """Run the pipeline, wrap the result, persist it, and return the run.

        Args:
            input:    Research context, universe, and constraints.
            metadata: Optional caller-supplied key/value pairs stored on the run.

        Returns:
            The persisted ResearchPipelineRun.  Always returned even when the
            pipeline result is invalid (status == ``"failed"``).

        Raises:
            Any exception raised by ResearchPipelineStore.save() (e.g. I/O
            errors) propagates without modification.
        """
        result = self._service.generate_strategy(input)
        run = ResearchPipelineRun.create(input=input, result=result, metadata=metadata)
        self._store.save(run)
        return run
