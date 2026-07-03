"""ResearchCampaignRunner — autonomous multi-iteration research campaign.

Repeatedly invokes ResearchDemoRunner to generate, execute, score, and rank
research candidates.  Optionally extracts knowledge after each successful
iteration and saves it to a ResearchKnowledgeStore.

No LLM calls beyond those made by ResearchDemoRunner.
No backtest logic.
No scoring logic.
Orchestration, ranking, and accumulation only.

Classes:
    ResearchCampaignResult
    ResearchCampaignRunner
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.research_pipeline.campaign_prompt_angles import (
    build_iteration_prompt_with_lessons,
    extract_iteration_lesson,
    get_diverse_angle,
)

if TYPE_CHECKING:
    from src.research_pipeline.research_demo_runner import ResearchDemoRunner
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.research_knowledge.knowledge_store import ResearchKnowledgeStore


# ---------------------------------------------------------------------------
# ResearchCampaignResult
# ---------------------------------------------------------------------------


@dataclass
class ResearchCampaignResult:
    """Outcome of a complete ResearchCampaignRunner.run_campaign() call.

    Attributes:
        campaign_id:          Unique identifier for this campaign run.
        created_at:           UTC timestamp when the campaign was created.
        prompt:               The research prompt that drove this campaign.
        total_iterations:     Total iterations attempted (completed + failed).
        completed_iterations: Iterations that produced a valid execution result.
        failed_iterations:    Iterations that produced errors or raised exceptions.
        best_result:          Execution result from the highest-ranked iteration;
                              None when no iteration succeeded.
        top_results:          Top-K ranked results (highest-ranked first);
                              empty when no iteration succeeded.
        average_score:        Mean score across all completed iterations; None
                              when no iteration produced a score.
        average_sharpe:       Mean Sharpe ratio across all completed iterations;
                              None when no iteration produced a Sharpe.
        errors:               Accumulated errors from all failed iterations.
        warnings:             Accumulated warnings from all iterations.
    """

    campaign_id: str
    created_at: datetime
    prompt: str
    total_iterations: int
    completed_iterations: int
    failed_iterations: int
    best_result: ResearchExecutionResult | None
    top_results: list[ResearchExecutionResult]
    average_score: float | None
    average_sharpe: float | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when at least one iteration completed successfully."""
        return self.completed_iterations > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "created_at": self.created_at.isoformat(),
            "prompt": self.prompt,
            "total_iterations": self.total_iterations,
            "completed_iterations": self.completed_iterations,
            "failed_iterations": self.failed_iterations,
            "best_result": (
                self.best_result.to_dict() if self.best_result is not None else None
            ),
            "top_results": [r.to_dict() for r in self.top_results],
            "average_score": self.average_score,
            "average_sharpe": self.average_sharpe,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchCampaignResult:
        from src.research_pipeline.research_execution_service import ResearchExecutionResult

        br_data = data.get("best_result")
        top_data = data.get("top_results", [])
        return cls(
            campaign_id=str(data["campaign_id"]),
            created_at=datetime.fromisoformat(data["created_at"]),
            prompt=str(data["prompt"]),
            total_iterations=int(data["total_iterations"]),
            completed_iterations=int(data["completed_iterations"]),
            failed_iterations=int(data["failed_iterations"]),
            best_result=(
                ResearchExecutionResult.from_dict(br_data) if br_data is not None else None
            ),
            top_results=[ResearchExecutionResult.from_dict(r) for r in top_data],
            average_score=data.get("average_score"),
            average_sharpe=data.get("average_sharpe"),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# ResearchCampaignRunner
# ---------------------------------------------------------------------------


class ResearchCampaignRunner:
    """Run an autonomous multi-iteration research campaign.

    Each iteration calls demo_runner.run() with the same prompt and universe,
    collects the result, optionally extracts knowledge, and tracks a running
    ranking of the best results.

    Failures (invalid results or unexpected exceptions) are recorded but do
    not stop the campaign — the loop continues to the next iteration.

    Args:
        demo_runner:     Executes one full research pipeline per iteration.
        knowledge_store: Optional store for persisting extracted knowledge
                         entries.  When provided, a ResearchKnowledgeEntry is
                         extracted from each successful iteration and saved.
        universe:        Ticker symbols forwarded to demo_runner.run().
                         Defaults to ["SPY"].
        top_k:           Number of top-ranked results to retain in the campaign
                         summary.  Defaults to 5.
    """

    def __init__(
        self,
        demo_runner: ResearchDemoRunner,
        knowledge_store: ResearchKnowledgeStore | None = None,
        universe: list[str] | None = None,
        top_k: int = 5,
        max_knowledge_entries: int = 5,
    ) -> None:
        self._demo_runner = demo_runner
        self._knowledge_store = knowledge_store
        self._universe = universe if universe is not None else ["SPY"]
        self._top_k = top_k
        self._max_knowledge_entries = max_knowledge_entries
        # Pre-build extractor; it is stateless so one instance per runner is fine.
        if knowledge_store is not None:
            from src.research_knowledge.knowledge_extractor import ResearchKnowledgeExtractor
            self._extractor: ResearchKnowledgeExtractor | None = ResearchKnowledgeExtractor()
        else:
            self._extractor = None

    def run_campaign(
        self,
        prompt: str,
        iterations: int = 100,
    ) -> ResearchCampaignResult:
        """Run *iterations* independent research executions and return a summary.

        For each iteration:
          1. Call demo_runner.run(prompt, universe) to generate, execute, and
             persist a ResearchExecutionResult.
          2. If the result is valid and a knowledge_store is configured, extract
             a ResearchKnowledgeEntry and save it.
          3. Accumulate metrics, warnings, and errors.
          4. Update the running ranking.

        Exceptions raised by demo_runner are caught, counted as failures, and
        recorded in the campaign errors list.

        Args:
            prompt:     Research hypothesis / prompt forwarded each iteration.
            iterations: Maximum number of iterations to run.

        Returns:
            ResearchCampaignResult with the full campaign summary.
        """
        campaign_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)

        all_results: list[ResearchExecutionResult] = []
        successful: list[ResearchExecutionResult] = []
        accumulated_errors: list[str] = []
        accumulated_warnings: list[str] = []
        # Knowledge entries accumulated during THIS campaign (oldest-first).
        campaign_knowledge: list[Any] = []
        # Failure lessons accumulated during THIS campaign (oldest-first).
        # Extracted from every iteration (success and failure) so the next
        # iteration can learn from all prior outcomes.
        prior_lessons: list[Any] = []
        # Angle names that produced hard failures — used to diversify away from them.
        failed_angle_names: list[str] = []

        for i in range(iterations):
            angle = get_diverse_angle(i, failed_angle_names)
            # Select which entries are fed into this iteration's prompt.
            knowledge_used = (
                campaign_knowledge[-self._max_knowledge_entries:]
                if campaign_knowledge
                else []
            )
            expanded_prompt = build_iteration_prompt_with_lessons(
                prompt, i, campaign_knowledge, prior_lessons,
                max_knowledge_entries=self._max_knowledge_entries,
            )
            iteration_metadata: dict[str, Any] = {
                "research_angle": angle.name,
                "iteration_index": i,
                "knowledge_entry_ids_used": [e.id for e in knowledge_used],
                "knowledge_entry_count_used": len(knowledge_used),
                "prior_lessons_count": len(prior_lessons),
            }

            # Run the iteration; convert exceptions into a sentinel result so
            # the lesson-extraction path below runs uniformly for all outcomes.
            try:
                result = self._demo_runner.run(
                    expanded_prompt, self._universe, metadata=iteration_metadata
                )
            except Exception as exc:  # noqa: BLE001
                accumulated_errors.append(f"iteration exception: {exc}")
                result = _make_error_sentinel(prompt, str(exc))

            all_results.append(result)
            accumulated_warnings.extend(result.warnings)

            if not result.valid:
                accumulated_errors.extend(result.errors)
                # Discourage this angle in future iterations when it hard-failed.
                if angle.name not in failed_angle_names:
                    failed_angle_names.append(angle.name)
            else:
                successful.append(result)

                if self._knowledge_store is not None and self._extractor is not None:
                    try:
                        entry = self._extractor.extract(result)
                        self._knowledge_store.save(entry)
                        campaign_knowledge.append(entry)
                    except Exception as exc:  # noqa: BLE001
                        accumulated_warnings.append(f"knowledge extraction failed: {exc}")

            # Extract a lesson from this iteration for future prompts.
            lesson = extract_iteration_lesson(result, i, angle_name=angle.name)
            if lesson is not None:
                prior_lessons.append(lesson)

        completed = len(successful)
        failed = len(all_results) - completed

        ranked = _rank_results(successful)
        top_results = ranked[: self._top_k]
        best_result = ranked[0] if ranked else None

        average_score = _average_score(successful)
        average_sharpe = _average_sharpe(successful)

        return ResearchCampaignResult(
            campaign_id=campaign_id,
            created_at=created_at,
            prompt=prompt,
            total_iterations=iterations,
            completed_iterations=completed,
            failed_iterations=failed,
            best_result=best_result,
            top_results=list(top_results),
            average_score=average_score,
            average_sharpe=average_sharpe,
            errors=accumulated_errors,
            warnings=accumulated_warnings,
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _rank_key(result: ResearchExecutionResult) -> tuple[float, float, float, float]:
    """Compute a ranking tuple (higher = better for all elements).

    Priority:
      1. Score from score_result (higher is better)
      2. Sharpe ratio (higher is better)
      3. Drawdown — negated so lower drawdown ranks higher
      4. Total return / net_profit_pct (higher is better)
    """
    score = float(result.score_result.score) if result.score_result is not None else 0.0

    metrics = (
        result.execution_result.metrics if result.execution_result is not None else {}
    )
    sharpe = float(metrics.get("sharpe_ratio", float("-inf")))
    drawdown = -float(metrics.get("max_drawdown_pct", float("inf")))
    total_return = float(metrics.get("net_profit_pct", float("-inf")))

    return (score, sharpe, drawdown, total_return)


def _rank_results(
    results: list[ResearchExecutionResult],
) -> list[ResearchExecutionResult]:
    """Return *results* sorted best-first by the ranking key."""
    return sorted(results, key=_rank_key, reverse=True)


def _average_score(results: list[ResearchExecutionResult]) -> float | None:
    """Return the mean score across *results* that have a score_result; None if empty."""
    scores = [
        float(r.score_result.score)
        for r in results
        if r.score_result is not None
    ]
    return sum(scores) / len(scores) if scores else None


def _average_sharpe(results: list[ResearchExecutionResult]) -> float | None:
    """Return the mean Sharpe across *results* that have a sharpe_ratio metric."""
    sharpes = [
        float(r.execution_result.metrics["sharpe_ratio"])
        for r in results
        if (
            r.execution_result is not None
            and "sharpe_ratio" in r.execution_result.metrics
        )
    ]
    return sum(sharpes) / len(sharpes) if sharpes else None


def _make_error_sentinel(
    hypothesis: str, error_msg: str
) -> ResearchExecutionResult:
    """Build a minimal invalid ResearchExecutionResult to represent a crashed iteration."""
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

    inp = StrategyGenerationInput(hypothesis=hypothesis, universe=[])
    pipeline_result = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=[error_msg],
    )
    pipeline_run = ResearchPipelineRun.create(input=inp, result=pipeline_result)
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=[error_msg],
    )
