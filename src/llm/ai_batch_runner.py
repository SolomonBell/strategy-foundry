"""AI batch research runner — run AIExperimentRunner N times and rank results.

No autonomous loop, no mutation loop, no provider-specific logic.
Works with any AIExperimentRunner via dependency injection.

Flow:
    ResearchCorpus + count
        ↓ AIExperimentRunner.run() × count (independently; failures become invalid items)
    list[AIExperimentRunResult]
        ↓ extract score, classify valid/invalid
    AIBatchRunResult (best_item = highest-scoring valid item)

Diversity:
    Each run after the first receives diversity instructions in prior_failures so the
    LLM is told to avoid repeating strategy names and hypotheses it already generated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.llm.ai_experiment_runner import AIExperimentRunResult, AIExperimentRunner
from src.research.document import ResearchCorpus

_DIVERSITY_INSTRUCTION = (
    "Generate a meaningfully different entry/exit logic, signal set, or parameterization."
)


def _extract_score(result: AIExperimentRunResult) -> float | None:
    """Return the aggregate score from a valid run, or None for invalid runs."""
    if not result.valid or result.experiment_result is None:
        return None
    return result.experiment_result.improvement_cycle_result.scoring_result.score


@dataclass
class _DiversityContext:
    """Accumulated strategy names and hypotheses seen across batch runs."""

    strategy_names: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)


def _update_diversity_context(item: "AIBatchRunItem", ctx: _DiversityContext) -> None:
    """Add strategy name and/or hypothesis from *item* to the diversity context.

    Exception items (item.result is None) are skipped entirely.
    Invalid items with a non-empty hypothesis contribute the hypothesis but not a
    strategy name (since they have no validated StrategySpec).
    Duplicates are ignored so the context list stays compact.
    """
    if item.result is None:
        return
    # Hypothesis — present for valid runs and invalid runs that reached hypothesis stage.
    try:
        hyp = item.result.research_result.hypothesis_result.hypothesis_output.hypothesis
        hyp = hyp.strip() if hyp else ""
        if hyp and hyp not in ctx.hypotheses:
            ctx.hypotheses.append(hyp)
    except AttributeError:
        pass
    # Strategy name — only present when a StrategySpec was validated.
    if item.result.strategy_spec is not None:
        name = item.result.strategy_spec.name.strip()
        if name and name not in ctx.strategy_names:
            ctx.strategy_names.append(name)


def _build_diversity_prior_failures(
    user_prior_failures: list[str] | None,
    ctx: _DiversityContext,
) -> list[str]:
    """Return a prior_failures list augmented with diversity instructions from *ctx*.

    User-provided prior failures are always placed first.  Diversity instructions
    follow: one entry per known strategy name, one per known hypothesis, then a
    single generic instruction when at least one name or hypothesis is present.
    """
    result = list(user_prior_failures or [])
    for name in ctx.strategy_names:
        result.append(f"Avoid repeating strategy name: {name}")
    for hyp in ctx.hypotheses:
        result.append(f"Avoid repeating hypothesis: {hyp}")
    if ctx.strategy_names or ctx.hypotheses:
        result.append(_DIVERSITY_INSTRUCTION)
    return result


@dataclass
class AIBatchRunItem:
    """A single item in a batch run.

    Attributes:
        index:       Zero-based run position in the batch (preserved in items list).
        result:      Full AIExperimentRunResult, or None if the run raised.
        valid:       True when the run produced a validated StrategySpec.
        score:       Aggregate score 0–100 for valid runs; None for invalid.
        strategy_id: StrategySpec.id for valid runs; None for invalid.
        errors:      Blocking errors from this run.
        warnings:    Non-blocking warnings from this run.
    """

    index: int
    result: AIExperimentRunResult | None
    valid: bool
    score: float | None
    strategy_id: str | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "result": self.result.to_dict() if self.result is not None else None,
            "valid": self.valid,
            "score": self.score,
            "strategy_id": self.strategy_id,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIBatchRunItem:
        result_data = data.get("result")
        result = (
            AIExperimentRunResult.from_dict(result_data)
            if result_data is not None
            else None
        )
        return cls(
            index=int(data["index"]),
            result=result,
            valid=bool(data["valid"]),
            score=float(data["score"]) if data.get("score") is not None else None,
            strategy_id=data.get("strategy_id"),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class AIBatchRunResult:
    """All results from a batch of AI experiment runs.

    Attributes:
        items:         All run items in original index order.
        valid_count:   Number of items whose valid flag is True.
        invalid_count: Number of items whose valid flag is False.
        best_item:     Highest-scoring valid item, or None when all items are invalid.
        warnings:      All per-run warnings concatenated in run order.
    """

    items: list[AIBatchRunItem]
    valid_count: int
    invalid_count: int
    best_item: AIBatchRunItem | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [item.to_dict() for item in self.items],
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "best_item": (
                self.best_item.to_dict() if self.best_item is not None else None
            ),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIBatchRunResult:
        items = [AIBatchRunItem.from_dict(d) for d in data["items"]]
        best_data = data.get("best_item")
        best_item = AIBatchRunItem.from_dict(best_data) if best_data is not None else None
        return cls(
            items=items,
            valid_count=int(data["valid_count"]),
            invalid_count=int(data["invalid_count"]),
            best_item=best_item,
            warnings=list(data.get("warnings", [])),
        )


class AIBatchResearchRunner:
    """Runs AIExperimentRunner N times and identifies the best result by score.

    Each run is independent: if one raises, it is stored as an invalid item and
    the batch continues. The items list is always in original index order.

    Args:
        ai_experiment_runner: An AIExperimentRunner called for each batch item.

    Usage::

        batch = AIBatchResearchRunner(ai_experiment_runner=runner)
        result = batch.run_batch(corpus, universe=["SPY"], count=5)
        if result.best_item:
            print(f"Best score: {result.best_item.score}")
    """

    def __init__(self, ai_experiment_runner: AIExperimentRunner) -> None:
        self._runner = ai_experiment_runner

    def run_batch(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        count: int,
        constraints: dict[str, Any] | None = None,
        prior_failures: list[str] | None = None,
        benchmark_symbol: str | None = None,
        benchmark_return: float | None = None,
    ) -> AIBatchRunResult:
        """Run AIExperimentRunner *count* times and return a ranked batch result.

        Args:
            corpus:           ResearchCorpus to derive research context from.
            universe:         Ticker symbols defining the strategy universe.
            count:            Number of independent runs (must be ≥ 1).
            constraints:      Hard constraints forwarded to every run.
            prior_failures:   Previously rejected hypotheses forwarded to every run.
            benchmark_symbol: Benchmark ticker forwarded to every run.
            benchmark_return: Pre-computed benchmark return forwarded to every run.

        Returns:
            AIBatchRunResult with items in original index order, valid_count,
            invalid_count, best_item (highest-scoring valid item), and all warnings.

        Raises:
            ValueError: If count < 1.
        """
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")

        items: list[AIBatchRunItem] = []
        all_warnings: list[str] = []
        diversity_ctx = _DiversityContext()

        for i in range(count):
            # Run 0 receives the caller's prior_failures unchanged.  Later runs get
            # diversity instructions appended so the LLM avoids repeating itself.
            if i == 0:
                run_prior_failures = (
                    list(prior_failures) if prior_failures is not None else None
                )
            else:
                run_prior_failures = _build_diversity_prior_failures(
                    prior_failures, diversity_ctx
                )

            try:
                run_result = self._runner.run(
                    corpus,
                    universe=universe,
                    constraints=constraints,
                    prior_failures=run_prior_failures,
                    benchmark_symbol=benchmark_symbol,
                    benchmark_return=benchmark_return,
                )
                score = _extract_score(run_result)
                item = AIBatchRunItem(
                    index=i,
                    result=run_result,
                    valid=run_result.valid,
                    score=score,
                    strategy_id=(
                        run_result.strategy_spec.id
                        if run_result.strategy_spec is not None
                        else None
                    ),
                    errors=list(run_result.errors),
                    warnings=list(run_result.warnings),
                )
            except Exception as exc:  # noqa: BLE001
                item = AIBatchRunItem(
                    index=i,
                    result=None,
                    valid=False,
                    score=None,
                    strategy_id=None,
                    errors=[f"Run {i} raised an exception: {exc}"],
                    warnings=[],
                )

            items.append(item)
            all_warnings.extend(item.warnings)
            _update_diversity_context(item, diversity_ctx)

        valid_items = [it for it in items if it.valid]
        best_item = (
            max(valid_items, key=lambda it: it.score or 0.0)
            if valid_items
            else None
        )

        return AIBatchRunResult(
            items=items,
            valid_count=len(valid_items),
            invalid_count=len(items) - len(valid_items),
            best_item=best_item,
            warnings=all_warnings,
        )
