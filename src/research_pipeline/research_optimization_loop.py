"""ResearchOptimizationLoop — bounded closed-loop execute-and-mutate cycle.

Repeatedly executes a ResearchCandidate via ResearchExecutionService.execute_candidate()
(no LLM) and mutates it via ResearchCandidateMutationService.mutate() until
max_iterations is reached or a stage fails.

No LLM calls.  No live trading.  Deterministic research tooling only.

Loop contract:
  - Each iteration: execute → record → mutate (unless last iteration)
  - Stop early if execution fails (errors propagated to result)
  - Stop early if mutation fails (loop terminates cleanly, no errors added)
  - Last iteration never mutates (mutation_result = None)
  - Best candidate: iteration with highest sharpe_ratio in backtest metrics;
    ties broken by highest iteration_number; None if all executions failed.

Classes:
    ResearchOptimizationIteration
    ResearchOptimizationLoopResult
    ResearchOptimizationLoop
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.research_candidate.model import ResearchCandidate
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
        ResearchCandidateMutationService,
    )
    from src.research_pipeline.research_execution_service import (
        ResearchExecutionResult,
        ResearchExecutionService,
    )


# ---------------------------------------------------------------------------
# ResearchOptimizationIteration
# ---------------------------------------------------------------------------


@dataclass
class ResearchOptimizationIteration:
    """Record of a single execute-and-mutate iteration.

    Attributes:
        iteration_number: 0-indexed position in the loop.
        candidate:        The candidate that was executed this iteration.
        execution_result: Result of execute_candidate() for this candidate.
        mutation_result:  Result of mutate(); None for the last iteration or
                          when the loop stopped before mutating.
    """

    iteration_number: int
    candidate: ResearchCandidate
    execution_result: ResearchExecutionResult
    mutation_result: ResearchCandidateMutationResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration_number": self.iteration_number,
            "candidate": self.candidate.to_dict(),
            "execution_result": self.execution_result.to_dict(),
            "mutation_result": (
                self.mutation_result.to_dict() if self.mutation_result is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchOptimizationIteration:
        from src.research_candidate.model import ResearchCandidate
        from src.research_pipeline.research_candidate_mutation_service import (
            ResearchCandidateMutationResult,
        )
        from src.research_pipeline.research_execution_service import ResearchExecutionResult

        mr_data = data.get("mutation_result")
        return cls(
            iteration_number=int(data["iteration_number"]),
            candidate=ResearchCandidate.from_dict(data["candidate"]),
            execution_result=ResearchExecutionResult.from_dict(data["execution_result"]),
            mutation_result=(
                ResearchCandidateMutationResult.from_dict(mr_data)
                if mr_data is not None
                else None
            ),
        )


# ---------------------------------------------------------------------------
# ResearchOptimizationLoopResult
# ---------------------------------------------------------------------------


@dataclass
class ResearchOptimizationLoopResult:
    """Outcome of a complete ResearchOptimizationLoop.run() call.

    Attributes:
        iterations:            All iterations executed, in order.
        best_candidate:        Candidate from the iteration with the highest
                               sharpe_ratio; None if no successful executions.
        best_execution_result: Execution result paired with best_candidate.
        errors:                Errors that caused early termination.
        warnings:              Accumulated warnings from all iterations.
        id:                    Unique identifier for this result.
        created_at:            UTC timestamp when the result was created.
    """

    iterations: list[ResearchOptimizationIteration]
    best_candidate: ResearchCandidate | None
    best_execution_result: ResearchExecutionResult | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def valid(self) -> bool:
        """True when the loop completed without blocking errors."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "iterations": [it.to_dict() for it in self.iterations],
            "best_candidate": (
                self.best_candidate.to_dict() if self.best_candidate is not None else None
            ),
            "best_execution_result": (
                self.best_execution_result.to_dict()
                if self.best_execution_result is not None
                else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchOptimizationLoopResult:
        from src.research_candidate.model import ResearchCandidate
        from src.research_pipeline.research_execution_service import ResearchExecutionResult

        bc_data = data.get("best_candidate")
        ber_data = data.get("best_execution_result")
        return cls(
            id=data["id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            iterations=[
                ResearchOptimizationIteration.from_dict(it)
                for it in data.get("iterations", [])
            ],
            best_candidate=(
                ResearchCandidate.from_dict(bc_data) if bc_data is not None else None
            ),
            best_execution_result=(
                ResearchExecutionResult.from_dict(ber_data) if ber_data is not None else None
            ),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# ResearchOptimizationLoop
# ---------------------------------------------------------------------------


class ResearchOptimizationLoop:
    """Bounded closed-loop that repeatedly executes and mutates a ResearchCandidate.

    Uses ResearchExecutionService.execute_candidate() (no LLM) and
    ResearchCandidateMutationService.mutate() (deterministic).

    Args:
        execution_service: Executes candidates without calling the LLM.
        mutation_service:  Deterministically mutates candidates based on results.
        max_iterations:    Upper bound on loop iterations (default 3).
    """

    def __init__(
        self,
        execution_service: ResearchExecutionService,
        mutation_service: ResearchCandidateMutationService,
        max_iterations: int = 3,
    ) -> None:
        self._execution_service = execution_service
        self._mutation_service = mutation_service
        self._max_iterations = max_iterations

    def run(
        self,
        initial_candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchOptimizationLoopResult:
        """Execute the bounded optimize loop from *initial_candidate*.

        Runs up to max_iterations of: execute → record → mutate.
        Stops early on execution failure (errors reported) or mutation failure
        (loop terminates cleanly; the failed mutation iteration is recorded).

        Args:
            initial_candidate: Starting ResearchCandidate (not modified).
            metadata:          Forwarded to execute_candidate() each iteration.

        Returns:
            ResearchOptimizationLoopResult with all iteration records and
            the best-performing candidate by Sharpe ratio.
        """
        iterations: list[ResearchOptimizationIteration] = []
        warnings: list[str] = []
        candidate = initial_candidate

        for i in range(self._max_iterations):
            # Execute current candidate (no LLM)
            execution_result = self._execution_service.execute_candidate(
                candidate, metadata=metadata
            )
            warnings.extend(execution_result.warnings)

            if not execution_result.valid:
                iterations.append(
                    ResearchOptimizationIteration(
                        iteration_number=i,
                        candidate=candidate,
                        execution_result=execution_result,
                        mutation_result=None,
                    )
                )
                best_candidate, best_result = _select_best(iterations)
                return ResearchOptimizationLoopResult(
                    iterations=iterations,
                    best_candidate=best_candidate,
                    best_execution_result=best_result,
                    errors=list(execution_result.errors),
                    warnings=warnings,
                )

            is_last = i == self._max_iterations - 1

            if is_last:
                iterations.append(
                    ResearchOptimizationIteration(
                        iteration_number=i,
                        candidate=candidate,
                        execution_result=execution_result,
                        mutation_result=None,
                    )
                )
                break

            # Mutate for the next iteration
            mutation_result = self._mutation_service.mutate(candidate, execution_result)
            warnings.extend(mutation_result.warnings)

            iterations.append(
                ResearchOptimizationIteration(
                    iteration_number=i,
                    candidate=candidate,
                    execution_result=execution_result,
                    mutation_result=mutation_result,
                )
            )

            if not mutation_result.valid or mutation_result.mutated_candidate is None:
                # Mutation failed — record iteration and stop cleanly (no loop error)
                best_candidate, best_result = _select_best(iterations)
                return ResearchOptimizationLoopResult(
                    iterations=iterations,
                    best_candidate=best_candidate,
                    best_execution_result=best_result,
                    warnings=warnings,
                )

            candidate = mutation_result.mutated_candidate

        best_candidate, best_result = _select_best(iterations)
        return ResearchOptimizationLoopResult(
            iterations=iterations,
            best_candidate=best_candidate,
            best_execution_result=best_result,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sharpe_from_iteration(iteration: ResearchOptimizationIteration) -> float:
    """Extract Sharpe ratio from an iteration's backtest metrics; -inf if absent."""
    er = iteration.execution_result
    if er.execution_result is None:
        return float("-inf")
    return float(er.execution_result.metrics.get("sharpe_ratio", float("-inf")))


def _select_best(
    iterations: list[ResearchOptimizationIteration],
) -> tuple[ResearchCandidate | None, ResearchExecutionResult | None]:
    """Return (best_candidate, best_execution_result) from *iterations*.

    Selection criteria:
      1. Highest sharpe_ratio from backtest metrics.
      2. Ties (including no-Sharpe cases) broken by highest iteration_number
         among iterations where execution succeeded (valid=True).
      3. None, None when no iterations have valid executions.
    """
    successful = [it for it in iterations if it.execution_result.valid]
    if not successful:
        return None, None

    best = max(
        successful,
        key=lambda it: (_sharpe_from_iteration(it), it.iteration_number),
    )
    return best.candidate, best.execution_result
