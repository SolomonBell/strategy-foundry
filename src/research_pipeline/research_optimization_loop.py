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
    from src.research_pipeline.knowledge_guided_mutation import KnowledgeGuidedMutationService
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
        ResearchCandidateMutationService,
    )
    from src.research_pipeline.research_execution_service import (
        ResearchExecutionResult,
        ResearchExecutionService,
    )
    from src.validation.validation_window import ValidationWindow
    from src.validation.walk_forward_validator import (
        WalkForwardValidationResult,
        WalkForwardValidator,
    )


# ---------------------------------------------------------------------------
# ResearchOptimizationIteration
# ---------------------------------------------------------------------------


@dataclass
class ResearchOptimizationIteration:
    """Record of a single execute-and-mutate iteration.

    Attributes:
        iteration_number:    0-indexed position in the loop.
        candidate:           The candidate that was executed this iteration.
        execution_result:    Result of execute_candidate() for this candidate.
        mutation_result:     Result of mutate(); None for the last iteration or
                             when the loop stopped before mutating.
        walk_forward_result: Walk-forward validation result for this iteration;
                             None when no walk-forward validator was configured.
    """

    iteration_number: int
    candidate: ResearchCandidate
    execution_result: ResearchExecutionResult
    mutation_result: ResearchCandidateMutationResult | None
    walk_forward_result: WalkForwardValidationResult | None = None
    knowledge_entry_ids_used: list[str] = field(default_factory=list)
    knowledge_entry_count_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration_number": self.iteration_number,
            "candidate": self.candidate.to_dict(),
            "execution_result": self.execution_result.to_dict(),
            "mutation_result": (
                self.mutation_result.to_dict() if self.mutation_result is not None else None
            ),
            "walk_forward_result": (
                self.walk_forward_result.to_dict()
                if self.walk_forward_result is not None
                else None
            ),
            "knowledge_entry_ids_used": list(self.knowledge_entry_ids_used),
            "knowledge_entry_count_used": self.knowledge_entry_count_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchOptimizationIteration:
        from src.research_candidate.model import ResearchCandidate
        from src.research_pipeline.research_candidate_mutation_service import (
            ResearchCandidateMutationResult,
        )
        from src.research_pipeline.research_execution_service import ResearchExecutionResult
        from src.validation.walk_forward_validator import WalkForwardValidationResult

        mr_data = data.get("mutation_result")
        wfr_data = data.get("walk_forward_result")
        return cls(
            iteration_number=int(data["iteration_number"]),
            candidate=ResearchCandidate.from_dict(data["candidate"]),
            execution_result=ResearchExecutionResult.from_dict(data["execution_result"]),
            mutation_result=(
                ResearchCandidateMutationResult.from_dict(mr_data)
                if mr_data is not None
                else None
            ),
            walk_forward_result=(
                WalkForwardValidationResult.from_dict(wfr_data)
                if wfr_data is not None
                else None
            ),
            knowledge_entry_ids_used=list(data.get("knowledge_entry_ids_used", [])),
            knowledge_entry_count_used=int(data.get("knowledge_entry_count_used", 0)),
        )


# ---------------------------------------------------------------------------
# ResearchOptimizationLoopResult
# ---------------------------------------------------------------------------


@dataclass
class ResearchOptimizationLoopResult:
    """Outcome of a complete ResearchOptimizationLoop.run() call.

    Attributes:
        iterations:               All iterations executed, in order.
        best_candidate:           Candidate from the iteration with the highest
                                  combined_score (walk-forward) or sharpe_ratio
                                  (single-run); None if no successful executions.
        best_execution_result:    Execution result paired with best_candidate.
        best_walk_forward_result: Walk-forward result paired with best_candidate;
                                  None when no walk-forward validator was configured.
        errors:                   Errors that caused early termination.
        warnings:                 Accumulated warnings from all iterations.
        id:                       Unique identifier for this result.
        created_at:               UTC timestamp when the result was created.
    """

    iterations: list[ResearchOptimizationIteration]
    best_candidate: ResearchCandidate | None
    best_execution_result: ResearchExecutionResult | None
    best_walk_forward_result: WalkForwardValidationResult | None = None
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
            "best_walk_forward_result": (
                self.best_walk_forward_result.to_dict()
                if self.best_walk_forward_result is not None
                else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchOptimizationLoopResult:
        from src.research_candidate.model import ResearchCandidate
        from src.research_pipeline.research_execution_service import ResearchExecutionResult
        from src.validation.walk_forward_validator import WalkForwardValidationResult

        bc_data = data.get("best_candidate")
        ber_data = data.get("best_execution_result")
        bwfr_data = data.get("best_walk_forward_result")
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
            best_walk_forward_result=(
                WalkForwardValidationResult.from_dict(bwfr_data)
                if bwfr_data is not None
                else None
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

    When a walk-forward validator is provided, each iteration also runs
    three-period walk-forward validation and ranks candidates by combined
    out-of-sample score instead of Sharpe ratio.

    Args:
        execution_service:     Executes candidates without calling the LLM.
        mutation_service:      Deterministically mutates candidates based on results.
        max_iterations:        Upper bound on loop iterations (default 3).
        walk_forward_validator: Optional pre-built WalkForwardValidator.  When
                               provided, it is called each iteration and results
                               are used for ranking.  Takes precedence over
                               validation_window if both are given.
        validation_window:     Optional ValidationWindow.  When provided without
                               walk_forward_validator, a WalkForwardValidator is
                               built internally using CandidateWindowExecutionService
                               wrapping the execution_service.
    """

    def __init__(
        self,
        execution_service: ResearchExecutionService,
        mutation_service: ResearchCandidateMutationService,
        max_iterations: int = 3,
        walk_forward_validator: WalkForwardValidator | None = None,
        validation_window: ValidationWindow | None = None,
        knowledge_mutation_service: KnowledgeGuidedMutationService | None = None,
        knowledge_entries: list | None = None,
    ) -> None:
        self._execution_service = execution_service
        self._mutation_service = mutation_service
        self._max_iterations = max_iterations
        self._knowledge_mutation_service = knowledge_mutation_service
        self._knowledge_entries: list = knowledge_entries if knowledge_entries is not None else []

        # Resolve walk-forward validator
        if walk_forward_validator is not None:
            self._walk_forward_validator: WalkForwardValidator | None = walk_forward_validator
        elif validation_window is not None:
            from src.validation.candidate_window_execution_service import (
                CandidateWindowExecutionService,
            )
            from src.validation.walk_forward_validator import WalkForwardValidator as _WFV

            window_svc = CandidateWindowExecutionService(execution_service)
            self._walk_forward_validator = _WFV(window_svc, validation_window)
        else:
            self._walk_forward_validator = None

    def run(
        self,
        initial_candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchOptimizationLoopResult:
        """Execute the bounded optimize loop from *initial_candidate*.

        Runs up to max_iterations of: execute → [walk-forward] → record → mutate.

        When a walk-forward validator is configured:
          - evaluate() is called after each successful main execution
          - walk-forward result is stored on the iteration record
          - best candidate is selected by combined_score (not Sharpe)
          - infrastructure failure in walk-forward (wfr.valid is False) stops
            the loop and propagates errors; poor-but-valid scores do not stop it

        Stops early on execution failure (errors reported), walk-forward
        infrastructure failure (errors reported), or mutation failure (loop
        terminates cleanly; failed iteration is recorded).  Last iteration
        never mutates.

        Args:
            initial_candidate: Starting ResearchCandidate (not modified).
            metadata:          Forwarded to execute_candidate() each iteration.

        Returns:
            ResearchOptimizationLoopResult with all iteration records and
            the best-performing candidate.
        """
        iterations: list[ResearchOptimizationIteration] = []
        warnings: list[str] = []
        candidate = initial_candidate

        for i in range(self._max_iterations):
            # ── Main execution (no LLM) ────────────────────────────────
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
                best_candidate, best_result, best_wfr = _select_best(iterations)
                return ResearchOptimizationLoopResult(
                    iterations=iterations,
                    best_candidate=best_candidate,
                    best_execution_result=best_result,
                    best_walk_forward_result=best_wfr,
                    errors=list(execution_result.errors),
                    warnings=warnings,
                )

            # ── Walk-forward validation (optional) ─────────────────────
            walk_forward_result = None
            if self._walk_forward_validator is not None:
                walk_forward_result = self._walk_forward_validator.evaluate(candidate)
                warnings.extend(walk_forward_result.warnings)

                if not walk_forward_result.valid:
                    iterations.append(
                        ResearchOptimizationIteration(
                            iteration_number=i,
                            candidate=candidate,
                            execution_result=execution_result,
                            mutation_result=None,
                            walk_forward_result=walk_forward_result,
                        )
                    )
                    best_candidate, best_result, best_wfr = _select_best(iterations)
                    return ResearchOptimizationLoopResult(
                        iterations=iterations,
                        best_candidate=best_candidate,
                        best_execution_result=best_result,
                        best_walk_forward_result=best_wfr,
                        errors=list(walk_forward_result.errors),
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
                        walk_forward_result=walk_forward_result,
                    )
                )
                break

            # ── Mutate for the next iteration ──────────────────────────
            mutation_result, k_ids, k_count = self._mutate(candidate, execution_result)
            warnings.extend(mutation_result.warnings)

            iterations.append(
                ResearchOptimizationIteration(
                    iteration_number=i,
                    candidate=candidate,
                    execution_result=execution_result,
                    mutation_result=mutation_result,
                    walk_forward_result=walk_forward_result,
                    knowledge_entry_ids_used=k_ids,
                    knowledge_entry_count_used=k_count,
                )
            )

            if not mutation_result.valid or mutation_result.mutated_candidate is None:
                best_candidate, best_result, best_wfr = _select_best(iterations)
                return ResearchOptimizationLoopResult(
                    iterations=iterations,
                    best_candidate=best_candidate,
                    best_execution_result=best_result,
                    best_walk_forward_result=best_wfr,
                    warnings=warnings,
                )

            candidate = mutation_result.mutated_candidate

        best_candidate, best_result, best_wfr = _select_best(iterations)
        return ResearchOptimizationLoopResult(
            iterations=iterations,
            best_candidate=best_candidate,
            best_execution_result=best_result,
            best_walk_forward_result=best_wfr,
            warnings=warnings,
        )


    def _mutate(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> tuple[ResearchCandidateMutationResult, list[str], int]:
        """Attempt knowledge-guided mutation; fall back to generic mutation.

        Returns:
            (mutation_result, knowledge_entry_ids_used, knowledge_entry_count_used)
        """
        if self._knowledge_mutation_service is not None and self._knowledge_entries:
            km_result = self._knowledge_mutation_service.mutate_with_knowledge(
                candidate, self._knowledge_entries
            )
            if km_result.valid:
                ids = [e.id for e in self._knowledge_entries]
                return km_result, ids, len(ids)
        result = self._mutation_service.mutate(candidate, execution_result)
        return result, [], 0


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sharpe_from_iteration(iteration: ResearchOptimizationIteration) -> float:
    """Extract Sharpe ratio from an iteration's backtest metrics; -inf if absent."""
    er = iteration.execution_result
    if er.execution_result is None:
        return float("-inf")
    return float(er.execution_result.metrics.get("sharpe_ratio", float("-inf")))


def _wf_score_from_iteration(iteration: ResearchOptimizationIteration) -> float:
    """Extract walk-forward combined_score from an iteration; -inf if absent."""
    if iteration.walk_forward_result is None:
        return float("-inf")
    return iteration.walk_forward_result.combined_score


def _select_best(
    iterations: list[ResearchOptimizationIteration],
) -> tuple[ResearchCandidate | None, ResearchExecutionResult | None, WalkForwardValidationResult | None]:
    """Return (best_candidate, best_execution_result, best_wf_result) from *iterations*.

    Selection criteria when walk-forward results are present:
      1. Highest combined_score from walk-forward validation.
      2. Ties broken by highest iteration_number.

    Selection criteria when no walk-forward results are present:
      1. Highest sharpe_ratio from backtest metrics.
      2. Ties broken by highest iteration_number.

    Returns (None, None, None) when no iterations have valid executions.
    """
    successful = [it for it in iterations if it.execution_result.valid]
    if not successful:
        return None, None, None

    has_wf = any(it.walk_forward_result is not None for it in successful)
    if has_wf:
        best = max(
            successful,
            key=lambda it: (_wf_score_from_iteration(it), it.iteration_number),
        )
    else:
        best = max(
            successful,
            key=lambda it: (_sharpe_from_iteration(it), it.iteration_number),
        )
    return best.candidate, best.execution_result, best.walk_forward_result
