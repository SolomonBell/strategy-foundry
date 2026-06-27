"""Orchestration layer for the experiment lifecycle.

ExperimentManager enforces the research pipeline sequence and keeps the
Experiment record consistent as artifacts are attached. It answers:
  - Is the experiment in the right state to accept this artifact?
  - Do the IDs on the incoming artifact match what's recorded?
  - When should status, passed, completed_at, and failure_* be set?
  - Who saves the updated experiment after each transition?

Every method that mutates state calls store.save_experiment before returning.
load_experiment and list_experiments are read-only delegates to the store.
"""

from datetime import datetime, timezone
from typing import Optional

from src.core.enums import ExperimentStatus, ValidationStatus
from src.core.models import (
    BacktestResult,
    Experiment,
    GeneratedStrategy,
    Hypothesis,
    ResearchNote,
    Scorecard,
    StrategySpec,
)
from src.database.experiment_store import ExperimentStore


class ExperimentManager:
    """Coordinates the full lifecycle of an Experiment.

    Args:
        store: The ExperimentStore used for persistence. Injected at
               construction so tests can use a tmp_path-backed store.
    """

    def __init__(self, store: ExperimentStore) -> None:
        self.store = store

    # ------------------------------------------------------------------
    # Creation
    # ------------------------------------------------------------------

    def create_experiment(
        self,
        name: str,
        hypothesis_id: str,
        spec_id: str,
        *,
        parent_experiment_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
    ) -> Experiment:
        """Create a new Experiment in RUNNING state and persist it.

        Args:
            name: Human-readable slug, e.g. "sma-crossover-v1".
            hypothesis_id: ID of the Hypothesis being tested.
            spec_id: ID of the StrategySpec defining this experiment.
            parent_experiment_id: ID of the experiment this was derived from.
            tags: Optional list of string labels.
            notes: Optional free-text annotation.

        Returns:
            The newly created Experiment with status=RUNNING.

        Raises:
            ValueError: If name, hypothesis_id, or spec_id are empty.
        """
        self._require_nonempty(name, "name")
        self._require_nonempty(hypothesis_id, "hypothesis_id")
        self._require_nonempty(spec_id, "spec_id")

        experiment = Experiment(
            name=name,
            hypothesis_id=hypothesis_id,
            spec_id=spec_id,
            parent_experiment_id=parent_experiment_id,
            tags=list(tags) if tags is not None else [],
            human_notes=notes,
            status=ExperimentStatus.RUNNING,
        )
        self.store.save_experiment(experiment)
        return experiment

    # ------------------------------------------------------------------
    # Guard methods (validate relationship, no state change, no save)
    # ------------------------------------------------------------------

    def attach_hypothesis(
        self,
        experiment_id: str,
        hypothesis: Hypothesis,
    ) -> Experiment:
        """Guard: confirm this Hypothesis belongs to this experiment.

        Raises ValueError if hypothesis.id does not match
        experiment.hypothesis_id. Does not mutate or save.
        """
        exp = self._get_running_experiment(experiment_id)
        if hypothesis.id != exp.hypothesis_id:
            raise ValueError(
                f"hypothesis.id '{hypothesis.id}' does not match "
                f"experiment.hypothesis_id '{exp.hypothesis_id}'"
            )
        return exp

    def attach_strategy_spec(
        self,
        experiment_id: str,
        spec: StrategySpec,
    ) -> Experiment:
        """Guard: confirm this StrategySpec belongs to this experiment.

        Also validates that spec.hypothesis_id matches experiment.hypothesis_id,
        confirming the Hypothesis → StrategySpec → Experiment chain.
        Raises ValueError on any mismatch. Does not mutate or save.
        """
        exp = self._get_running_experiment(experiment_id)
        if spec.id != exp.spec_id:
            raise ValueError(
                f"spec.id '{spec.id}' does not match "
                f"experiment.spec_id '{exp.spec_id}'"
            )
        if spec.hypothesis_id != exp.hypothesis_id:
            raise ValueError(
                f"spec.hypothesis_id '{spec.hypothesis_id}' does not match "
                f"experiment.hypothesis_id '{exp.hypothesis_id}'"
            )
        return exp

    # ------------------------------------------------------------------
    # Attach methods (mutate state + save)
    # ------------------------------------------------------------------

    def attach_research_note(
        self,
        experiment_id: str,
        note: ResearchNote,
    ) -> Experiment:
        """Record that a ResearchNote contributed context to this experiment.

        Appends note.id to experiment.source_note_ids. Raises ValueError
        if the note is already attached (no duplicates).
        """
        exp = self._get_running_experiment(experiment_id)
        if note.id in exp.source_note_ids:
            raise ValueError(
                f"ResearchNote '{note.id}' is already attached "
                f"to experiment '{experiment_id}'"
            )
        exp.source_note_ids.append(note.id)
        self.store.save_experiment(exp)
        return exp

    def attach_generated_strategy(
        self,
        experiment_id: str,
        strategy: GeneratedStrategy,
    ) -> Experiment:
        """Record that a GeneratedStrategy has been produced for this experiment.

        Sets experiment.strategy_id. Requires validation_status=PASSED.
        """
        exp = self._get_running_experiment(experiment_id)

        if exp.strategy_id is not None:
            raise ValueError(
                f"Experiment '{experiment_id}' already has "
                f"strategy_id={exp.strategy_id}"
            )
        if strategy.spec_id != exp.spec_id:
            raise ValueError(
                f"strategy.spec_id '{strategy.spec_id}' does not match "
                f"experiment.spec_id '{exp.spec_id}'"
            )
        if strategy.validation_status != ValidationStatus.PASSED:
            raise ValueError(
                f"GeneratedStrategy.validation_status is "
                f"'{strategy.validation_status.value}', expected 'passed'"
            )

        exp.strategy_id = strategy.id
        self.store.save_experiment(exp)
        return exp

    def attach_backtest_result(
        self,
        experiment_id: str,
        result: BacktestResult,
    ) -> Experiment:
        """Record the backtest output for this experiment.

        Sets experiment.backtest_result_id. Requires a strategy to be
        attached first. Rejects results that carry an error field (those
        indicate a crashed run — use fail_experiment instead).
        """
        exp = self._get_running_experiment(experiment_id)

        if exp.strategy_id is None:
            raise ValueError(
                f"Cannot attach BacktestResult: "
                f"no strategy_id on experiment '{experiment_id}'"
            )
        if exp.backtest_result_id is not None:
            raise ValueError(
                f"Experiment '{experiment_id}' already has "
                f"backtest_result_id={exp.backtest_result_id}"
            )
        if result.strategy_id != exp.strategy_id:
            raise ValueError(
                f"result.strategy_id '{result.strategy_id}' does not match "
                f"experiment.strategy_id '{exp.strategy_id}'"
            )
        if result.spec_id != exp.spec_id:
            raise ValueError(
                f"result.spec_id '{result.spec_id}' does not match "
                f"experiment.spec_id '{exp.spec_id}'"
            )
        if result.error is not None:
            raise ValueError(
                f"BacktestResult has error='{result.error}': "
                f"use fail_experiment instead"
            )

        exp.backtest_result_id = result.id
        self.store.save_experiment(exp)
        return exp

    def attach_scorecard(
        self,
        experiment_id: str,
        scorecard: Scorecard,
    ) -> Experiment:
        """Record the scoring output for this experiment.

        Sets experiment.scorecard_id and propagates scorecard.passed
        to experiment.passed. Requires a backtest result to be attached first.
        """
        exp = self._get_running_experiment(experiment_id)

        if exp.backtest_result_id is None:
            raise ValueError(
                f"Cannot attach Scorecard: "
                f"no backtest_result_id on experiment '{experiment_id}'"
            )
        if exp.scorecard_id is not None:
            raise ValueError(
                f"Experiment '{experiment_id}' already has "
                f"scorecard_id={exp.scorecard_id}"
            )
        if scorecard.backtest_result_id != exp.backtest_result_id:
            raise ValueError(
                f"scorecard.backtest_result_id '{scorecard.backtest_result_id}' "
                f"does not match "
                f"experiment.backtest_result_id '{exp.backtest_result_id}'"
            )

        exp.scorecard_id = scorecard.id
        exp.passed = scorecard.passed
        self.store.save_experiment(exp)
        return exp

    # ------------------------------------------------------------------
    # Terminal transitions
    # ------------------------------------------------------------------

    def finalize_experiment(
        self,
        experiment_id: str,
        *,
        notes: Optional[str] = None,
        next_steps: Optional[str] = None,
    ) -> Experiment:
        """Transition the experiment from RUNNING to COMPLETED.

        Requires all pipeline stages to be complete (scorecard must be
        attached). Use fail_experiment for incomplete pipelines.

        Args:
            notes: Optional annotation appended to experiment.human_notes.
            next_steps: Stored in experiment.next_steps for the learning loop.
        """
        exp = self._get_running_experiment(experiment_id)

        if exp.scorecard_id is None:
            raise ValueError(
                f"Cannot finalize experiment '{experiment_id}': "
                f"no scorecard attached"
            )

        exp.status = ExperimentStatus.COMPLETED
        exp.completed_at = datetime.now(timezone.utc)

        if notes:
            exp.human_notes = (
                exp.human_notes + "\n\n" + notes if exp.human_notes else notes
            )
        if next_steps is not None:
            exp.next_steps = next_steps

        self.store.save_experiment(exp)
        return exp

    def fail_experiment(
        self,
        experiment_id: str,
        *,
        stage: str,
        reason: str,
    ) -> Experiment:
        """Transition the experiment from RUNNING to FAILED.

        Can be called at any point in the pipeline — a strategy does not
        need to be attached first. Record a specific reason; the learning
        loop mines failure_reason for patterns.

        Args:
            stage: Where the failure occurred (e.g. "backtesting", "manual").
            reason: Non-empty description of what went wrong.
        """
        exp = self._get_running_experiment(experiment_id)
        self._require_nonempty(stage, "stage")
        self._require_nonempty(reason, "reason")

        exp.status = ExperimentStatus.FAILED
        exp.completed_at = datetime.now(timezone.utc)
        exp.failure_stage = stage
        exp.failure_reason = reason

        self.store.save_experiment(exp)
        return exp

    # ------------------------------------------------------------------
    # Read-only delegates
    # ------------------------------------------------------------------

    def load_experiment(self, experiment_id: str) -> dict:
        """Return the raw metadata dict for the given experiment ID.

        Returns a plain dict, not a typed Experiment object.
        Full deserialization to a typed model is a Phase 2 enhancement.

        Raises:
            ValueError: If experiment_id is empty.
            FileNotFoundError: If no experiment exists for that ID.
        """
        return self.store.load_experiment(experiment_id)

    def list_experiments(self) -> list[str]:
        """Return sorted IDs of all stored experiments."""
        return self.store.list_experiments()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_running_experiment(self, experiment_id: str) -> Experiment:
        """Load an experiment and assert it is in RUNNING state.

        Raises:
            ValueError: If experiment_id is empty or experiment is not RUNNING.
            FileNotFoundError: If no experiment exists for that ID.
        """
        self._require_nonempty(experiment_id, "experiment_id")
        exp = self._load_as_experiment(experiment_id)
        if exp.status != ExperimentStatus.RUNNING:
            raise ValueError(
                f"Experiment '{experiment_id}' is '{exp.status.value}', "
                f"expected 'running'"
            )
        return exp

    def _load_as_experiment(self, experiment_id: str) -> Experiment:
        """Reconstruct a typed Experiment from its stored metadata dict.

        Scoped to Experiment fields only. Does not deserialize nested
        pipeline objects (BacktestResult, Scorecard, etc.).
        """
        d = self.store.load_experiment(experiment_id)
        return Experiment(
            # Required fields
            name=d["name"],
            hypothesis_id=d["hypothesis_id"],
            spec_id=d["spec_id"],
            # Auto-generated — override defaults with stored values
            id=d["id"],
            created_at=datetime.fromisoformat(d["created_at"]),
            # Optional scalars
            completed_at=(
                datetime.fromisoformat(d["completed_at"])
                if d.get("completed_at") is not None
                else None
            ),
            status=ExperimentStatus(d["status"]),
            strategy_id=d.get("strategy_id"),
            backtest_result_id=d.get("backtest_result_id"),
            scorecard_id=d.get("scorecard_id"),
            parent_experiment_id=d.get("parent_experiment_id"),
            passed=d.get("passed"),
            failure_stage=d.get("failure_stage"),
            failure_reason=d.get("failure_reason"),
            human_notes=d.get("human_notes"),
            next_steps=d.get("next_steps"),
            # Lists
            child_experiment_ids=d.get("child_experiment_ids", []),
            source_note_ids=d.get("source_note_ids", []),
            tags=d.get("tags", []),
        )

    @staticmethod
    def _require_nonempty(value: str, field_name: str) -> None:
        if not value.strip():
            raise ValueError(f"{field_name} cannot be empty")
