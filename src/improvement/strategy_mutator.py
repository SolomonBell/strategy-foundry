"""StrategyMutator — applies ImprovementPlan changes to a StrategySpec.

Phase 5D: deterministic, no LLM calls, no backtest execution.

Inputs:   StrategySpec, ImprovementPlan
Outputs:  MutationResult (contains a new mutated StrategySpec)

Behavior:
  1. Deep-copies the original StrategySpec (original is never mutated).
  2. Assigns a new UUID and increments the version counter.
  3. Iterates through ImprovementPlan.changes in stable order.
  4. Applies each change whose field_path is supported.
  5. Skips unsupported paths and records them with a warning.
  6. Validates the mutated StrategySpec before returning.

Supported field paths (v1):
  - signals[N].lookback          integer ≥ 1
  - stop_loss_pct                negative float, or None to remove
  - entry_rules                  string replacement
  - exit_rules                   string replacement
  - position_size_pct            alias for max_position_pct; float in (0, 1]
  - max_position_pct             float in (0, 1]
  - position_sizing              string replacement

All other paths are skipped and recorded in MutationResult.skipped_changes.
"""

from __future__ import annotations

import copy
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.improvement.improvement_plan import ImprovementChange, ImprovementPlan

if TYPE_CHECKING:
    from src.core.models import StrategySpec


# Regex to parse "signals[N].lookback"
_SIGNAL_LOOKBACK_RE = re.compile(r"^signals\[(\d+)\]\.lookback$")

# Paths handled by simple string/float replacement (not via regex)
_SIMPLE_PATHS: frozenset[str] = frozenset(
    {"stop_loss_pct", "entry_rules", "exit_rules",
     "position_size_pct", "max_position_pct", "position_sizing"}
)


@dataclass
class MutationResult:
    """Output produced by StrategyMutator.mutate().

    Attributes:
        original_strategy_id: UUID of the source StrategySpec.
        mutated_spec:         New StrategySpec with applied changes.
                              Has a fresh UUID and an incremented version.
        applied_changes:      Changes that were successfully applied.
        skipped_changes:      Changes that were not applied (unsupported path,
                              invalid value, or out-of-range index).
        warnings:             Human-readable notes about skipped changes
                              or validation issues.
    """

    original_strategy_id: str
    mutated_spec: "StrategySpec"
    applied_changes: list[ImprovementChange]
    skipped_changes: list[ImprovementChange]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_strategy_id": self.original_strategy_id,
            "mutated_spec": self.mutated_spec.to_dict(),
            "applied_changes": [c.to_dict() for c in self.applied_changes],
            "skipped_changes": [c.to_dict() for c in self.skipped_changes],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MutationResult:
        from src.strategies.spec_io import _dict_to_strategy_spec

        return cls(
            original_strategy_id=data["original_strategy_id"],
            mutated_spec=_dict_to_strategy_spec(data["mutated_spec"]),
            applied_changes=[
                ImprovementChange.from_dict(c) for c in data.get("applied_changes", [])
            ],
            skipped_changes=[
                ImprovementChange.from_dict(c) for c in data.get("skipped_changes", [])
            ],
            warnings=list(data.get("warnings", [])),
        )


class StrategyMutator:
    """Applies a structured ImprovementPlan to a StrategySpec.

    Creates and returns a new StrategySpec; the original is never modified.
    All changes are applied in the order they appear in ImprovementPlan.changes.

    Usage::

        mutator = StrategyMutator()
        result = mutator.mutate(spec, plan)
        print(result.mutated_spec.version)   # original.version + 1
        print(len(result.applied_changes))
        print(len(result.skipped_changes))
    """

    def mutate(
        self,
        spec: "StrategySpec",
        plan: ImprovementPlan,
    ) -> MutationResult:
        """Apply ImprovementPlan.changes to *spec* and return a MutationResult.

        Args:
            spec: Original StrategySpec (never modified).
            plan: ImprovementPlan whose changes are applied in order.

        Returns:
            MutationResult with the new spec, applied/skipped change lists,
            and any warnings.
        """
        original_id = spec.id

        # Deep copy so the original is never touched
        mutated: "StrategySpec" = copy.deepcopy(spec)

        # Give the mutated spec a distinct identity
        mutated.id = str(uuid.uuid4())
        mutated.version = spec.version + 1
        mutated.created_at = datetime.now(timezone.utc)

        applied: list[ImprovementChange] = []
        skipped: list[ImprovementChange] = []
        warnings: list[str] = []

        for change in plan.changes:
            self._apply_change(mutated, change, applied, skipped, warnings)

        # Final validation — surfaces constraint violations introduced by mutation
        try:
            mutated.__post_init__()
        except ValueError as exc:
            warnings.append(f"Mutated spec failed post-mutation validation: {exc}")

        return MutationResult(
            original_strategy_id=original_id,
            mutated_spec=mutated,
            applied_changes=applied,
            skipped_changes=skipped,
            warnings=warnings,
        )

    # -----------------------------------------------------------------------
    # Internal dispatcher
    # -----------------------------------------------------------------------

    @staticmethod
    def _apply_change(
        mutated: "StrategySpec",
        change: ImprovementChange,
        applied: list[ImprovementChange],
        skipped: list[ImprovementChange],
        warnings: list[str],
    ) -> None:
        path = change.field_path

        # --- signals[N].lookback ---
        m = _SIGNAL_LOOKBACK_RE.match(path)
        if m:
            idx = int(m.group(1))
            if idx < 0 or idx >= len(mutated.signals):
                warnings.append(
                    f"Signal index {idx} out of range "
                    f"(spec has {len(mutated.signals)} signal(s)); "
                    f"skipping {path!r}."
                )
                skipped.append(change)
                return
            try:
                new_lb = int(change.proposed_value)
            except (TypeError, ValueError):
                warnings.append(
                    f"Cannot convert proposed lookback {change.proposed_value!r} "
                    f"to int; skipping {path!r}."
                )
                skipped.append(change)
                return
            if new_lb < 1:
                warnings.append(
                    f"Signal lookback must be ≥ 1 (got {new_lb}); "
                    f"skipping {path!r}."
                )
                skipped.append(change)
                return
            mutated.signals[idx].lookback = new_lb
            applied.append(change)
            return

        # --- stop_loss_pct ---
        if path == "stop_loss_pct":
            proposed = change.proposed_value
            if proposed is None:
                mutated.stop_loss_pct = None
                applied.append(change)
                return
            try:
                val = float(proposed)
            except (TypeError, ValueError):
                warnings.append(
                    f"Cannot convert proposed stop_loss_pct {proposed!r} "
                    "to float; skipping."
                )
                skipped.append(change)
                return
            if val >= 0.0:
                warnings.append(
                    f"stop_loss_pct must be negative (got {val}); skipping."
                )
                skipped.append(change)
                return
            mutated.stop_loss_pct = val
            applied.append(change)
            return

        # --- entry_rules ---
        if path == "entry_rules":
            mutated.entry_rules = str(change.proposed_value)
            applied.append(change)
            return

        # --- exit_rules ---
        if path == "exit_rules":
            mutated.exit_rules = str(change.proposed_value)
            applied.append(change)
            return

        # --- position_size_pct / max_position_pct ---
        if path in ("position_size_pct", "max_position_pct"):
            try:
                val = float(change.proposed_value)
            except (TypeError, ValueError):
                warnings.append(
                    f"Cannot convert proposed {path} {change.proposed_value!r} "
                    "to float; skipping."
                )
                skipped.append(change)
                return
            if not (0.0 < val <= 1.0):
                warnings.append(
                    f"{path} must be in (0, 1] (got {val}); skipping."
                )
                skipped.append(change)
                return
            mutated.max_position_pct = val
            applied.append(change)
            return

        # --- position_sizing ---
        if path == "position_sizing":
            mutated.position_sizing = str(change.proposed_value)
            applied.append(change)
            return

        # --- Unsupported ---
        warnings.append(
            f"Unsupported field path {path!r}; change skipped. "
            "Supported paths: signals[N].lookback, stop_loss_pct, "
            "entry_rules, exit_rules, position_size_pct, "
            "max_position_pct, position_sizing."
        )
        skipped.append(change)
