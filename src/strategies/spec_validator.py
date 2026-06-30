"""Validation of StrategySpec objects.

StrategySpec.__post_init__ enforces structural invariants at construction time
(non-empty universe, date ordering, numeric bounds).  StrategySpecValidator
runs after construction and adds:

  - Presence checks for free-text fields (entry_rules, exit_rules, etc.)
  - Domain-level warnings: missing signals, missing stop-loss, short periods
  - A structured ValidationResult that callers can inspect or display
"""

from dataclasses import dataclass, field

from src.core.models import StrategySpec

# Minimum recommended period lengths
_MIN_IN_SAMPLE_DAYS = 3 * 365   # 3 years
_MIN_OUT_OF_SAMPLE_DAYS = 365   # 1 year


@dataclass
class ValidationResult:
    """Outcome of validating a StrategySpec.

    Attributes:
        is_valid:  True when there are no errors (warnings do not block).
        errors:    Blocking issues that must be resolved before use.
        warnings:  Non-blocking concerns worth reviewing before production use.
    """

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Alias for is_valid; consistent with other Result types in this codebase."""
        return self.is_valid

    def summary(self) -> str:
        """One-line status string, e.g. 'VALID | 1 warning(s)'."""
        status = "VALID" if self.is_valid else "INVALID"
        parts = [status]
        if self.errors:
            parts.append(f"{len(self.errors)} error(s)")
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning(s)")
        return " | ".join(parts)


class StrategySpecValidator:
    """Validates a fully constructed StrategySpec and returns a ValidationResult.

    Usage::

        result = StrategySpecValidator().validate(spec)
        if not result.is_valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def validate(self, spec: StrategySpec) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []

        self._check_text_fields(spec, errors)
        self._check_universe(spec, errors)
        self._check_signals(spec, warnings)
        self._check_stop_loss(spec, warnings)
        self._check_period_lengths(spec, warnings)

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_text_fields(spec: StrategySpec, errors: list[str]) -> None:
        required = {
            "description": spec.description,
            "entry_rules": spec.entry_rules,
            "exit_rules": spec.exit_rules,
            "position_sizing": spec.position_sizing,
            "benchmark": spec.benchmark,
        }
        for field_name, value in required.items():
            if not value.strip():
                errors.append(f"{field_name} cannot be empty")

    @staticmethod
    def _check_universe(spec: StrategySpec, errors: list[str]) -> None:
        if not spec.universe:
            errors.append("universe must contain at least one instrument")

    @staticmethod
    def _check_signals(spec: StrategySpec, warnings: list[str]) -> None:
        if not spec.signals:
            warnings.append(
                "No signals defined; the strategy code generator will have no signal context"
            )

    @staticmethod
    def _check_stop_loss(spec: StrategySpec, warnings: list[str]) -> None:
        if spec.stop_loss_pct is None:
            warnings.append(
                "No stop-loss defined; consider adding downside protection"
            )

    @staticmethod
    def _check_period_lengths(spec: StrategySpec, warnings: list[str]) -> None:
        is_days = (spec.in_sample_end - spec.in_sample_start).days
        oos_days = (spec.out_of_sample_end - spec.out_of_sample_start).days

        if is_days < _MIN_IN_SAMPLE_DAYS:
            warnings.append(
                f"In-sample period is {is_days} days "
                f"(< {_MIN_IN_SAMPLE_DAYS} recommended); "
                "may be insufficient for training"
            )
        if oos_days < _MIN_OUT_OF_SAMPLE_DAYS:
            warnings.append(
                f"Out-of-sample period is {oos_days} days "
                f"(< {_MIN_OUT_OF_SAMPLE_DAYS} recommended); "
                "may be insufficient for validation"
            )
