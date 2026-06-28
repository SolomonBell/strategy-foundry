"""Safety layer between LLM-generated strategy candidates and the deterministic pipeline.

Nothing produced by an LLM should enter the compiler without first passing through
StrategyCandidateValidator.

Flow::

    LLM
    ↓
    StrategyGenerationOutput
    ↓
    StrategyCandidateValidator.validate(candidate)
    ↓
    VALID   → StrategyCandidateValidationResult(valid=True,  strategy_spec=<StrategySpec>)
    INVALID → StrategyCandidateValidationResult(valid=False, errors=[...])

LLMs are expected to generate invalid specs sometimes — that is NOT exceptional.
The validator never raises for ordinary validation failures; it returns them as
structured errors so callers can log, display, or retry cleanly.

Unexpected programmer errors (e.g. passing a non-dict as strategy_spec_candidate)
may still raise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from src.core.models import SignalDefinition, StrategySpec
from src.llm.contracts import StrategyGenerationOutput
from src.strategies.spec_io import _dict_to_strategy_spec
from src.strategies.spec_validator import StrategySpecValidator

# Required scalar string fields that the LLM candidate must supply.
_REQUIRED_STRING_FIELDS = (
    "hypothesis_id",
    "name",
    "description",
    "entry_rules",
    "exit_rules",
    "position_sizing",
)

# Required date fields that the LLM candidate must supply.
_REQUIRED_DATE_FIELDS = (
    "in_sample_start",
    "in_sample_end",
    "out_of_sample_start",
    "out_of_sample_end",
)


@dataclass
class StrategyCandidateValidationResult:
    """Outcome of validating a StrategyGenerationOutput candidate.

    Attributes:
        valid:         True when the candidate produces a usable StrategySpec.
        strategy_spec: The constructed StrategySpec, or None when invalid.
        errors:        Blocking issues. Always empty when valid is True.
        warnings:      Non-blocking concerns. May be present when valid is True.
    """

    valid: bool
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategyCandidateValidationResult:
        spec_data = data.get("strategy_spec")
        spec = _dict_to_strategy_spec(spec_data) if spec_data is not None else None
        return cls(
            valid=bool(data["valid"]),
            strategy_spec=spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class StrategyCandidateValidator:
    """Validates an LLM-generated strategy candidate before it enters the pipeline.

    Parses candidate.strategy_spec_candidate, constructs a StrategySpec, and
    runs the existing StrategySpecValidator. Returns a structured result with all
    errors and warnings collected — never raises for ordinary validation failures.

    Usage::

        validator = StrategyCandidateValidator()
        result = validator.validate(llm_output)
        if result.valid:
            spec = result.strategy_spec
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def validate(
        self, candidate: StrategyGenerationOutput
    ) -> StrategyCandidateValidationResult:
        """Validate *candidate* and return a structured result.

        Args:
            candidate: LLM-generated strategy output to validate.

        Returns:
            A StrategyCandidateValidationResult whose valid flag indicates
            whether the candidate produced a usable StrategySpec.
        """
        raw: dict[str, Any] = candidate.strategy_spec_candidate
        errors: list[str] = []
        warnings: list[str] = []
        kwargs: dict[str, Any] = {}

        self._parse_string_fields(raw, kwargs, errors)
        self._parse_universe(raw, kwargs, errors)
        self._parse_max_position_pct(raw, kwargs, errors)
        self._parse_date_fields(raw, kwargs, errors)
        self._parse_stop_loss_pct(raw, kwargs, errors)
        self._parse_signals(raw, kwargs, errors)
        self._parse_optional_fields(raw, kwargs)

        if errors:
            return StrategyCandidateValidationResult(
                valid=False, strategy_spec=None, errors=errors, warnings=warnings
            )

        try:
            spec = StrategySpec(**kwargs)
        except ValueError as exc:
            errors.append(str(exc))
            return StrategyCandidateValidationResult(
                valid=False, strategy_spec=None, errors=errors, warnings=warnings
            )

        spec_validation = StrategySpecValidator().validate(spec)
        errors.extend(spec_validation.errors)
        warnings.extend(spec_validation.warnings)

        if errors:
            return StrategyCandidateValidationResult(
                valid=False, strategy_spec=None, errors=errors, warnings=warnings
            )

        return StrategyCandidateValidationResult(
            valid=True, strategy_spec=spec, errors=[], warnings=warnings
        )

    # ------------------------------------------------------------------
    # Private parsers — each appends to errors on failure
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_string_fields(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        for fname in _REQUIRED_STRING_FIELDS:
            val = raw.get(fname)
            if val is None:
                errors.append(f"missing required field '{fname}'")
            elif not isinstance(val, str):
                errors.append(
                    f"field '{fname}' must be a string, got {type(val).__name__}"
                )
            else:
                kwargs[fname] = val

    @staticmethod
    def _parse_universe(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        universe = raw.get("universe")
        if universe is None:
            errors.append("missing required field 'universe'")
        elif not isinstance(universe, list):
            errors.append(
                f"field 'universe' must be a list, got {type(universe).__name__}"
            )
        else:
            kwargs["universe"] = [str(u) for u in universe]

    @staticmethod
    def _parse_max_position_pct(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        val = raw.get("max_position_pct")
        if val is None:
            errors.append("missing required field 'max_position_pct'")
        else:
            try:
                kwargs["max_position_pct"] = float(val)
            except (TypeError, ValueError):
                errors.append(
                    f"field 'max_position_pct' must be a number, got {type(val).__name__}"
                )

    @staticmethod
    def _parse_date_fields(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        for fname in _REQUIRED_DATE_FIELDS:
            val = raw.get(fname)
            if val is None:
                errors.append(f"missing required field '{fname}'")
            else:
                try:
                    kwargs[fname] = date.fromisoformat(str(val))
                except ValueError:
                    errors.append(
                        f"field '{fname}' must be a valid ISO date (YYYY-MM-DD), got '{val}'"
                    )

    @staticmethod
    def _parse_stop_loss_pct(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        val = raw.get("stop_loss_pct")
        if val is not None:
            try:
                kwargs["stop_loss_pct"] = float(val)
            except (TypeError, ValueError):
                errors.append(
                    f"field 'stop_loss_pct' must be a number or null, got {type(val).__name__}"
                )

    @staticmethod
    def _parse_signals(
        raw: dict[str, Any], kwargs: dict[str, Any], errors: list[str]
    ) -> None:
        signals_raw = raw.get("signals", [])
        if not signals_raw:
            return
        parsed: list[SignalDefinition] = []
        for i, sig in enumerate(signals_raw):
            try:
                parsed.append(
                    SignalDefinition(
                        name=sig["name"],
                        description=sig["description"],
                        lookback=int(sig["lookback"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"signals[{i}] is invalid: {exc}")
        if parsed:
            kwargs["signals"] = parsed

    @staticmethod
    def _parse_optional_fields(
        raw: dict[str, Any], kwargs: dict[str, Any]
    ) -> None:
        for fname in ("benchmark", "rebalance_frequency"):
            val = raw.get(fname)
            if val is not None:
                kwargs[fname] = str(val)
        val = raw.get("notes")
        if val is not None:
            kwargs["notes"] = str(val)
        val = raw.get("max_drawdown_cutoff")
        if val is not None:
            try:
                kwargs["max_drawdown_cutoff"] = float(val)
            except (TypeError, ValueError):
                pass
