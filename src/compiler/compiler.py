"""StrategyCompiler: transforms a StrategySpec into a StrategyIR.

The compiler is the bridge between human-authored strategy specifications and
machine-consumable intermediate representations.  It is deliberately simple
and deterministic: no AI, no randomness, no external calls.

The compilation pipeline:

    1. Validate compilability (blocking field checks).
    2. Extract structured data (signals, periods, risk controls).
    3. Split prose rules into discrete condition sentences.
    4. Classify position sizing type from numeric fields.
    5. Emit a StrategyIR.

This architecture mirrors compiler design intentionally.  A StrategySpec is
source code; a StrategyIR is its typed AST; a future LEANGenerator or
BacktraderGenerator is a backend that emits executable code from the IR.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from src.core.models import StrategySpec
from src.compiler.ir import (
    CompilationError,
    RiskManagementIR,
    SignalIR,
    StrategyIR,
)


# ---------------------------------------------------------------------------
# Module-level helpers (pure functions, no state)
# ---------------------------------------------------------------------------


def _split_conditions(prose: str) -> list[str]:
    """Split prose rule text into discrete condition sentences.

    Splits on ". " (period followed by whitespace) so each sentence becomes
    one condition string.  Trailing periods are stripped.  Empty fragments
    are discarded.

    Example:
        "Buy on golden cross. Evaluate at close; execute at open."
        → ["Buy on golden cross", "Evaluate at close; execute at open"]
    """
    parts = re.split(r"\.\s+", prose.strip())
    return [p.rstrip(".").strip() for p in parts if p.strip()]


def _classify_position_sizing(spec: StrategySpec) -> str:
    """Derive a position sizing type label from the spec's numeric fields.

    Rules (evaluated in order):
      - max_position_pct >= 1.0               → "full_position"
      - max_position_pct ≈ 1 / len(universe)  → "equal_weight"
      - otherwise                             → "fractional"

    All rules are deterministic and require no prose parsing.
    """
    pct = spec.max_position_pct
    if pct >= 1.0:
        return "full_position"
    if spec.universe and abs(pct - 1.0 / len(spec.universe)) < 1e-6:
        return "equal_weight"
    return "fractional"


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------


class StrategyCompiler:
    """Compiles a StrategySpec into a StrategyIR.

    Usage::

        ir = StrategyCompiler().compile(spec)

    The same spec always produces an IR with identical fields (except
    ``compiled_at``, which is stamped at call time).

    Raises:
        CompilationError: If the spec is missing required fields.
    """

    def compile(self, spec: StrategySpec) -> StrategyIR:
        """Transform a StrategySpec into a StrategyIR.

        Args:
            spec: A fully constructed StrategySpec.  The compiler performs
                  additional compilation-phase checks beyond __post_init__.

        Returns:
            A new StrategyIR derived entirely from the spec's fields.

        Raises:
            CompilationError: If any required field is empty or missing.
        """
        self._validate(spec)

        signals = [
            SignalIR(
                name=s.name,
                lookback=s.lookback,
                description=s.description,
                condition=s.condition.to_dict() if s.condition is not None else None,
            )
            for s in spec.signals
        ]

        risk = RiskManagementIR(
            max_position_pct=spec.max_position_pct,
            stop_loss_pct=spec.stop_loss_pct,
            max_drawdown_cutoff=spec.max_drawdown_cutoff,
        )

        return StrategyIR(
            # Provenance
            spec_id=spec.id,
            spec_name=spec.name,
            spec_version=spec.version,
            hypothesis_id=spec.hypothesis_id,
            compiled_at=datetime.now(timezone.utc),
            # Market
            symbols=list(spec.universe),
            benchmark=spec.benchmark,
            frequency=spec.data_frequency.value,
            # Signals
            signals=signals,
            # Rules — prose split into discrete sentences
            entry_conditions=_split_conditions(spec.entry_rules),
            exit_conditions=_split_conditions(spec.exit_rules),
            # Position
            position_sizing_type=_classify_position_sizing(spec),
            position_sizing_notes=spec.position_sizing,
            max_position_pct=spec.max_position_pct,
            # Risk
            risk_management=risk,
            # Periods
            in_sample_start=spec.in_sample_start,
            in_sample_end=spec.in_sample_end,
            out_of_sample_start=spec.out_of_sample_start,
            out_of_sample_end=spec.out_of_sample_end,
            rebalance_frequency=spec.rebalance_frequency,
            # Dynamic sizing
            position_sizing_model=(
                spec.position_sizing_model.to_dict()
                if spec.position_sizing_model is not None
                else None
            ),
        )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(spec: StrategySpec) -> None:
        """Raise CompilationError if spec has blocking issues."""
        errors: list[str] = []

        if not spec.universe:
            errors.append("universe cannot be empty")
        if not spec.entry_rules.strip():
            errors.append("entry_rules cannot be empty")
        if not spec.exit_rules.strip():
            errors.append("exit_rules cannot be empty")
        if not spec.benchmark.strip():
            errors.append("benchmark cannot be empty")
        if not spec.position_sizing.strip():
            errors.append("position_sizing cannot be empty")

        if errors:
            raise CompilationError(errors)
