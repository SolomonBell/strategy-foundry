"""Strategy Intermediate Representation (IR).

The IR is the canonical machine-readable form of a strategy.  It sits
between the human-oriented StrategySpec and target-specific code generators
(LEAN, Backtrader, vectorbt, etc.):

    StrategySpec
         |
    StrategyCompiler.compile()
         |
    StrategyIR  ←── this module
         |
    [future] LEANGenerator | BacktraderGenerator | VectorbtGenerator

Design principles:
- Fields are typed, not prose: list[SignalIR] instead of a descriptive string.
- Serialization is explicit: to_dict() / from_dict() — no magic.
- Immutable by convention: construct once, read many.
- No execution logic: the IR describes a strategy, it does not run one.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Nested types
# ---------------------------------------------------------------------------


@dataclass
class SignalIR:
    """A single quantitative signal as it appears in the IR.

    Preserves the name, lookback, and description from the StrategySpec's
    SignalDefinition objects.  Code generators read these fields to emit
    indicator calculations.
    """

    name: str
    lookback: int
    description: str
    condition: dict | None = None  # serialized SignalCondition, if any

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "lookback": self.lookback,
            "description": self.description,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SignalIR:
        return cls(
            name=data["name"],
            lookback=data["lookback"],
            description=data["description"],
            condition=data.get("condition"),
        )


@dataclass
class RiskManagementIR:
    """Risk controls extracted from the StrategySpec.

    Each field maps directly to a runtime guard a code generator can emit.
    None means "not defined in this spec" — the generator decides whether
    to apply a default or omit the guard entirely.
    """

    max_position_pct: float
    stop_loss_pct: Optional[float]          # negative fraction, e.g. -0.08
    max_drawdown_cutoff: Optional[float]    # negative fraction, e.g. -0.20

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RiskManagementIR:
        return cls(
            max_position_pct=data["max_position_pct"],
            stop_loss_pct=data.get("stop_loss_pct"),
            max_drawdown_cutoff=data.get("max_drawdown_cutoff"),
        )


# ---------------------------------------------------------------------------
# StrategyIR
# ---------------------------------------------------------------------------


@dataclass
class StrategyIR:
    """Intermediate representation of a trading strategy.

    Produced by StrategyCompiler.compile(spec).  Consumed by code generators.
    All fields are derived deterministically from the source StrategySpec —
    no AI, no randomness, no external calls.

    Attributes:
        spec_id:               UUID of the originating StrategySpec.
        spec_name:             Human-readable name copied from the spec.
        spec_version:          Version integer from the spec.
        hypothesis_id:         Lineage pointer back to the Hypothesis.
        compiled_at:           UTC timestamp of this compilation (varies per run).
        symbols:               Ticker list from spec.universe.
        benchmark:             Benchmark ticker from spec.benchmark.
        frequency:             Bar frequency string, e.g. "daily".
        signals:               Structured signal objects (name, lookback, description).
        entry_conditions:      Entry rule prose split into discrete sentences.
        exit_conditions:       Exit rule prose split into discrete sentences.
        position_sizing_type:  "full_position" | "equal_weight" | "fractional".
        position_sizing_notes: Original prose from spec.position_sizing.
        max_position_pct:      Maximum allocation per position.
        risk_management:       Typed risk control settings.
        in_sample_start:       Start of training period.
        in_sample_end:         End of training period.
        out_of_sample_start:   Start of validation period.
        out_of_sample_end:     End of validation period.
        rebalance_frequency:   e.g. "monthly", "event-driven".
    """

    # Provenance
    spec_id: str
    spec_name: str
    spec_version: int
    hypothesis_id: str
    compiled_at: datetime

    # Market
    symbols: list[str]
    benchmark: str
    frequency: str

    # Signals
    signals: list[SignalIR]

    # Rules
    entry_conditions: list[str]
    exit_conditions: list[str]

    # Position
    position_sizing_type: str
    position_sizing_notes: str
    max_position_pct: float

    # Risk
    risk_management: RiskManagementIR

    # Date ranges
    in_sample_start: date
    in_sample_end: date
    out_of_sample_start: date
    out_of_sample_end: date
    rebalance_frequency: str

    # Dynamic sizing (serialized PositionSizingModel dict, or None)
    position_sizing_model: dict | None = None

    # ---------------------------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of this IR."""
        return {
            "spec_id": self.spec_id,
            "spec_name": self.spec_name,
            "spec_version": self.spec_version,
            "hypothesis_id": self.hypothesis_id,
            "compiled_at": self.compiled_at.isoformat(),
            "symbols": list(self.symbols),
            "benchmark": self.benchmark,
            "frequency": self.frequency,
            "signals": [s.to_dict() for s in self.signals],
            "entry_conditions": list(self.entry_conditions),
            "exit_conditions": list(self.exit_conditions),
            "position_sizing_type": self.position_sizing_type,
            "position_sizing_notes": self.position_sizing_notes,
            "max_position_pct": self.max_position_pct,
            "risk_management": self.risk_management.to_dict(),
            "in_sample_start": self.in_sample_start.isoformat(),
            "in_sample_end": self.in_sample_end.isoformat(),
            "out_of_sample_start": self.out_of_sample_start.isoformat(),
            "out_of_sample_end": self.out_of_sample_end.isoformat(),
            "rebalance_frequency": self.rebalance_frequency,
            "position_sizing_model": self.position_sizing_model,
        }

    @classmethod
    def from_dict(cls, data: dict) -> StrategyIR:
        """Reconstruct a StrategyIR from its serialized dict."""
        return cls(
            spec_id=data["spec_id"],
            spec_name=data["spec_name"],
            spec_version=data["spec_version"],
            hypothesis_id=data["hypothesis_id"],
            compiled_at=datetime.fromisoformat(data["compiled_at"]),
            symbols=data["symbols"],
            benchmark=data["benchmark"],
            frequency=data["frequency"],
            signals=[SignalIR.from_dict(s) for s in data.get("signals", [])],
            entry_conditions=data["entry_conditions"],
            exit_conditions=data["exit_conditions"],
            position_sizing_type=data["position_sizing_type"],
            position_sizing_notes=data["position_sizing_notes"],
            max_position_pct=data["max_position_pct"],
            risk_management=RiskManagementIR.from_dict(data["risk_management"]),
            in_sample_start=date.fromisoformat(data["in_sample_start"]),
            in_sample_end=date.fromisoformat(data["in_sample_end"]),
            out_of_sample_start=date.fromisoformat(data["out_of_sample_start"]),
            out_of_sample_end=date.fromisoformat(data["out_of_sample_end"]),
            rebalance_frequency=data["rebalance_frequency"],
            position_sizing_model=data.get("position_sizing_model"),
        )


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class CompilationError(Exception):
    """Raised by StrategyCompiler when a spec cannot be compiled.

    Attributes:
        errors: List of specific blocking issues found during compilation.
    """

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        joined = "; ".join(errors)
        super().__init__(
            f"Compilation failed with {len(errors)} error(s): {joined}"
        )
