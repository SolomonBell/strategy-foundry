"""Base types for the generator layer.

The generator layer sits between StrategyIR and target-specific code:

    StrategyIR
         |
    BaseGenerator.generate(ir)
         |
    GeneratedCode  ←── this module
         |
    [file / stdout / experiment artifact]

Every concrete generator (PythonTemplateGenerator, LEANGenerator, etc.)
inherits from BaseGenerator and returns a GeneratedCode.  The GeneratedCode
is a typed, serializable artifact — not an executable.  Nothing in this
module runs strategy logic or touches market data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.compiler.ir import StrategyIR


# ---------------------------------------------------------------------------
# GeneratedCode
# ---------------------------------------------------------------------------


@dataclass
class GeneratedCode:
    """Artifact produced by a generator from a StrategyIR.

    Attributes:
        target:          Generator target identifier, e.g. "python_template".
        strategy_name:   Human-readable name copied from the IR.
        source_spec_id:  UUID of the originating StrategySpec.
        generated_at:    UTC timestamp when this artifact was produced.
        code:            The generated source code as a string.
        warnings:        Non-fatal issues noted during generation.
        metadata:        Target-specific supplementary data.
    """

    target: str
    strategy_name: str
    source_spec_id: str
    generated_at: datetime
    code: str
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this artifact."""
        return {
            "target": self.target,
            "strategy_name": self.strategy_name,
            "source_spec_id": self.source_spec_id,
            "generated_at": self.generated_at.isoformat(),
            "code": self.code,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeneratedCode:
        """Reconstruct a GeneratedCode from its serialized dict."""
        return cls(
            target=data["target"],
            strategy_name=data["strategy_name"],
            source_spec_id=data["source_spec_id"],
            generated_at=datetime.fromisoformat(data["generated_at"]),
            code=data["code"],
            warnings=list(data.get("warnings", [])),
            metadata=dict(data.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# BaseGenerator
# ---------------------------------------------------------------------------


class BaseGenerator(ABC):
    """Abstract base for all strategy code generators.

    Concrete generators implement:
      - target_name  (class attribute or property)
      - generate(ir) → GeneratedCode

    The generate() contract:
      - Must be deterministic: same IR → same code string.
      - Must not fetch market data, call APIs, or use AI.
      - Must return a GeneratedCode whose ``code`` field is a non-empty string.
    """

    @property
    @abstractmethod
    def target_name(self) -> str:
        """Unique identifier for this generator's output target."""

    @abstractmethod
    def generate(self, ir: StrategyIR) -> GeneratedCode:
        """Generate target code from the given StrategyIR.

        Args:
            ir: A compiled StrategyIR.

        Returns:
            A GeneratedCode artifact containing the generated source code.
        """
