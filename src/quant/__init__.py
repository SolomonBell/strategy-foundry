"""src.quant — Quantitative Strategy DSL and factor primitives.

v1 exports:
    QuantFactorType                  Enum of supported factor families.
    QuantFactor                      Single factor definition.
    QuantStrategyDSL                 Complete structured strategy.
    QuantStrategyDSLValidationResult Outcome of a validation run.
    QuantStrategyDSLValidator        Validates a QuantStrategyDSL instance.
    QuantDSLToStrategySpecAdapter    Translates DSL → StrategySpec.
"""

from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import (
    QuantFactor,
    QuantFactorType,
    QuantStrategyDSL,
    QuantStrategyDSLValidationResult,
    QuantStrategyDSLValidator,
)

__all__ = [
    "QuantDSLToStrategySpecAdapter",
    "QuantFactor",
    "QuantFactorType",
    "QuantStrategyDSL",
    "QuantStrategyDSLValidationResult",
    "QuantStrategyDSLValidator",
]
