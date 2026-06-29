"""src.quant — Quantitative Strategy DSL and factor primitives.

v1 exports:
    QuantFactorType                  Enum of supported factor families.
    QuantFactor                      Single factor definition.
    QuantStrategyDSL                 Complete structured strategy.
    QuantStrategyDSLValidationResult Outcome of a validation run.
    QuantStrategyDSLValidator        Validates a QuantStrategyDSL instance.
"""

from src.quant.dsl import (
    QuantFactor,
    QuantFactorType,
    QuantStrategyDSL,
    QuantStrategyDSLValidationResult,
    QuantStrategyDSLValidator,
)

__all__ = [
    "QuantFactor",
    "QuantFactorType",
    "QuantStrategyDSL",
    "QuantStrategyDSLValidationResult",
    "QuantStrategyDSLValidator",
]
