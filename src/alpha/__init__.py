"""src.alpha — Alpha Model DSL and factor primitives.

v1 exports:
    AlphaFactorType            Enum of supported factor families.
    AlphaFactor                Single factor in a composite alpha model.
    AlphaModel                 Complete composite alpha model.
    AlphaModelValidationResult Outcome of a validation run.
    AlphaModelValidator        Validates an AlphaModel instance.
    alpha_model_to_json        Deterministic JSON serialization helper.
"""

from src.alpha.model import (
    AlphaFactor,
    AlphaFactorType,
    AlphaModel,
    AlphaModelValidationResult,
    AlphaModelValidator,
    alpha_model_to_json,
)

__all__ = [
    "AlphaFactor",
    "AlphaFactorType",
    "AlphaModel",
    "AlphaModelValidationResult",
    "AlphaModelValidator",
    "alpha_model_to_json",
]
