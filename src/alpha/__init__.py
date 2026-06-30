"""src.alpha — Alpha Model DSL and factor primitives.

v1 exports:
    AlphaFactorType            Enum of supported factor families.
    AlphaFactorFamily          Enum of broad investment-thesis families.
    AlphaFactor                Single factor in a composite alpha model.
    AlphaModel                 Complete composite alpha model.
    AlphaModelValidationResult Outcome of a validation run.
    AlphaModelValidator        Validates an AlphaModel instance.
    alpha_model_to_json        Deterministic JSON serialization helper.
    FACTOR_FAMILY              Mapping from AlphaFactorType → AlphaFactorFamily.
    factor_family              Helper: return family for a given type.
"""

from src.alpha.families import FACTOR_FAMILY, AlphaFactorFamily, factor_family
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
    "AlphaFactorFamily",
    "AlphaFactorType",
    "AlphaModel",
    "AlphaModelValidationResult",
    "AlphaModelValidator",
    "FACTOR_FAMILY",
    "alpha_model_to_json",
    "factor_family",
]
