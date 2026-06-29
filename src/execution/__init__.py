"""src.execution — Execution Model and order-handling primitives.

v1 exports:
    ExecutionStyle             Enum of order execution algorithms.
    ExecutionFrequency         Enum of execution cadences.
    ExecutionCostModel         Enum of transaction cost models.
    ExecutionCost              Transaction cost specification.
    ExecutionModel             Complete execution specification.
    ExecutionValidationResult  Outcome of a validation run.
    ExecutionModelValidator    Validates an ExecutionModel instance.
    execution_model_to_json    Deterministic JSON serialization helper.
"""

from src.execution.model import (
    ExecutionCost,
    ExecutionCostModel,
    ExecutionFrequency,
    ExecutionModel,
    ExecutionModelValidator,
    ExecutionStyle,
    ExecutionValidationResult,
    execution_model_to_json,
)

__all__ = [
    "ExecutionCost",
    "ExecutionCostModel",
    "ExecutionFrequency",
    "ExecutionModel",
    "ExecutionModelValidator",
    "ExecutionStyle",
    "ExecutionValidationResult",
    "execution_model_to_json",
]
