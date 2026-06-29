"""src.portfolio — Portfolio Model and construction primitives.

v1 exports:
    PortfolioSelectionMethod   Enum of asset selection strategies.
    PortfolioWeightingMethod   Enum of position weighting strategies.
    PortfolioConstraints       Hard position and portfolio-level constraints.
    PortfolioModel             Complete portfolio construction specification.
    PortfolioValidationResult  Outcome of a validation run.
    PortfolioModelValidator    Validates a PortfolioModel instance.
    portfolio_model_to_json    Deterministic JSON serialization helper.
"""

from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioModelValidator,
    PortfolioSelectionMethod,
    PortfolioValidationResult,
    PortfolioWeightingMethod,
    portfolio_model_to_json,
)

__all__ = [
    "PortfolioConstraints",
    "PortfolioModel",
    "PortfolioModelValidator",
    "PortfolioSelectionMethod",
    "PortfolioValidationResult",
    "PortfolioWeightingMethod",
    "portfolio_model_to_json",
]
