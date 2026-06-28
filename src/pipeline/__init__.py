"""Pipeline interface layer for Strategy Foundry.

Provides abstract base classes that define the contracts each pipeline stage
must satisfy. Concrete implementations live in their own modules; the
interfaces are imported here for convenience.
"""

from .interfaces import (
    AnalysisProvider,
    BacktestRunner,
    ImprovementPlanProvider,
    MutationProvider,
    ScoreProvider,
)

__all__ = [
    "AnalysisProvider",
    "BacktestRunner",
    "ImprovementPlanProvider",
    "MutationProvider",
    "ScoreProvider",
]
