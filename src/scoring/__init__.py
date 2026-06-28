"""Scoring layer for Strategy Foundry.

Phase 5A: ScoringEngine converts BacktestExecutionResult metrics into a
          numeric score (0–100) with pass/fail, failure reasons, warnings,
          and benchmark comparison fields.
"""

from .score_engine import ScoringEngine, ScoringResult, compute_benchmark_return

__all__ = [
    "ScoringEngine",
    "ScoringResult",
    "compute_benchmark_return",
]
