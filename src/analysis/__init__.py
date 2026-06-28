"""Analysis layer for Strategy Foundry.

Phase 5B: deterministic rule-based analysis.
          AnalysisAgent converts BacktestExecutionResult + ScoringResult
          into a structured AnalysisReport with human-readable findings.
"""

from .analysis_agent import AnalysisAgent
from .analysis_report import AnalysisReport

__all__ = [
    "AnalysisAgent",
    "AnalysisReport",
]
