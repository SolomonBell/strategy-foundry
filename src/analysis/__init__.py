"""Analysis layer for Strategy Foundry.

Deterministic rule-based analysis.  AnalysisAgent converts
BacktestExecutionResult + ScoringResult into a structured AnalysisReport.
"""

from .analysis_agent import AnalysisAgent
from .analysis_report import AnalysisReport

__all__ = [
    "AnalysisAgent",
    "AnalysisReport",
]
