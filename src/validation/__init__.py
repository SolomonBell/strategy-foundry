"""Walk-forward and out-of-sample validation for Strategy Foundry.

Provides structured three-period evaluation (train / validation /
out-of-sample) without calling the LLM or generating new candidates.

Exports:
    CandidateWindowExecutionService  Adapts ResearchExecutionService to WindowExecutionService.
    ValidationWindow                 One evaluation split with three date periods.
    WalkForwardValidationResult      Combined result from all three periods.
    WalkForwardValidator             Orchestrates the three-period evaluation.
    WindowExecutionResult            Backtest outcome for a single period.
"""

from src.validation.candidate_window_execution_service import CandidateWindowExecutionService
from src.validation.validation_window import ValidationWindow
from src.validation.walk_forward_validator import (
    WalkForwardValidationResult,
    WalkForwardValidator,
    WindowExecutionResult,
)

__all__ = [
    "CandidateWindowExecutionService",
    "ValidationWindow",
    "WalkForwardValidationResult",
    "WalkForwardValidator",
    "WindowExecutionResult",
]
