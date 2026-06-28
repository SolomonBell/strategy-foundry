"""BacktestExecutionResult and BacktestStatus — outputs of a backtesting engine run."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class BacktestStatus(str, Enum):
    """Lifecycle state of a single backtest execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BacktestExecutionResult:
    """Typed artifact produced by a BacktestEngine after a run.

    This is a pure data container — it records what happened during an
    execution attempt, not what the strategy does.  All fields are
    JSON-serializable so the result can be stored alongside experiment
    metadata.

    Attributes:
        engine_name:     Name of the engine that produced this result.
        strategy_name:   Name copied from the StrategyIR/GeneratedCode.
        status:          Terminal state of the execution attempt.
        start_time:      UTC timestamp when prepare() was called, or None.
        end_time:        UTC timestamp when cleanup() completed, or None.
        stdout:          Captured standard output from the engine process.
        stderr:          Captured standard error from the engine process.
        artifacts:       Named output files produced (name → file path).
        metrics:         Numeric results (e.g. sharpe_ratio → 0.81).
        warnings:        Non-fatal notes recorded during execution.
        errors:          Error messages that caused a FAILED status.
    """

    engine_name: str
    strategy_name: str
    status: BacktestStatus
    start_time: datetime | None = None
    end_time: datetime | None = None
    stdout: str = ""
    stderr: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "engine_name": self.engine_name,
            "strategy_name": self.strategy_name,
            "status": self.status.value,
            "start_time": self.start_time.isoformat() if self.start_time is not None else None,
            "end_time": self.end_time.isoformat() if self.end_time is not None else None,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "artifacts": dict(self.artifacts),
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BacktestExecutionResult:
        """Reconstruct a BacktestExecutionResult from its serialized dict."""
        return cls(
            engine_name=data["engine_name"],
            strategy_name=data["strategy_name"],
            status=BacktestStatus(data["status"]),
            start_time=(
                datetime.fromisoformat(data["start_time"])
                if data.get("start_time") is not None
                else None
            ),
            end_time=(
                datetime.fromisoformat(data["end_time"])
                if data.get("end_time") is not None
                else None
            ),
            stdout=data.get("stdout", ""),
            stderr=data.get("stderr", ""),
            artifacts=dict(data.get("artifacts", {})),
            metrics=dict(data.get("metrics", {})),
            warnings=list(data.get("warnings", [])),
            errors=list(data.get("errors", [])),
        )
