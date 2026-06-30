"""ValidationWindow — one structured evaluation split for walk-forward validation.

A ValidationWindow defines three chronological, non-overlapping date periods:

  train          → in-sample optimisation
  validation     → held-out tuning / early-stopping signal
  out_of_sample  → final evidence, untouched until the end

No LLM calls.  No network calls.  Data model and serialization only.

Classes:
    ValidationWindow
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass
class ValidationWindow:
    """One walk-forward evaluation split with three chronological periods.

    All six boundary dates must be provided.  Periods must be non-empty and
    strictly chronological.  Adjacent periods may share a boundary date
    (train_end == validation_start is valid — no gap is required).

    Attributes:
        train_start:          First day of the training period (inclusive).
        train_end:            Last day of the training period (inclusive).
        validation_start:     First day of the validation period (inclusive).
        validation_end:       Last day of the validation period (inclusive).
        out_of_sample_start:  First day of the out-of-sample period (inclusive).
        out_of_sample_end:    Last day of the out-of-sample period (inclusive).
    """

    train_start: date
    train_end: date
    validation_start: date
    validation_end: date
    out_of_sample_start: date
    out_of_sample_end: date

    @property
    def valid(self) -> bool:
        """True when all periods are non-empty and strictly chronological.

        Each period must satisfy start < end.
        Adjacent periods must satisfy earlier_end <= later_start (overlap-free).
        """
        return (
            self.train_start < self.train_end
            and self.train_end <= self.validation_start
            and self.validation_start < self.validation_end
            and self.validation_end <= self.out_of_sample_start
            and self.out_of_sample_start < self.out_of_sample_end
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "validation_start": self.validation_start.isoformat(),
            "validation_end": self.validation_end.isoformat(),
            "out_of_sample_start": self.out_of_sample_start.isoformat(),
            "out_of_sample_end": self.out_of_sample_end.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ValidationWindow:
        return cls(
            train_start=date.fromisoformat(str(data["train_start"])),
            train_end=date.fromisoformat(str(data["train_end"])),
            validation_start=date.fromisoformat(str(data["validation_start"])),
            validation_end=date.fromisoformat(str(data["validation_end"])),
            out_of_sample_start=date.fromisoformat(str(data["out_of_sample_start"])),
            out_of_sample_end=date.fromisoformat(str(data["out_of_sample_end"])),
        )
