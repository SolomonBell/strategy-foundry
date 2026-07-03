"""Core data models for the Strategy Foundry research pipeline.

Each model maps to a stage in the pipeline:
  ResearchNote → Hypothesis → StrategySpec → GeneratedStrategy
  → BacktestResult → Scorecard → Experiment → LearningMemory

All models are plain dataclasses with no external dependencies.
Use to_dict() for JSON serialization.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Optional

from .enums import (
    ConfidenceLevel,
    DataFrequency,
    ExperimentStatus,
    GenerationMethod,
    HypothesisStatus,
    MemoryType,
    OverfittingRisk,
    SourceType,
    ValidationStatus,
)


# ---------------------------------------------------------------------------
# Serialization helper
# ---------------------------------------------------------------------------


def _to_serializable(obj: Any) -> Any:
    """Recursively convert an object to a JSON-serializable form."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):  # must precede date check; datetime is a subclass of date
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


@dataclass
class PositionSizingModel:
    """Structured position-sizing specification for a compiled strategy.

    method values:
      "fixed_fraction"      — constant fraction per position (default behaviour)
      "inverse_volatility"  — allocate 1/σ, capped at max_position_pct
      "volatility_target"   — allocate target_volatility/σ, capped
      "capped_position"     — fixed fraction with hard cap and floor
    """

    _VALID_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"fixed_fraction", "inverse_volatility", "volatility_target", "capped_position"}
    )

    method: str
    target_volatility: float | None = None  # only for volatility_target
    lookback: int = 63                      # bars for realized-vol window
    max_position_pct: float | None = None
    min_position_pct: float | None = None

    def __post_init__(self) -> None:
        if self.method not in self._VALID_METHODS:
            raise ValueError(
                f"PositionSizingModel.method must be one of "
                f"{sorted(self._VALID_METHODS)}, got {self.method!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "target_volatility": self.target_volatility,
            "lookback": self.lookback,
            "max_position_pct": self.max_position_pct,
            "min_position_pct": self.min_position_pct,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PositionSizingModel:
        return cls(
            method=str(data["method"]),
            target_volatility=(
                float(data["target_volatility"])
                if data.get("target_volatility") is not None
                else None
            ),
            lookback=int(data.get("lookback", 63)),
            max_position_pct=(
                float(data["max_position_pct"])
                if data.get("max_position_pct") is not None
                else None
            ),
            min_position_pct=(
                float(data["min_position_pct"])
                if data.get("min_position_pct") is not None
                else None
            ),
        )


@dataclass
class SignalCondition:
    """Structured comparison condition on a signal's computed value.

    Represents: signal_value <operator> <threshold | sma(signal, sma_lookback)>

    Exactly one of threshold or sma_lookback must be provided.

    Examples::
        SignalCondition(operator="<", threshold=30.0)    # rsi_14 < 30
        SignalCondition(operator=">", threshold=70.0)    # rsi_14 > 70
        SignalCondition(operator="<", sma_lookback=120)  # hvol_20 < sma(hvol_20, 120)
        SignalCondition(operator="<", threshold=0.02)    # atr_20 < 2%
        SignalCondition(operator=">", threshold=0.0)     # momentum_60 > 0
    """

    _VALID_OPERATORS: ClassVar[frozenset[str]] = frozenset({"<", ">"})

    operator: str
    threshold: float | None = None
    sma_lookback: int | None = None

    def __post_init__(self) -> None:
        if self.operator not in self._VALID_OPERATORS:
            raise ValueError(
                f"SignalCondition.operator must be '<' or '>', got {self.operator!r}"
            )
        has_threshold = self.threshold is not None
        has_sma = self.sma_lookback is not None
        if has_threshold == has_sma:
            raise ValueError(
                "SignalCondition requires exactly one of 'threshold' or 'sma_lookback'"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "threshold": self.threshold,
            "sma_lookback": self.sma_lookback,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignalCondition:
        return cls(
            operator=str(data["operator"]),
            threshold=float(data["threshold"]) if data.get("threshold") is not None else None,
            sma_lookback=int(data["sma_lookback"]) if data.get("sma_lookback") is not None else None,
        )


@dataclass
class SignalDefinition:
    """A single quantitative signal used by a strategy.

    Nested within StrategySpec.signals to describe what is measured
    and over what lookback window.
    """

    name: str
    description: str
    lookback: int  # bars
    condition: SignalCondition | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SignalDefinition.name cannot be empty")
        if self.lookback < 1:
            raise ValueError("SignalDefinition.lookback must be at least 1 bar")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "lookback": self.lookback,
            "condition": self.condition.to_dict() if self.condition is not None else None,
        }
        return d


# ---------------------------------------------------------------------------
# Pipeline models
# ---------------------------------------------------------------------------


@dataclass
class ResearchNote:
    """A single piece of source material ingested into the research pipeline.

    Created during the Research Ingestion stage. Provides the raw material
    from which Hypotheses are derived.
    """

    source_type: SourceType
    source_ref: str          # URL, file path, or citation string
    title: str
    summary: str             # Structured prose summary of the source

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Optional enrichment
    raw_text_path: Optional[str] = None
    key_hypotheses: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    asset_class: str = ""
    frequency: DataFrequency = DataFrequency.DAILY
    regime_notes: Optional[str] = None
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("ResearchNote.title cannot be empty")
        if not self.summary.strip():
            raise ValueError("ResearchNote.summary cannot be empty")
        if not self.source_ref.strip():
            raise ValueError("ResearchNote.source_ref cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class Hypothesis:
    """A formally stated, falsifiable claim about a market edge.

    Every strategy must trace back to a Hypothesis. The null_hypothesis
    field forces explicit statement of what would disprove the claim.
    """

    thesis: str              # One clear, testable claim
    expected_edge: str       # Mechanism — why should this work?
    null_hypothesis: str     # What would falsify this?
    signal_description: str  # What is measured and how
    asset_class: str

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Lineage
    source_note_ids: list[str] = field(default_factory=list)
    parent_experiment_id: Optional[str] = None

    # Classification
    frequency: DataFrequency = DataFrequency.DAILY
    regime_conditions: Optional[str] = None
    confidence_prior: ConfidenceLevel = ConfidenceLevel.MEDIUM
    status: HypothesisStatus = HypothesisStatus.DRAFT

    def __post_init__(self) -> None:
        if not self.thesis.strip():
            raise ValueError("Hypothesis.thesis cannot be empty")
        if not self.null_hypothesis.strip():
            raise ValueError("Hypothesis.null_hypothesis cannot be empty")
        if not self.expected_edge.strip():
            raise ValueError("Hypothesis.expected_edge cannot be empty")
        if not self.asset_class.strip():
            raise ValueError("Hypothesis.asset_class cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class StrategySpec:
    """A complete, machine-readable description of a strategy.

    The contract between the Strategy Generator and the Code Generator.
    The spec must be sufficient to generate strategy code without
    additional context. Enforces that out-of-sample dates are defined
    before the backtest runs, preventing post-hoc period selection.
    """

    hypothesis_id: str
    name: str
    description: str
    universe: list[str]       # Tickers, ETFs, or filter description
    in_sample_start: date
    in_sample_end: date
    out_of_sample_start: date
    out_of_sample_end: date
    entry_rules: str
    exit_rules: str
    position_sizing: str
    max_position_pct: float   # Maximum allocation per position (0, 1]

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1

    # Configuration
    data_frequency: DataFrequency = DataFrequency.DAILY
    benchmark: str = "SPY"
    signals: list[SignalDefinition] = field(default_factory=list)
    stop_loss_pct: Optional[float] = None          # e.g., -0.05 for a 5% stop
    max_drawdown_cutoff: Optional[float] = None    # Halt if drawdown exceeds this
    rebalance_frequency: str = "monthly"
    notes: Optional[str] = None
    position_sizing_model: Optional[PositionSizingModel] = None

    def __post_init__(self) -> None:
        if not self.universe:
            raise ValueError("StrategySpec.universe cannot be empty")
        if not self.name.strip():
            raise ValueError("StrategySpec.name cannot be empty")
        if self.in_sample_end <= self.in_sample_start:
            raise ValueError("in_sample_end must be after in_sample_start")
        if self.out_of_sample_end <= self.out_of_sample_start:
            raise ValueError("out_of_sample_end must be after out_of_sample_start")
        if self.out_of_sample_start <= self.in_sample_end:
            raise ValueError(
                "out_of_sample_start must be strictly after in_sample_end "
                "(no overlap between IS and OOS periods)"
            )
        if not (0.0 < self.max_position_pct <= 1.0):
            raise ValueError("max_position_pct must be in the range (0, 1]")
        if self.stop_loss_pct is not None and self.stop_loss_pct >= 0.0:
            raise ValueError(
                "stop_loss_pct must be negative (e.g., -0.05 for a 5% stop loss)"
            )

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategySpec:
        """Reconstruct a StrategySpec from its serialized dict.

        Handles date/datetime parsing and SignalDefinition reconstruction.
        Preserves stored id, created_at, and version for stable round-trips.

        Raises:
            KeyError: If a required field is missing.
            ValueError: If field values fail StrategySpec validation.
        """
        signals = [
            SignalDefinition(
                name=s["name"],
                description=s["description"],
                lookback=s["lookback"],
                condition=(
                    SignalCondition.from_dict(s["condition"])
                    if s.get("condition") is not None
                    else None
                ),
            )
            for s in data.get("signals", [])
        ]
        return cls(
            hypothesis_id=data["hypothesis_id"],
            name=data["name"],
            description=data["description"],
            universe=data["universe"],
            in_sample_start=date.fromisoformat(data["in_sample_start"]),
            in_sample_end=date.fromisoformat(data["in_sample_end"]),
            out_of_sample_start=date.fromisoformat(data["out_of_sample_start"]),
            out_of_sample_end=date.fromisoformat(data["out_of_sample_end"]),
            entry_rules=data["entry_rules"],
            exit_rules=data["exit_rules"],
            position_sizing=data["position_sizing"],
            max_position_pct=data["max_position_pct"],
            id=data["id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            version=data.get("version", 1),
            data_frequency=DataFrequency(data.get("data_frequency", "daily")),
            benchmark=data.get("benchmark", "SPY"),
            signals=signals,
            stop_loss_pct=data.get("stop_loss_pct"),
            max_drawdown_cutoff=data.get("max_drawdown_cutoff"),
            rebalance_frequency=data.get("rebalance_frequency", "monthly"),
            notes=data.get("notes"),
            position_sizing_model=(
                PositionSizingModel.from_dict(data["position_sizing_model"])
                if data.get("position_sizing_model") is not None
                else None
            ),
        )


@dataclass
class GeneratedStrategy:
    """The executable Python code artifact produced from a StrategySpec.

    Tracks both the code itself (via path and hash) and the generation
    provenance (manual or LLM, with full prompt hash for LLM runs).
    Every version of generated code is stored, including failed attempts.
    """

    spec_id: str
    code_path: str    # Relative path to the .py file
    code_hash: str    # SHA-256 of code file contents

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1

    # Generation provenance
    generation_method: GenerationMethod = GenerationMethod.MANUAL
    model_id: Optional[str] = None         # e.g., "claude-sonnet-4-6"
    prompt_id: Optional[str] = None
    prompt_hash: Optional[str] = None      # SHA-256 of full prompt text

    # Validation
    validation_status: ValidationStatus = ValidationStatus.PENDING
    validation_errors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.code_path.strip():
            raise ValueError("GeneratedStrategy.code_path cannot be empty")
        if not self.code_hash.strip():
            raise ValueError("GeneratedStrategy.code_hash cannot be empty")
        if self.generation_method == GenerationMethod.LLM and not self.model_id:
            raise ValueError(
                "model_id is required when generation_method is LLM"
            )

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class BacktestResult:
    """Raw output of running a GeneratedStrategy against historical data.

    Contains full data provenance (source + hash) so results are
    reproducible. Financial metrics are only meaningful when error is None.
    When a run crashes, set error and leave metrics at 0.0.
    """

    strategy_id: str
    spec_id: str

    # Data provenance
    data_source: str            # e.g., "local:data/raw/spy_daily.csv"
    data_hash: str              # SHA-256 of input data file
    date_range_start: date
    date_range_end: date
    universe_realized: list[str]
    benchmark: str

    # Execution assumptions
    slippage_bps: float
    commission_per_trade: float

    # Output artifacts
    equity_curve_path: str
    trade_log_path: str

    # Performance metrics
    total_return: float
    annualized_return: float
    benchmark_return: float
    alpha: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float           # Must be <= 0 (e.g., -0.30 for a 30% drawdown)
    max_drawdown_duration_days: int
    win_rate: float               # 0.0 to 1.0
    profit_factor: float
    num_trades: int

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Set if the run crashed; metrics are unreliable when this is set
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.error is None:
            if self.max_drawdown > 0.0:
                raise ValueError(
                    "max_drawdown must be <= 0 (use negative values, "
                    "e.g. -0.30 for a 30% drawdown)"
                )
            if not (0.0 <= self.win_rate <= 1.0):
                raise ValueError("win_rate must be between 0.0 and 1.0")
            if self.num_trades < 0:
                raise ValueError("num_trades cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class Scorecard:
    """Evaluation of a BacktestResult against defined scoring thresholds.

    Records both the pass/fail decision and the specific reasons for
    failure. Overfitting risk is tracked explicitly: a high aggregate
    score paired with high overfitting risk is not a passing result.
    """

    backtest_result_id: str
    thresholds_config_path: str   # Exact config file used — pinned for reproducibility
    metric_scores: dict[str, float]  # Per-metric normalized scores (0–1)
    aggregate_score: float
    passed: bool
    failure_reasons: list[str]
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    oos_degradation_pct: float    # Percentage drop from IS to OOS Sharpe
    overfitting_risk: OverfittingRisk

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Optional
    regime_results: Optional[dict[str, float]] = None  # Sharpe by market regime
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.aggregate_score <= 1.0):
            raise ValueError("aggregate_score must be between 0.0 and 1.0")
        for metric, score in self.metric_scores.items():
            if not (0.0 <= score <= 1.0):
                raise ValueError(
                    f"metric_scores['{metric}'] must be between 0.0 and 1.0, got {score}"
                )

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class Experiment:
    """Top-level record linking all artifacts from a single research run.

    The Experiment is the atomic unit of institutional memory. It links
    the Hypothesis, StrategySpec, GeneratedStrategy, BacktestResult, and
    Scorecard, and records lineage so the origin of every strategy idea
    can be traced through the experiment history.
    """

    name: str           # Human-readable slug, e.g., "momentum-12m-v1"
    hypothesis_id: str
    spec_id: str

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Filled in as the pipeline progresses
    completed_at: Optional[datetime] = None
    status: ExperimentStatus = ExperimentStatus.RUNNING
    strategy_id: Optional[str] = None
    backtest_result_id: Optional[str] = None
    scorecard_id: Optional[str] = None

    # Lineage
    parent_experiment_id: Optional[str] = None
    child_experiment_ids: list[str] = field(default_factory=list)
    source_note_ids: list[str] = field(default_factory=list)

    # Outcome
    passed: Optional[bool] = None
    failure_stage: Optional[str] = None   # e.g., "code_generation", "backtesting"
    failure_reason: Optional[str] = None

    # Human annotations
    human_notes: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    next_steps: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Experiment.name cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))


@dataclass
class LearningMemory:
    """A structured insight extracted from the experiment history.

    The learning loop mines completed experiments and distills patterns
    into LearningMemory records. These feed hypothesis generation for
    subsequent experiments, preventing the system from repeating known
    failures or missing validated successes.
    """

    memory_type: MemoryType
    summary: str               # Plain-language description of the finding
    evidence: str              # Which experiments support this (IDs or description)
    actionable_suggestion: str # What to do differently in the next experiment

    # Auto-generated
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Source and application tracking
    source_experiment_ids: list[str] = field(default_factory=list)
    applied_in_experiment_ids: list[str] = field(default_factory=list)

    # Assessment
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    retired: bool = False  # Mark stale when later experiments contradict this

    def __post_init__(self) -> None:
        if not self.summary.strip():
            raise ValueError("LearningMemory.summary cannot be empty")
        if not self.actionable_suggestion.strip():
            raise ValueError("LearningMemory.actionable_suggestion cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(dataclasses.asdict(self))
