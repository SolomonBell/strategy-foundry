"""Enumerations for Strategy Foundry core models."""

from enum import Enum


class SourceType(str, Enum):
    """Origin type of a ResearchNote."""

    PDF = "pdf"
    WEB = "web"
    MANUAL = "manual"
    BOOK = "book"


class DataFrequency(str, Enum):
    """Bar resolution for market data and strategy execution."""

    TICK = "tick"
    INTRADAY = "intraday"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class ConfidenceLevel(str, Enum):
    """Subjective confidence assigned before testing."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class HypothesisStatus(str, Enum):
    """Lifecycle state of a Hypothesis."""

    DRAFT = "draft"
    ACTIVE = "active"
    TESTED = "tested"
    RETIRED = "retired"


class GenerationMethod(str, Enum):
    """How a GeneratedStrategy was produced."""

    MANUAL = "manual"
    LLM = "llm"


class ValidationStatus(str, Enum):
    """Whether generated strategy code passed interface validation."""

    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


class OverfittingRisk(str, Enum):
    """Qualitative overfitting risk assessment from the Scorecard."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ExperimentStatus(str, Enum):
    """Lifecycle state of an Experiment."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"


class MemoryType(str, Enum):
    """Category of insight stored in a LearningMemory record."""

    FAILURE_PATTERN = "failure_pattern"
    SUCCESS_PATTERN = "success_pattern"
    PARAMETER_INSIGHT = "parameter_insight"
    REGIME_INSIGHT = "regime_insight"
    DATA_QUALITY_NOTE = "data_quality_note"
